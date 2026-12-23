from collections import deque
import json
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from analyzer import analyze_line
from db import end_call, get_call_summary, save_alert, save_line, start_call
from stt import INITIAL_PROMPT, SAMPLE_RATE, _get_model, build_transcript_candidates
from voice_guard import LocalVoiceGuard

app = FastAPI()
voice_guard = LocalVoiceGuard(spoof_onnx_path="models/anti_spoof_int8.onnx")

SIM_HTML = """<!doctype html>
<html>
<head><meta charset="utf-8"><title>Simulated Call Assistant</title></head>
<body>
  <h3>Simulated Call (LAN -> Ubuntu Edge AI)</h3>
  <button id="startBtn">Start Simulated Call</button>
  <button id="stopBtn" disabled>End Call</button>
  <div id="status">Idle</div>
  <pre id="feed"></pre>
  <script>
    let ws, ctx, proc, stream;
    const feed = document.getElementById("feed");
    const log = (m) => { feed.textContent += m + "\\n"; };

    document.getElementById("startBtn").onclick = async () => {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${location.host}/ws/call`);
      ws.onmessage = (ev) => log(ev.data);

      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      ctx = new AudioContext({ sampleRate: 16000 });
      const src = ctx.createMediaStreamSource(stream);
      proc = ctx.createScriptProcessor(4096, 1, 1);

      proc.onaudioprocess = (e) => {
        if (ws.readyState !== WebSocket.OPEN) return;
        const ch = e.inputBuffer.getChannelData(0);
        ws.send(ch.buffer);
      };
      src.connect(proc);
      proc.connect(ctx.destination);

      document.getElementById("startBtn").disabled = true;
      document.getElementById("stopBtn").disabled = false;
      document.getElementById("status").textContent = "Call active";
    };

    document.getElementById("stopBtn").onclick = () => {
      if (ws && ws.readyState === WebSocket.OPEN) ws.send("END_CALL");
      if (proc) proc.disconnect();
      if (ctx) ctx.close();
      if (stream) stream.getTracks().forEach(t => t.stop());
      document.getElementById("startBtn").disabled = false;
      document.getElementById("stopBtn").disabled = true;
      document.getElementById("status").textContent = "Ended (RAM wiped)";
    };
  </script>
</body>
</html>"""


@app.get("/")
def index() -> HTMLResponse:
    return HTMLResponse(SIM_HTML)


@app.websocket("/ws/call")
async def call_socket(ws: WebSocket) -> None:
    await ws.accept()
    start_call()
    recent_lines: deque[str] = deque(maxlen=3)
    audio_buf = np.empty((0,), dtype=np.float32)
    chunk_samples = int(SAMPLE_RATE * 4.5)
    step_samples = int(SAMPLE_RATE * 3.5)
    model = _get_model()

    try:
        while True:
            msg = await ws.receive()
            if "text" in msg and msg["text"] == "END_CALL":
                summary = get_call_summary()
                end_call()
                await ws.send_text(json.dumps({"event": "summary", "summary": summary}))
                break

            if "bytes" in msg and msg["bytes"]:
                samples = np.frombuffer(msg["bytes"], dtype=np.float32)
                audio_buf = np.concatenate((audio_buf, samples))

                while len(audio_buf) >= chunk_samples:
                    chunk = audio_buf[:chunk_samples]
                    audio_buf = audio_buf[step_samples:]

                    if float(np.sqrt(np.mean(np.square(chunk)))) < 0.003:
                        continue

                    segments, _ = model.transcribe(
                        chunk,
                        language="en",
                        beam_size=2,
                        vad_filter=True,
                        initial_prompt=INITIAL_PROMPT,
                    )
                    raw_text = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
                    if not raw_text:
                        continue

                    vg = voice_guard.evaluate_chunk(chunk)
                    _ = build_transcript_candidates(raw_text)
                    result = analyze_line(
                        raw_text,
                        recent_context=list(recent_lines),
                        voice_signals=vg.signals,
                    )
                    recent_lines.append(raw_text)

                    save_line(
                        raw_text=raw_text,
                        translated_text=result["translated_text"],
                        org_name=result["org_name"],
                        signals=result["signals"],
                        risk_score=result["risk_score"],
                        risk_level=result["risk_level"],
                        agreement=result["agreement"],
                    )
                    if result["risk_level"] == "HIGH_RISK":
                        save_alert("HIGH_RISK", f"{result['org_name']}: {raw_text}")
                    if result["agreement"]:
                        save_alert("AGREEMENT", result["agreement"])

                    await ws.send_text(json.dumps({
                        "raw_text": raw_text,
                        "org_name": result["org_name"],
                        "risk_level": result["risk_level"],
                        "risk_score": result["risk_score"],
                        "signals": result["signals"],
                        "voice_match": vg.matched_contact,
                    }))
    except WebSocketDisconnect:
        end_call()