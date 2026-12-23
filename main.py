from __future__ import annotations

import argparse
from collections import deque
import inspect
import os
from pathlib import Path
from typing import Any

import numpy as np

from analyzer import analyze_line
from db import end_call, get_call_summary, save_alert, save_line, start_call
from stt import stream_live_transcript
from voice_guard import LocalVoiceGuard


def _stream_with_optional_audio(device: str, return_audio: bool):
    sig = inspect.signature(stream_live_transcript)
    if return_audio and "return_audio" in sig.parameters:
        return stream_live_transcript(device=device, return_audio=True)
    return stream_live_transcript(device=device)


def _extract_text_and_audio(item: Any) -> tuple[str, np.ndarray | None]:
    if isinstance(item, tuple) and len(item) >= 2:
        raw_text = str(item[0] or "").strip()
        audio = item[1]
        if audio is None:
            return raw_text, None
        arr = np.asarray(audio, dtype=np.float32).squeeze()
        return raw_text, arr if arr.size > 0 else None
    return str(item or "").strip(), None


def _build_voice_guard(spoof_onnx_path: str | None) -> LocalVoiceGuard:
    resolved_spoof: str | None = None
    if spoof_onnx_path and Path(spoof_onnx_path).exists():
        resolved_spoof = spoof_onnx_path

    return LocalVoiceGuard(
        spoof_onnx_path=resolved_spoof,
        match_threshold=0.25,
        spoof_threshold=0.65,
    )


def run_live_call(
    device: str = "pulse",
    spoof_onnx_path: str | None = "models/anti_spoof_int8.onnx",
    context_window: int = 6,
    enable_voice_guard: bool = True,
) -> None:
    start_call()
    print("Call started (RAM DB active). Listening live... Press Ctrl+C to end call.\n")

    voice_guard = _build_voice_guard(spoof_onnx_path) if enable_voice_guard else None
    recent_lines: deque[str] = deque(maxlen=max(1, context_window))

    try:
        stream = _stream_with_optional_audio(device=device, return_audio=enable_voice_guard)
        for item in stream:
            raw_text, chunk_16k = _extract_text_and_audio(item)
            if not raw_text and chunk_16k is None:
                continue

            vg = None
            voice_signals: list[str] = []
            if voice_guard is not None and chunk_16k is not None:
                vg = voice_guard.evaluate_chunk(chunk_16k)
                voice_signals = list(vg.signals or [])

            result = analyze_line(
                raw_text,
                recent_context=list(recent_lines),
                voice_signals=voice_signals,
            )

            if raw_text:
                recent_lines.append(raw_text)

            translated_text = result.get("translated_text", raw_text)
            org_name = result.get("org_name", "General / Unverified")
            signals = result.get("signals", [])
            risk_score = int(result.get("risk_score", 0))
            risk_level = result.get("risk_level", "SAFE")
            agreement = result.get("agreement", "")

            save_line(
                raw_text=raw_text,
                translated_text=translated_text,
                org_name=org_name,
                signals=signals,
                risk_score=risk_score,
                risk_level=risk_level,
                agreement=agreement,
            )

            print(f"[RAW]   {raw_text}")
            print(f"[TRANS] {translated_text}")
            print(
                f"[META]  Org: {org_name} | "
                f"Risk: {risk_level} ({risk_score}) | "
                f"Signals: {signals}"
            )
            if vg is not None and (vg.speaker_similarity is not None or vg.spoof_probability is not None):
                sim_txt = f"{vg.speaker_similarity:.2f}" if vg.speaker_similarity is not None else "n/a"
                spoof_txt = f"{vg.spoof_probability:.2f}" if vg.spoof_probability is not None else "n/a"
                print(f"[VOICE] Match: {vg.matched_contact or 'none'} (sim={sim_txt}) | Spoof: {spoof_txt}")

            if risk_level == "HIGH_RISK":
                alert_msg = f"High risk from {org_name}: {raw_text}"
                save_alert("HIGH_RISK", alert_msg)
                print(f"!!! ALERT [HIGH_RISK]: {alert_msg}")

            if "contact_impersonation_risk" in signals and vg is not None:
                sim_str = f"{vg.speaker_similarity:.2f}" if vg.speaker_similarity is not None else "n/a"
                clone_msg = (
                    f"Voice matched {vg.matched_contact} (sim={sim_str}) "
                    f"with risky content: {raw_text}"
                )
                save_alert("CLONE_IMPERSONATION", clone_msg)
                print(f"!!! ALERT [CLONE_IMPERSONATION]: {clone_msg}")

            if agreement:
                agr_msg = f"Verbal commitment detected: '{agreement}'"
                save_alert("AGREEMENT", agr_msg)
                print(f"*** ALERT [AGREEMENT]: {agr_msg}")

            print("-" * 60)

    except KeyboardInterrupt:
        print("\nCall ended by user.")
    finally:
        print("\nFINAL CALL SUMMARY:")
        print(get_call_summary())
        end_call()
        print("RAM database wiped.")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline Edge AI Call Assistant")
    parser.add_argument(
        "--device",
        default=os.environ.get("CALL_AUDIO_DEVICE", "pulse"),
        help="Audio input/monitor device (e.g. 'pulse', 'monitor', or numeric index)",
    )
    parser.add_argument(
        "--spoof-onnx",
        default=os.environ.get("SPOOF_ONNX_PATH", "models/anti_spoof_int8.onnx"),
        help="Optional ONNX anti-spoofing model path",
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=6,
        help="Number of recent transcript lines kept for cross-sentence checks",
    )
    parser.add_argument(
        "--no-voice-guard",
        action="store_true",
        help="Disable ECAPA-TDNN / anti-spoofing checks for CPU-constrained runs",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    device_arg: Any = int(args.device) if str(args.device).isdigit() else args.device
    run_live_call(
        device=device_arg,
        spoof_onnx_path=args.spoof_onnx,
        context_window=args.context_window,
        enable_voice_guard=not args.no_voice_guard,
    )