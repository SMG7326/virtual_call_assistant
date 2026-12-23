import queue
from collections.abc import Iterator
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
CHUNK_SECONDS = 4.5
OVERLAP_SECONDS = 1.0
SILENCE_THRESHOLD = 0.001
WHISPER_MODEL_SIZE = "small"  # "base" is faster; "small" handles Hindi/Hinglish much better

# 1. Put INITIAL_PROMPT right after your constants (before _model)
INITIAL_PROMPT = (
    "Indian phone call in English, Hindi, and Hinglish. "
    "Common terms: SBI, HDFC, ICICI, RBI, TRAI, UPI, OTP, CVV, KYC, "
    "parcel, customs, arrest warrant, account block, SIM block, "
    "bol raha hoon, bhej dunga, main pay karunga, theek hai."
)

_model: WhisperModel | None = None


def _get_model() -> WhisperModel:
    global _model
    if _model is None:
        _model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
    return _model


def stream_live_transcript(
    chunk_seconds: float = CHUNK_SECONDS,
    overlap_seconds: float = OVERLAP_SECONDS,
    silence_threshold: float = SILENCE_THRESHOLD,
    language: str | None = None,  # Set to "hi" if testing mostly Hindi, or None for auto
    device: int | str | None = None,
) -> Iterator[str]:
    model = _get_model()
    audio_q: queue.Queue[np.ndarray] = queue.Queue()

    samples_per_chunk = int(SAMPLE_RATE * chunk_seconds)
    overlap_samples = int(SAMPLE_RATE * overlap_seconds)
    step_samples = max(1, samples_per_chunk - overlap_samples)

    def _audio_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
        audio_q.put(indata.copy())

    buffer = np.empty((0, 1), dtype=np.float32)
    last_emitted = ""

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=device,
        callback=_audio_callback,
    ):
        while True:
            data = audio_q.get()
            buffer = np.concatenate((buffer, data), axis=0)

            while len(buffer) >= samples_per_chunk:
                chunk = buffer[:samples_per_chunk].flatten()
                buffer = buffer[step_samples:]  # keep overlap_seconds for boundary continuity

                rms = float(np.sqrt(np.mean(np.square(chunk))))
                if rms < silence_threshold:
                    continue

                # 2. Pass initial_prompt=INITIAL_PROMPT inside model.transcribe(...)
                segments, _ = model.transcribe(
                    chunk,
                    language=language,
                    beam_size=2,
                    vad_filter=True,
                    initial_prompt=INITIAL_PROMPT,
                )
                text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

                # Avoid emitting duplicate text from the overlapping tail
                if text and text != last_emitted:
                    last_emitted = text
                    yield text