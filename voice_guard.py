from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np

PROFILES_DIR = Path("voice_profiles")


@dataclass
class VoiceGuardResult:
    matched_contact: str | None = None
    speaker_similarity: float | None = None
    spoof_probability: float | None = None
    signals: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.signals is None:
            self.signals = []


class LocalVoiceGuard:
    """Local speaker verification (ECAPA-TDNN) + optional ONNX anti-spoofing."""

    def __init__(
        self,
        speaker_source: str = "speechbrain/spkrec-ecapa-voxceleb",
        speaker_savedir: str = "pretrained_models/spkrec-ecapa-voxceleb",
        spoof_onnx_path: str | Path | None = None,
        match_threshold: float = 0.25,
        spoof_threshold: float = 0.65,
    ) -> None:
        self.match_threshold = match_threshold
        self.spoof_threshold = spoof_threshold
        self._encoder = None
        self._spoof_session = None
        self._spoof_input_name: str | None = None
        self._profiles: dict[str, np.ndarray] = {}

        self._init_speaker_encoder(speaker_source, speaker_savedir)
        self._init_spoof_model(spoof_onnx_path)
        self._load_profiles()

    def _init_speaker_encoder(self, source: str, savedir: str) -> None:
        try:
            from speechbrain.inference.speaker import EncoderClassifier  # type: ignore

            self._encoder = EncoderClassifier.from_hparams(
                source=source,
                savedir=savedir,
                run_opts={"device": "cpu"},
            )
        except Exception:
            self._encoder = None

    def _init_spoof_model(self, onnx_path: str | Path | None) -> None:
        if not onnx_path:
            return
        path = Path(onnx_path)
        if not path.exists():
            return
        try:
            import onnxruntime as ort  # type: ignore

            self._spoof_session = ort.InferenceSession(
                str(path),
                providers=["CPUExecutionProvider"],
            )
            self._spoof_input_name = self._spoof_session.get_inputs()[0].name
        except Exception:
            self._spoof_session = None

    def _load_profiles(self) -> None:
        if not PROFILES_DIR.exists():
            return
        for p in PROFILES_DIR.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                vec = np.asarray(data["embedding"], dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    self._profiles[data["name"]] = vec / norm
            except Exception:
                continue

    def embed_chunk(self, audio_16k: np.ndarray) -> np.ndarray | None:
        if self._encoder is None or audio_16k.size < 16000:
            return None
        import torch  # type: ignore

        wav = torch.from_numpy(audio_16k.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            emb = self._encoder.encode_batch(wav).squeeze().detach().cpu().numpy().astype(np.float32)
        norm = float(np.linalg.norm(emb))
        return emb / norm if norm > 0 else None

    def enroll_contact(self, name: str, audio_16k: np.ndarray) -> bool:
        emb = self.embed_chunk(audio_16k)
        if emb is None:
            return False
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in name.lower())
        payload = {"name": name, "embedding": emb.tolist()}
        (PROFILES_DIR / f"{safe_name}.json").write_text(json.dumps(payload), encoding="utf-8")
        self._profiles[name] = emb
        return True

    def score_spoof(self, audio_16k: np.ndarray) -> float | None:
        if self._spoof_session is None or not self._spoof_input_name or audio_16k.size == 0:
            return None
        # Expects (1, samples) float32 waveform at 16 kHz; adjust if your ONNX export expects normalized/padded input.
        inp = audio_16k.astype(np.float32)[np.newaxis, :]
        logits = self._spoof_session.run(None, {self._spoof_input_name: inp})[0]
        row = np.asarray(logits[0], dtype=np.float32)
        # Softmax over [bonafide/real, spoof/fake] or [spoof, bonafide] depending on export
        shifted = row - np.max(row)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        if probs.size >= 2:
            # Verify label order on your exported ONNX model before trusting threshold.
            return float(probs[-1])
        return float(1.0 / (1.0 + math.exp(-float(row[0]))))

    def evaluate_chunk(self, audio_16k: np.ndarray) -> VoiceGuardResult:
        res = VoiceGuardResult()

        emb = self.embed_chunk(audio_16k)
        if emb is not None and self._profiles:
            best_name = None
            best_sim = -1.0
            for contact, ref in self._profiles.items():
                sim = float(np.dot(emb, ref))
                if sim > best_sim:
                    best_sim = sim
                    best_name = contact
            res.matched_contact = best_name
            res.speaker_similarity = best_sim
            if best_sim >= self.match_threshold:
                res.signals.append("enrolled_contact_voice_match")

        spoof_prob = self.score_spoof(audio_16k)
        if spoof_prob is not None:
            res.spoof_probability = spoof_prob
            if spoof_prob >= self.spoof_threshold:
                res.signals.append("synthetic_voice_suspected")

        return res