import copy
import tempfile
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

from src.config import ASR_BOOST, ASR_BOOST_ALPHA, ASR_BOOST_PHRASES, ASR_MODEL, SAMPLE_RATE, logger

# ============================
# Config
# ============================

BOOST_SOURCE_LANG = "th-TH"
PEAK_EPSILON = 1e-8

# ============================
# Helpers
# ============================


def boost_enabled(phrases: list[str], alpha: float) -> bool:
    return bool(phrases) and alpha > 0


def build_boost_strategy(phrases: list[str], alpha: float) -> dict:
    boosting_tree = {"key_phrases_list": phrases, "source_lang": BOOST_SOURCE_LANG}
    greedy = {"boosting_tree": boosting_tree, "boosting_tree_alpha": alpha}
    return {"strategy": "greedy_batch", "greedy": greedy}


def normalize_peak(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    return audio / (peak + PEAK_EPSILON)


def extract_text(transcriptions) -> str:
    if not transcriptions:
        return ""
    first = transcriptions[0]
    if isinstance(first, str):
        return first.strip()
    if hasattr(first, "text"):
        return str(first.text).strip()
    return str(first).strip()


# ============================
# Engine
# ============================


class TyphoonASREngine:
    _instance = None

    @classmethod
    def get_instance(cls) -> "TyphoonASREngine":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self, model_name: str = ASR_MODEL):
        import torch
        import nemo.collections.asr as nemo_asr

        self._lock = threading.Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        logger.info(f"Loading Typhoon ASR model '{model_name}' on {self.device.upper()}...")
        self.model = nemo_asr.models.ASRModel.from_pretrained(
            model_name=model_name,
            map_location=self.device,
        )
        self.model.eval()
        self._default_decoding = copy.deepcopy(self.model.cfg.decoding)
        self._boost_applied = False
        self.boost_phrases: list[str] = []
        self.boost_alpha = 0.0
        self.set_boost(ASR_BOOST_PHRASES, ASR_BOOST_ALPHA)
        logger.info("Typhoon ASR model loaded successfully.")

    @property
    def boost_active(self) -> bool:
        return self._boost_applied

    def set_boost(self, phrases: list[str], alpha: float) -> None:
        """Biases decoding toward key phrases. Only applied when ASR_BOOST is on; otherwise the model's own decoding is kept."""
        from omegaconf import OmegaConf

        with self._lock:
            if ASR_BOOST and boost_enabled(phrases, alpha):
                self.model.change_decoding_strategy(OmegaConf.create(build_boost_strategy(phrases, alpha)))
                self._boost_applied = True
            elif self._boost_applied:
                self.model.change_decoding_strategy(self._default_decoding)
                self._boost_applied = False
            self.boost_phrases = list(phrases)
            self.boost_alpha = alpha
        logger.info(f"ASR word boost: active={self._boost_applied} phrases={phrases} alpha={alpha}")

    def transcribe_array(self, samples: np.ndarray) -> str:
        audio = normalize_peak(samples)
        with self._lock:
            return self._transcribe_normalized(audio)

    def _transcribe_normalized(self, audio: np.ndarray) -> str:
        import torch

        with torch.inference_mode():
            try:
                return extract_text(self.model.transcribe(audio=[audio]))
            except (TypeError, ValueError) as error:
                logger.warning(f"Array input not accepted ({error}); using a temporary WAV file.")
                return self._transcribe_via_tempfile(audio)

    def _transcribe_via_tempfile(self, audio: np.ndarray) -> str:
        with tempfile.TemporaryDirectory() as temp_dir:
            wav_path = str(Path(temp_dir) / "input.wav")
            sf.write(wav_path, audio, SAMPLE_RATE)
            return extract_text(self.model.transcribe(audio=[wav_path]))
