import io

import librosa
import numpy as np
import soundfile as sf

from src.config import SAMPLE_RATE

# ============================
# Config
# ============================

PCM_DTYPE = "<i2"  # s16le: signed 16-bit, little-endian
PCM_FULL_SCALE = 32768.0
WAV_RIFF_TAG = b"RIFF"
WAV_FORM_TAG = b"WAVE"

# ============================
# Helpers
# ============================


def is_wav(data: bytes) -> bool:
    return data[:4] == WAV_RIFF_TAG and data[8:12] == WAV_FORM_TAG


def decode_wav(data: bytes) -> np.ndarray:
    samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if rate != SAMPLE_RATE:
        mono = librosa.resample(mono, orig_sr=rate, target_sr=SAMPLE_RATE)
    return mono.astype(np.float32)


def decode_raw_pcm(data: bytes) -> np.ndarray:
    pcm = np.frombuffer(data, dtype=PCM_DTYPE)
    return pcm.astype(np.float32) / PCM_FULL_SCALE


# ============================
# Main logic
# ============================


def decode_upload(data: bytes) -> np.ndarray:
    if not data:
        raise ValueError("empty audio")
    if is_wav(data):
        return decode_wav(data)
    return decode_raw_pcm(data)
