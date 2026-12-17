import io
import os

os.environ.setdefault("ASR_SKIP_PRELOAD", "1")

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from src.config import parse_phrases
from src.core.audio import decode_upload
from src.main import app, get_engine

# ============================
# Helpers
# ============================


class FakeEngine:
    device = "cpu"
    model_name = "fake/model"

    def __init__(self):
        self.text = "สวัสดี"
        self.error = None
        self.last_samples = None
        self.boost_phrases = ["เมเปิ้ล"]
        self.boost_alpha = 3.0
        self.boost_active = True

    def transcribe_array(self, samples):
        if self.error is not None:
            raise self.error
        self.last_samples = samples
        return self.text

    def set_boost(self, phrases, alpha):
        self.boost_phrases = phrases
        self.boost_alpha = alpha


def post_audio(client, data: bytes):
    return client.post("/transcribe/", files={"file": ("audio.pcm", data, "application/octet-stream")})


# ============================
# Fixtures
# ============================


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def client(engine):
    app.dependency_overrides[get_engine] = lambda: engine
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


# ============================
# Tests
# ============================


def test_parse_phrases_splits_strips_and_drops_empty():
    assert parse_phrases(" เมเปิ้ล, ,Maple ,") == ["เมเปิ้ล", "Maple"]


def test_decode_upload_raw_pcm_scales_to_float():
    data = np.array([0, 16384, -32768], dtype="<i2").tobytes()
    samples = decode_upload(data)
    assert samples.dtype == np.float32
    assert np.allclose(samples, [0.0, 0.5, -1.0])


def test_decode_upload_wav_reads_samples():
    original = np.array([0.0, 0.25, -0.25, 0.5], dtype=np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, original, 16000, format="WAV", subtype="PCM_16")
    samples = decode_upload(buffer.getvalue())
    assert samples.shape == original.shape
    assert np.allclose(samples, original, atol=1e-3)


def test_decode_upload_rejects_empty():
    with pytest.raises(ValueError, match="empty audio"):
        decode_upload(b"")


def test_health_reports_model_and_boost(client):
    body = client.get("/health").json()
    assert body == {
        "model": "fake/model",
        "device": "cpu",
        "boost": {"enabled": True, "phrases": ["เมเปิ้ล"], "alpha": 3.0},
    }


def test_transcribe_returns_success(client, engine):
    pcm = np.array([0, 16384, -32768], dtype="<i2").tobytes()
    response = post_audio(client, pcm)
    assert response.json() == {"status": "success", "text": "สวัสดี"}
    assert len(engine.last_samples) == 3


def test_transcribe_reports_engine_error(client, engine):
    engine.error = RuntimeError("boom")
    response = post_audio(client, np.array([1], dtype="<i2").tobytes())
    assert response.json() == {"status": "error", "message": "RuntimeError: boom"}


def test_transcribe_reports_empty_upload_as_error(client):
    response = post_audio(client, b"")
    assert response.json() == {"status": "error", "message": "ValueError: empty audio"}


def test_boost_get_returns_current_settings(client):
    assert client.get("/boost").json() == {"enabled": True, "phrases": ["เมเปิ้ล"], "alpha": 3.0}


def test_boost_put_then_get_round_trip(client):
    body = {"phrases": ["เมเปิ้ล", "Maple"], "alpha": 2.5}
    expected = {**body, "enabled": True}
    assert client.put("/boost", json=body).json() == expected
    assert client.get("/boost").json() == expected


def test_boost_put_negative_alpha_is_rejected(client):
    response = client.put("/boost", json={"phrases": [], "alpha": -1})
    assert response.status_code == 422


def post_openai_audio(client, data: bytes, response_format: str = "json"):
    files = {"file": ("audio.pcm", data, "application/octet-stream")}
    form = {"model": "any", "response_format": response_format}
    return client.post("/v1/audio/transcriptions", files=files, data=form)


def test_openai_transcription_returns_json_text(client):
    response = post_openai_audio(client, np.array([1, 2], dtype="<i2").tobytes())
    assert response.status_code == 200
    assert response.json() == {"text": "สวัสดี"}


def test_openai_transcription_returns_plain_text(client):
    response = post_openai_audio(client, np.array([1, 2], dtype="<i2").tobytes(), "text")
    assert response.status_code == 200
    assert response.text == "สวัสดี"


def test_openai_transcription_empty_upload_is_400(client):
    assert post_openai_audio(client, b"").status_code == 400


def test_openai_models_lists_engine_model(client):
    assert client.get("/v1/models").json() == {
        "object": "list",
        "data": [{"id": "fake/model", "object": "model"}],
    }


def test_no_api_key_configured_allows_requests_without_header(client, monkeypatch):
    monkeypatch.setattr("src.main.ASR_API_KEY", "")
    assert client.get("/v1/models").status_code == 200


def test_api_key_set_rejects_missing_header(client, monkeypatch):
    monkeypatch.setattr("src.main.ASR_API_KEY", "secret")
    assert client.get("/v1/models").status_code == 401
    assert client.get("/boost").status_code == 401


def test_api_key_set_rejects_wrong_key(client, monkeypatch):
    monkeypatch.setattr("src.main.ASR_API_KEY", "secret")
    headers = {"Authorization": "Bearer wrong"}
    assert client.get("/v1/models", headers=headers).status_code == 401


def test_api_key_set_accepts_correct_key(client, monkeypatch):
    monkeypatch.setattr("src.main.ASR_API_KEY", "secret")
    headers = {"Authorization": "Bearer secret"}
    assert client.get("/v1/models", headers=headers).status_code == 200


def test_api_key_set_guards_transcription(client, monkeypatch):
    monkeypatch.setattr("src.main.ASR_API_KEY", "secret")
    pcm = np.array([1, 2], dtype="<i2").tobytes()
    assert post_audio(client, pcm).status_code == 401
    headers = {"Authorization": "Bearer secret"}
    assert client.post(
        "/transcribe/",
        files={"file": ("audio.pcm", pcm, "application/octet-stream")},
        headers=headers,
    ).status_code == 200


def test_health_stays_open_when_api_key_set(client, monkeypatch):
    monkeypatch.setattr("src.main.ASR_API_KEY", "secret")
    assert client.get("/health").status_code == 200
