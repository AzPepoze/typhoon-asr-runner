import secrets
from contextlib import asynccontextmanager

import uvicorn
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import ASR_API_KEY, ASR_HOST, ASR_PORT, ASR_SKIP_PRELOAD, clean_phrases, logger
from src.core.asr import TyphoonASREngine
from src.core.audio import decode_upload

# ============================
# Types
# ============================


class BoostUpdate(BaseModel):
    phrases: list[str]
    alpha: float = Field(ge=0)


# ============================
# Helpers
# ============================


def get_engine() -> TyphoonASREngine:
    return TyphoonASREngine.get_instance()


def require_api_key(authorization: str = Header("")) -> None:
    if not ASR_API_KEY:
        return
    expected = f"Bearer {ASR_API_KEY}".encode("utf-8")
    if not secrets.compare_digest(authorization.encode("utf-8"), expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def boost_state(engine: TyphoonASREngine) -> dict:
    return {"enabled": engine.boost_active, "phrases": engine.boost_phrases, "alpha": engine.boost_alpha}


def transcribe_upload(engine: TyphoonASREngine, data: bytes) -> str:
    return engine.transcribe_array(decode_upload(data))


def log_transcript(text: str) -> None:
    if text:
        logger.info(f"Successfully transcribed: {text}")
    else:
        logger.warning("No text transcribed from received audio.")


# ============================
# App
# ============================


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing Typhoon ASR Server...")
    if not ASR_SKIP_PRELOAD:
        get_engine()
    yield
    logger.info("Shutting down Typhoon ASR Server...")


app = FastAPI(title="Typhoon ASR Server", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================
# Endpoints
# ============================


@app.post("/transcribe/", dependencies=[Depends(require_api_key)])
async def transcribe(
    file: UploadFile = File(...),
    engine: TyphoonASREngine = Depends(get_engine),
) -> dict:
    logger.info(f"Received file for transcription: {file.filename}")
    try:
        data = await file.read()
        text = await run_in_threadpool(transcribe_upload, engine, data)
    except Exception as error:
        logger.exception("File transcription error")
        return {"status": "error", "message": f"{type(error).__name__}: {error}"}
    log_transcript(text)
    return {"status": "success", "text": text}


@app.post("/v1/audio/transcriptions", dependencies=[Depends(require_api_key)])
async def openai_transcribe(
    file: UploadFile = File(...),
    model: str = Form(""),
    response_format: str = Form("json"),
    engine: TyphoonASREngine = Depends(get_engine),
):
    logger.info(f"Received OpenAI-style transcription: {file.filename}")
    data = await file.read()
    try:
        text = await run_in_threadpool(transcribe_upload, engine, data)
    except Exception as error:
        logger.exception("File transcription error")
        raise HTTPException(status_code=400, detail=f"{type(error).__name__}: {error}")
    log_transcript(text)
    if response_format == "text":
        return PlainTextResponse(text)
    return {"text": text}


@app.get("/v1/models", dependencies=[Depends(require_api_key)])
def list_models(engine: TyphoonASREngine = Depends(get_engine)) -> dict:
    return {"object": "list", "data": [{"id": engine.model_name, "object": "model"}]}


@app.get("/health")
def health(engine: TyphoonASREngine = Depends(get_engine)) -> dict:
    return {
        "model": engine.model_name,
        "device": engine.device,
        "boost": boost_state(engine),
    }


@app.get("/boost", dependencies=[Depends(require_api_key)])
def read_boost(engine: TyphoonASREngine = Depends(get_engine)) -> dict:
    return boost_state(engine)


@app.put("/boost", dependencies=[Depends(require_api_key)])
def update_boost(update: BoostUpdate, engine: TyphoonASREngine = Depends(get_engine)) -> dict:
    engine.set_boost(clean_phrases(update.phrases), update.alpha)
    return boost_state(engine)


# ============================
# Entry point
# ============================

if __name__ == "__main__":
    uvicorn.run(app, host=ASR_HOST, port=ASR_PORT)
