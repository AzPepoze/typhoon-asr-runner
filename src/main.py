import os
import uuid
import wave
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from src.config import logger, SAMPLE_RATE, CHANNELS, SAMPLE_WIDTH
from src.core.asr import TyphoonASREngine
import time
import shutil
import json

CAPTURE_DIR = os.environ.get("ASR_CAPTURE_DIR", os.path.expanduser("~/typhoon-asr/captures"))
CAPTURE_RETAIN_S = 24 * 3600


def save_capture(wav_path: str, text: str) -> None:
    """Keeps each request's audio and transcript for 24 h so ASR changes can be tested on real speech."""
    if CAPTURE_DIR == "off":
        return
    try:
        os.makedirs(CAPTURE_DIR, exist_ok=True)
        stem = os.path.join(CAPTURE_DIR, time.strftime("%Y%m%dT%H%M%S") + f"-{uuid.uuid4().hex[:6]}")
        shutil.copyfile(wav_path, stem + ".wav")
        with open(stem + ".json", "w", encoding="utf-8") as f:
            json.dump({"text": text}, f, ensure_ascii=False)
        cutoff = time.time() - CAPTURE_RETAIN_S
        for name in os.listdir(CAPTURE_DIR):
            path = os.path.join(CAPTURE_DIR, name)
            if os.path.getmtime(path) < cutoff:
                os.remove(path)
    except Exception as e:
        logger.warning(f"capture save failed: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing Typhoon ASR Server...")
    # Pre-load the model into GPU memory once on startup
    TyphoonASREngine.get_instance()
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

@app.post("/transcribe/")
async def transcribe_file(file: UploadFile = File(...)):
    logger.info(f"Received file for transcription: {file.filename}")
    
    temp_filename = f"upload_{uuid.uuid4().hex}.wav"
    try:
        # Read the uploaded data
        audio_data = await file.read()
        
        # We assume the incoming data is raw PCM (s16le, 16kHz, mono) 
        # because that's what our client sends. To make it a valid WAV:
        with wave.open(temp_filename, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_data)
        
        # Transcribe using the optimized global engine
        engine = TyphoonASREngine.get_instance()
        text = engine.transcribe_file(temp_filename)
        save_capture(temp_filename, text)
        
        if text:
            logger.info(f"Successfully transcribed: {text}")
        else:
            logger.warn("No text transcribed from received audio.")
            
        return {"status": "success", "text": text}
    except Exception as e:
        import traceback
        logger.error(f"File transcription error: {str(e)}")
        logger.error(traceback.format_exc())
        return {"status": "error", "message": f"{type(e).__name__}: {str(e)}"}
    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
