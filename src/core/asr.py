import os
import wave
import uuid
import torch
import librosa
import soundfile as sf
from pathlib import Path
import nemo.collections.asr as nemo_asr
from src.config import logger, SAMPLE_RATE, CHANNELS, SAMPLE_WIDTH

class TyphoonASREngine:
    _instance = None
    
    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
        
    def __init__(self, model_name: str = "scb10x/typhoon-asr-realtime"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading Typhoon ASR model '{model_name}' on {self.device.upper()}...")
        # Load the model directly using NeMo, avoiding typhoon_asr reloading it on every call.
        self.model = nemo_asr.models.ASRModel.from_pretrained(
            model_name=model_name,
            map_location=self.device
        )
        self.model.eval() # Optimize for inference
        self._apply_boost()
        logger.info("Typhoon ASR model loaded successfully.")

    def _apply_boost(self) -> None:
        """Biases decoding toward key phrases (the persona name ASR keeps garbling). Tested 2026-11-06: 2/13 -> 9/13 at alpha 3."""
        phrases = [p.strip() for p in os.environ.get("ASR_BOOST_PHRASES", "เมเปิ้ล").split(",") if p.strip()]
        alpha = float(os.environ.get("ASR_BOOST_ALPHA", "3.0"))
        if not phrases or alpha <= 0:
            logger.info("ASR word boost off.")
            return
        from omegaconf import OmegaConf
        greedy = {"boosting_tree": {"key_phrases_list": phrases, "source_lang": "th-TH"}, "boosting_tree_alpha": alpha}
        self.model.change_decoding_strategy(OmegaConf.create({"strategy": "greedy_batch", "greedy": greedy}))
        logger.info(f"ASR word boost on: {phrases} alpha={alpha}")

    @torch.inference_mode()
    def transcribe_file(self, input_file: str) -> str:
        """
        Transcribes the given audio file using the pre-loaded model.
        It also replicates the audio normalization step required by Typhoon ASR.
        """
        # Normalize audio the way typhoon_asr does
        y, sr = librosa.load(input_file, sr=None)
        if sr != 16000:
            y = librosa.resample(y, orig_sr=sr, target_sr=16000)
        
        y = y / (max(abs(y)) + 1e-8)
        
        processed_path = f"processed_norm_{uuid.uuid4().hex}.wav"
        sf.write(processed_path, y, 16000)
        
        try:
            transcriptions = self.model.transcribe(audio=[processed_path])
            
            # Extract text safely
            if not transcriptions:
                return ""
                
            text_obj = transcriptions[0]
            if isinstance(text_obj, str):
                return text_obj.strip()
            elif hasattr(text_obj, "text"):
                return str(text_obj.text).strip()
            else:
                return str(text_obj).strip()
                
        finally:
            if os.path.exists(processed_path):
                os.remove(processed_path)


def process_audio_chunk(audio_buffer: bytearray) -> str:
    """
    Saves the audio buffer to a temporary WAV file and transcribes it using the global ASR engine.
    """
    temp_filename = f"temp_chunk_{uuid.uuid4().hex}.wav"
    try:
        # Write buffer to .wav file
        with wave.open(temp_filename, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_buffer)

        # Use the global loaded instance
        engine = TyphoonASREngine.get_instance()
        return engine.transcribe_file(temp_filename)

    except Exception as e:
        logger.error(f"ASR transcription error: {e}")
        return ""
    finally:
        # Clean up temporary file
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
