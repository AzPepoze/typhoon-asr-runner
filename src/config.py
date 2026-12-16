import logging

# Logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("stt-server")

# Audio settings
SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit audio = 2 bytes
