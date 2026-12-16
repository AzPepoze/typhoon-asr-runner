# Typhoon ASR STT Server

This is a Speech-to-Text (STT) server built with FastAPI and [Typhoon ASR](https://github.com/scb-10x/typhoon-asr).

## Prerequisites

- Python 3.12 or higher
- `uv` (Fast Python package and project manager)

## Installation

1. **Install `uv`** (if not already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   *(For other installation methods, see the [uv documentation](https://docs.astral.sh/uv/getting-started/installation/)).*

2. **Sync dependencies**:
   Navigate to the `stt-server` directory and run:
   ```bash
   uv sync
   ```
   This will automatically create a virtual environment (`.venv`) and install all required dependencies (including dev dependencies like `taskipy`).

## Running the Server

This project uses `taskipy` to manage run commands.

### Development Mode
To run the server with auto-reload enabled (ideal for development):
```bash
uv run task dev
```
*(This executes `uvicorn src.main:app --reload`)*

### Production Mode
To run the server without auto-reload:
```bash
uv run task start
```
*(This executes `fastapi run src/main.py`)*

## API Endpoints

### `POST /transcribe/`

Accepts an uploaded audio file and returns the transcribed text.

- **Request Body**: `multipart/form-data` with a `file` field containing the raw PCM audio data (s16le, 16kHz, mono).
- **Response**: JSON containing the transcription status and text.

#### Example Response
```json
{
  "status": "success",
  "text": "สวัสดีครับ"
}
```
