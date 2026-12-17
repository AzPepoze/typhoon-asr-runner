# Typhoon ASR Server

A Thai speech-to-text server. You send it audio, and it sends back the text. It runs on [Typhoon ASR](https://github.com/scb-10x/typhoon-asr) and has a small HTTP API built with FastAPI.

## What You Need

- Python 3.12
- [uv](https://docs.astral.sh/uv/) to install and run the project
- An NVIDIA GPU is recommended. It also runs on CPU, but slower.

## Install

1. Open a terminal in the project folder.
2. Install the dependencies and create the settings file:

   ```bash
   ./setup.sh install
   ```

   This uses `uv` to install everything into `.venv`.

## Configure

1. Copy the example settings file:

   ```bash
   cp .env.example .env
   ```

2. Open `.env` and change any value you need. The settings are:

| Setting | Default | What it does |
|---|---|---|
| `ASR_MODEL` | `scb10x/typhoon-asr-realtime` | Model to load |
| `ASR_HOST` | `0.0.0.0` | Address the server listens on |
| `ASR_PORT` | `8000` | Port the server listens on |
| `ASR_BOOST` | `off` | Word boost on or off when the server starts. Needs about 1 GB of free GPU memory when on |
| `ASR_BOOST_PHRASES` | blank | Words to favour, separated by commas |
| `ASR_BOOST_ALPHA` | `3.0` | How strongly to favour those words. `0` turns it off |
| `ASR_API_KEY` | blank | If set, clients must send `Authorization: Bearer <key>`. Blank means no auth |

Environment variables set in your shell win over `.env`.

With `ASR_API_KEY` set, every endpoint except `GET /health` needs the header:

```bash
curl http://localhost:8000/v1/models -H "Authorization: Bearer <your-key>"
```

## Start

```bash
./setup.sh start
```

The server runs at `http://localhost:8000`. The first start downloads the model, so it can take a while. The log is in `.run/server.log`.

## Stop

```bash
./setup.sh stop
```

## Uninstall

```bash
./setup.sh uninstall
```

This stops the server and removes `.venv`. It keeps your `.env` and the model cache in `~/.cache/huggingface`. Delete the cache by hand if you want the space back.

## Use the API

### Transcribe audio

`POST /transcribe/` takes a file in the form field `file`. It accepts two formats:

- **WAV file.** Any sample rate or channel count. The server converts it.
- **Raw PCM.** 16-bit signed, little-endian, 16 kHz, mono.

Send a raw PCM file:

```bash
curl -X POST http://localhost:8000/transcribe/ -F "file=@sample.pcm"
```

Send a WAV file:

```bash
curl -X POST http://localhost:8000/transcribe/ -F "file=@sample.wav"
```

To make a raw PCM file from a WAV file, use [ffmpeg](https://ffmpeg.org/):

```bash
ffmpeg -i sample.wav -f s16le -ar 16000 -ac 1 sample.pcm
```

Response when it works:

```json
{
  "status": "success",
  "text": "สวัสดีครับ"
}
```

Response when it fails:

```json
{
  "status": "error",
  "message": "ValueError: empty audio"
}
```

### OpenAI-style transcription (for LiteLLM)

`POST /v1/audio/transcriptions` works like the OpenAI endpoint. Form fields: `file`, `model` (ignored), `response_format` (`json` or `text`).

```bash
curl http://localhost:8000/v1/audio/transcriptions -F "file=@sample.wav" -F "model=typhoon"
```

```json
{"text": "สวัสดีครับ"}
```

To use it from LiteLLM, add this to the LiteLLM `config.yaml`:

```yaml
model_list:
  - model_name: typhoon-asr
    litellm_params:
      model: openai/typhoon-asr
      api_base: http://localhost:8000/v1
      api_key: none  # or your ASR_API_KEY if it is set
    model_info:
      mode: audio_transcription
```

### Check the server

`GET /health` shows the model, the device, and the current word boost.

```bash
curl http://localhost:8000/health
```

```json
{
  "model": "scb10x/typhoon-asr-realtime",
  "device": "cuda",
  "boost": {
    "enabled": false,
    "phrases": [],
    "alpha": 3.0
  }
}
```

### Read the word boost

`GET /boost` shows the current phrases and strength.

```bash
curl http://localhost:8000/boost
```

### Change the word boost

`PUT /boost` changes the phrases and strength while the server runs. `alpha` must be 0 or more. Set it to `0` to stop boosting. Boost only applies when `ASR_BOOST=on`. With `ASR_BOOST=off`, the new values are saved but not used. `enabled` shows whether boost is applied.

```bash
curl -X PUT http://localhost:8000/boost \
  -H "Content-Type: application/json" \
  -d '{"phrases": ["เมเปิ้ล", "Maple"], "alpha": 3.0}'
```

Response:

```json
{
  "phrases": ["เมเปิ้ล", "Maple"],
  "alpha": 3.0
}
```

Changes made with `PUT /boost` last only until the server restarts. To keep them, change `.env`.

## Help

- Check the server is up with `GET /health`.
- If the model fails to load, check that the model name in `.env` is correct and that you have internet access for the first download.
- For developer setup, tests, and code layout, see [docs/contributing.md](docs/contributing.md).

## More

| Topic | Page |
|---|---|
| Developer setup, tests, and code layout | [docs/contributing.md](docs/contributing.md) |
