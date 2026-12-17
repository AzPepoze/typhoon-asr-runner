# Contributing

This page is for developers. For setup as a user, see the [README](../README.md).

## Dev mode

Start the server with auto-reload on code changes:

```bash
uv sync
uv run task dev
```

Start it the way a release runs it:

```bash
uv run task start
```

Or use the same commands as a user: `./setup.sh install`, `./setup.sh start`, `./setup.sh stop`, `./setup.sh uninstall`. `setup.sh` runs everything through `uv`.

## Tests

The tests use a fake engine. They do not load the model, so no GPU is needed.

```bash
uv run task test
```

The test run sets `ASR_SKIP_PRELOAD=1`. This stops the app from loading the model at startup.

## Code layout

| Path | What it does |
|---|---|
| `src/config.py` | Reads settings from `.env` and the environment. Sets up the logger. |
| `src/core/audio.py` | Turns an upload (WAV or raw PCM) into 16 kHz mono samples. |
| `src/core/asr.py` | Loads the Typhoon ASR model once. Runs transcription and word boost. |
| `src/main.py` | FastAPI app: the endpoints and startup. |
| `tests/test_api.py` | Tests for the helpers and endpoints. |

## Settings

Every setting is listed in `.env.example`. Add a new one in `src/config.py` and document it there.
