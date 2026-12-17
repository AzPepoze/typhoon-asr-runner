#!/usr/bin/env bash
set -euo pipefail

# ============================
# Config
# ============================

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$PROJECT_DIR/.env"
ENV_EXAMPLE="$PROJECT_DIR/.env.example"
VENV_DIR="$PROJECT_DIR/.venv"
RUN_DIR="$PROJECT_DIR/.run"
PID_FILE="$RUN_DIR/server.pid"
LOG_FILE="$RUN_DIR/server.log"
STOP_WAIT_SECONDS=15

# ============================
# Helpers
# ============================

log() {
    echo "[setup] $*"
}

die() {
    echo "[setup] error: $*" >&2
    exit 1
}

require_uv() {
    command -v uv >/dev/null 2>&1 || die "uv is not installed. See https://docs.astral.sh/uv/getting-started/installation/"
}

require_installed() {
    [[ -d "$VENV_DIR" ]] || die "not installed yet. Run: ./setup.sh install"
}

read_pid() {
    cat "$PID_FILE"
}

is_running() {
    [[ -f "$PID_FILE" ]] && kill -0 "$(read_pid)" 2>/dev/null
}

wait_for_exit() {
    local pid="$1"
    for _ in $(seq 1 "$STOP_WAIT_SECONDS"); do
        kill -0 "$pid" 2>/dev/null || return 0
        sleep 1
    done
    return 1
}

copy_env_if_missing() {
    if [[ -f "$ENV_FILE" ]]; then
        log "keeping existing .env"
    else
        cp "$ENV_EXAMPLE" "$ENV_FILE"
        log "created .env from .env.example"
    fi
}

# ============================
# Commands
# ============================

install_server() {
    require_uv
    copy_env_if_missing
    log "installing dependencies with uv"
    (cd "$PROJECT_DIR" && uv sync --frozen --no-dev)
    log "installed. Start it with: ./setup.sh start"
}

uninstall_server() {
    stop_server
    rm -rf "$VENV_DIR" "$RUN_DIR"
    log "removed .venv and .run"
    log "kept .env (your settings)"
    log "kept the model cache in ~/.cache/huggingface (delete it by hand to free space)"
}

start_server() {
    require_uv
    require_installed
    if is_running; then
        log "already running (pid $(read_pid))"
        return 0
    fi
    mkdir -p "$RUN_DIR"
    (
        cd "$PROJECT_DIR"
        setsid uv run --no-sync python -m src.main >>"$LOG_FILE" 2>&1 </dev/null &
        echo $! >"$PID_FILE"
    )
    log "started (pid $(read_pid)). Log: $LOG_FILE"
    log "the server answers once the model has loaded (first start can take a while). Check with: curl http://localhost:8000/health"
}

stop_server() {
    if ! is_running; then
        log "not running"
        rm -f "$PID_FILE"
        return 0
    fi
    local pid
    pid="$(read_pid)"
    kill -TERM -- "-$pid"
    if ! wait_for_exit "$pid"; then
        log "did not stop in ${STOP_WAIT_SECONDS}s, forcing"
        kill -KILL -- "-$pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
    log "stopped"
}

show_usage() {
    echo "Usage: ./setup.sh {install|start|stop|uninstall}"
}

# ============================
# Entry point
# ============================

main() {
    case "${1:-}" in
        install) install_server ;;
        start) start_server ;;
        stop) stop_server ;;
        uninstall) uninstall_server ;;
        *) show_usage; exit 1 ;;
    esac
}

main "$@"
