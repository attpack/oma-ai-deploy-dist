#!/usr/bin/env bash
# wire-agent.sh — Phase 3 agent wiring for oma-ai-deploy (re-runnable).
#
# Points a coding agent (Pi or Hermes) at the local Lemonade model, makes it
# the Omarchy default agent, and smoke-tests it end to end. Safe to re-run at
# any time; also invoked as the final step of scripts/smoke.sh.
#
# Usage:
#   bash scripts/wire-agent.sh                      # interactive selection
#   bash scripts/wire-agent.sh --agent pi|hermes|both|skip
#   bash scripts/wire-agent.sh --agent both --yes   # non-interactive
#
# Model strategy (Lemonade holds ONE llamacpp model at a time):
#   pi     -> Qwen3-8B-GGUF-Q4_K_M          (fits 16GB VRAM, ~104 tok/s)
#   hermes -> Qwen3-30B-A3B-Instruct-2507   (native 256K ctx; Hermes requires
#                                            >= 64K, loaded here at 65536)
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"

LEMONADE_URL="http://127.0.0.1:13305"
MODEL_PI="Qwen3-8B-GGUF-Q4_K_M"
MODEL_HERMES="Qwen3-30B-A3B-Instruct-2507-GGUF-Q4_K_M"
HERMES_MIN_CTX=65536

log()  { printf '\n== %s ==\n' "$1"; }
have() { command -v "$1" >/dev/null 2>&1; }

# lemonade status --json lists only LOADED models (the /api/v1/models list
# includes downloaded ones — do not use it for detection). `lemonade load`
# on a busy server auto-evicts the occupant (Max Models/Type 1).
load_model() {
  local model="$1"; shift
  local current
  current=$(lemonade status --json 2>/dev/null | python3 -c 'import json,sys
try:
    d = json.load(sys.stdin)
except Exception:
    d = {}
loaded = [m.get("model_name", "") for m in d.get("models", []) if m.get("status") == "ready"]
print(loaded[0] if loaded else "")' 2>/dev/null)
  if [ "$current" = "$model" ]; then
    log "Model already loaded: $model"
    return 0
  fi
  [ -n "$current" ] && log "Server holds '$current' — loading '$model' auto-evicts it"
  log "Loading $model $*"
  lemonade load "$model" "$@" || return 1
}

install_pi() {
  if have pi; then
    log "pi already installed: $(pi --version 2>&1 | head -1)"
  else
    log "Installing pi-coding-agent (SYSTEM CHANGE — take an omarchy-snapshot first if you haven't)"
    omarchy pkg add pi-coding-agent || return 1
  fi
  mkdir -p "$HOME/.pi/agent"
  cat > "$HOME/.pi/agent/models.json" <<JSON
{
  "providers": {
    "lemonade": {
      "baseUrl": "$LEMONADE_URL/api/v1",
      "api": "openai-completions",
      "apiKey": "***",
      "models": [ { "id": "$MODEL_PI" } ]
    }
  }
}
JSON
  python3 - "$HOME/.pi/agent/settings.json" "$MODEL_PI" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
s = json.loads(p.read_text()) if p.exists() else {}
s.update({
    "defaultProvider": "lemonade",
    "defaultModel": sys.argv[2],
    # Qwen3 thinking mode eats the token budget on small local models.
    "defaultThinkingLevel": "off",
    "modelThinkingLevels": {f"lemonade/{sys.argv[2]}": "off"},
})
p.write_text(json.dumps(s, indent=2) + "\n")
print(f"merged defaults into {p}")
PY
}

install_hermes() {
  if have hermes; then
    log "hermes already installed: $(hermes --version 2>&1 | head -1)"
  else
    log "Installing Hermes CLI (SYSTEM CHANGE — take an omarchy-snapshot first if you haven't)"
    omarchy-install-hermes-cli --now || return 1
  fi
  # The Omarchy package seeds a pinned (possibly months-old) commit; fast-forward
  # so the deploy always finishes on the current release. No-op when already
  # current. Restarts any running Hermes gateway (desktop app) — fine on a fresh box.
  log "Updating hermes to latest (may take a few minutes: fetch + venv rebuild)"
  if timeout 1500 hermes update --yes >/tmp/oma-ai-hermes-update.log 2>&1; then
    log "hermes now at: $(hermes --version 2>&1 | head -1)"
  else
    log "WARNING: 'hermes update' failed — continuing with the installed version"
    tail -5 /tmp/oma-ai-hermes-update.log 2>/dev/null
  fi
  # Config via `hermes config set` only — never hand-edit config.yaml.
  hermes config set providers.lemonade.name lemonade               >/dev/null || return 1
  hermes config set providers.lemonade.base_url "$LEMONADE_URL/v1" >/dev/null || return 1
  hermes config set providers.lemonade.api_mode openai             >/dev/null || return 1
  hermes config set providers.lemonade.api_key local               >/dev/null || return 1  # dummy: unauthenticated LAN server
  hermes config set providers.lemonade.context_length "$HERMES_MIN_CTX" >/dev/null || return 1
  hermes config set providers.lemonade.models "[\"$MODEL_HERMES\"]"       >/dev/null || return 1
  hermes config set model.provider lemonade                        >/dev/null || return 1
  hermes config set model.default "$MODEL_HERMES"                  >/dev/null || return 1
  log "hermes configured for $MODEL_HERMES (ctx $HERMES_MIN_CTX)"
}

smoke_pi() {
  load_model "$MODEL_PI" || return 1
  log "pi smoke test"
  timeout 120 pi -p "Reply with exactly: OK" --no-session 2>&1 | tail -3
}

smoke_hermes() {
  load_model "$MODEL_HERMES" --ctx-size "$HERMES_MIN_CTX" --save-options || return 1
  log "hermes smoke test (first run prefills a large system prompt — may take minutes)"
  timeout 560 hermes chat -q "Reply with exactly: OK" 2>&1 | tail -12
}

set_default_agent() {
  local name="$1"
  log "Setting Omarchy default agent: $name"
  # --select writes ~/.config/omarchy/defaults/agent WITHOUT launching the
  # agent (plain `omarchy default agent` also opens it in a terminal).
  timeout 30 omarchy default agent --select "$name" 2>&1 | tail -2 || true
  log "default agent file: $(cat "$HOME/.config/omarchy/defaults/agent" 2>/dev/null)"
}

# ---- selection ----
AGENT=""
ASSUME_YES=0
while [ $# -gt 0 ]; do
  case "$1" in
    --agent)  AGENT="${2:-}"; shift 2 ;;
    --agent=*) AGENT="${1#*=}"; shift ;;
    --yes|-y) ASSUME_YES=1; shift ;;
    -h|--help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$AGENT" ]; then
  echo "Select the agent to wire up (reversible — re-run this script any time to switch)."
  echo
  echo "  1) pi     — Omarchy's built-in coding agent + the small Qwen3-8B model."
  echo "              Fastest (~104 tok/s, fully GPU-resident, ~40K ctx) — snappy for"
  echo "              everyday edits, but the smallest model, so weakest on hard tasks."
  echo "  2) hermes — a full-featured agent + the large Qwen3-30B-A3B MoE model."
  echo "              More capable at coding, but slower (~37 tok/s, partly CPU-offloaded)"
  echo "              and it requires >=64K ctx — the 8B's ~40K window is too small, so"
  echo "              Hermes pairs with the 30B (256K native)."
  echo "  3) both   — wire + smoke-test both, then choose the Omarchy default."
  echo "  4) skip   — no agent now (add one later: bash scripts/wire-agent.sh)"
  echo
  echo "You can change the default agent or model later — nothing here is permanent."
  read -r -p "choice [1-4] " c
  case "$c" in
    1) AGENT=pi ;;
    2) AGENT=hermes ;;
    3) AGENT=both ;;
    4) AGENT=skip ;;
    *) echo "invalid choice" >&2; exit 2 ;;
  esac
fi

case "$AGENT" in
  skip)
    log "skipped — nothing to do"
    ;;
  pi)
    install_pi && smoke_pi && set_default_agent pi
    ;;
  hermes)
    install_hermes && smoke_hermes && set_default_agent hermes
    ;;
  both)
    install_pi || exit 1
    install_hermes || exit 1
    smoke_pi || exit 1
    smoke_hermes || exit 1
    if [ "$ASSUME_YES" = "1" ]; then
      set_default_agent hermes
    else
      read -r -p "Which agent should be the Omarchy default? [pi/hermes] " d
      case "$d" in
        pi) set_default_agent pi ;;
        *)  set_default_agent hermes ;;
      esac
    fi
    ;;
  *)
    echo "unknown agent: $AGENT (expected pi|hermes|both|skip)" >&2
    exit 2
    ;;
esac

log "wire-agent complete — launch via the Omarchy menu (Super+Space) or the agent command"