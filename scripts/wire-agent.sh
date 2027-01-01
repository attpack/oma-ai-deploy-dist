#!/usr/bin/env bash
# wire-agent.sh — Phase 3 agent wiring for oma-ai-deploy (re-runnable).
#
# Points a coding agent (Pi or Hermes) at a local model, makes it the Omarchy
# default agent, and smoke-tests it end to end. Safe to re-run at any time;
# also invoked as the final step of scripts/smoke.sh.
#
# Usage:
#   bash scripts/wire-agent.sh                          # interactive selection
#   bash scripts/wire-agent.sh --agent pi|hermes|both|skip
#   bash scripts/wire-agent.sh --backend lemonade|omarchy
#   bash scripts/wire-agent.sh --agent both --yes       # non-interactive
#   bash scripts/wire-agent.sh --select-only              # print the menu, echo
#       the choice on stdout, exit (smoke.sh asks BEFORE any model pull)
#
# Backends:
#   lemonade (default) — Lemonade Server + curated Qwen3 models. It holds ONE
#       llamacpp model at a time: pi -> Qwen3-8B (~104 tok/s), hermes ->
#       Qwen3-30B-A3B (Hermes needs >=64K ctx; loaded here at 65536).
#   omarchy — an omarchy-models recipe model (auto-picked for this machine and
#       served at an OpenAI-compatible endpoint); both agents share the one model.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"

if command -v oma-ai >/dev/null 2>&1; then
  OMA=(oma-ai)
else
  OMA=(uv run oma-ai)
fi

# ---- backend-aware wiring variables ----
# Defaults are the tested Lemonade path; --backend omarchy repoints everything
# at the omarchy-models endpoint (discovered at runtime, see below).
LEMONADE_URL="http://127.0.0.1:13305"
MODEL_PI="Qwen3-8B-GGUF-Q4_K_M"
MODEL_HERMES="Qwen3-30B-A3B-Instruct-2507-GGUF-Q4_K_M"
# Whitelist id of the Hermes model (source of truth: src/oma_ai/data/whitelist.json).
# `oma-ai ensure-model` resolves repo/quant from it, so the download can't drift.
MODEL_HERMES_ID="qwen3-30b-a3b-q4-km"
HERMES_MIN_CTX=65536

BACKEND="lemonade"
PROVIDER="lemonade"
PI_BASE_URL="$LEMONADE_URL/api/v1"
HERMES_BASE_URL="$LEMONADE_URL/v1"
PI_MODEL="$MODEL_PI"
HERMES_MODEL="$MODEL_HERMES"
HERMES_CTX="$HERMES_MIN_CTX"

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

# Start the omarchy-models recipe model (if needed) and wait for its endpoint.
ensure_omarchy_running() {
  log "ensuring omarchy model is running: $OMARCHY_MODEL_ID"
  omarchy-models start "$OMARCHY_MODEL_ID" >/dev/null 2>&1 || true
  local i
  for i in $(seq 1 30); do
    if curl -sf "${OMARCHY_ENDPOINT}/models" >/dev/null 2>&1; then
      log "omarchy model endpoint is up: $OMARCHY_ENDPOINT"
      return 0
    fi
    sleep 2
  done
  log "WARNING: omarchy model endpoint not responding after 60s (continuing anyway)"
  return 0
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
    "$PROVIDER": {
      "baseUrl": "$PI_BASE_URL",
      "api": "openai-completions",
      "apiKey": "***",
      "models": [ { "id": "$PI_MODEL" } ]
    }
  }
}
JSON
  python3 - "$HOME/.pi/agent/settings.json" "$PROVIDER" "$PI_MODEL" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
provider = sys.argv[2]
model = sys.argv[3]
s = json.loads(p.read_text()) if p.exists() else {}
s.update({
    "defaultProvider": provider,
    "defaultModel": model,
    # Qwen3 thinking mode eats the token budget on small local models.
    "defaultThinkingLevel": "off",
    "modelThinkingLevels": {f"{provider}/{model}": "off"},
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
  hermes config set providers.$PROVIDER.name "$PROVIDER"               >/dev/null || return 1
  hermes config set providers.$PROVIDER.base_url "$HERMES_BASE_URL" >/dev/null || return 1
  hermes config set providers.$PROVIDER.api_mode openai             >/dev/null || return 1
  hermes config set providers.$PROVIDER.api_key local               >/dev/null || return 1  # dummy: unauthenticated LAN server
  hermes config set providers.$PROVIDER.context_length "$HERMES_CTX" >/dev/null || return 1
  hermes config set providers.$PROVIDER.models "[\"$HERMES_MODEL\"]"       >/dev/null || return 1
  hermes config set model.provider "$PROVIDER"                        >/dev/null || return 1
  hermes config set model.default "$HERMES_MODEL"                  >/dev/null || return 1
  log "hermes configured for $HERMES_MODEL (ctx $HERMES_CTX)"
}

smoke_pi() {
  if [ "$BACKEND" = "omarchy" ]; then
    ensure_omarchy_running || return 1
  else
    load_model "$PI_MODEL" || return 1
  fi
  log "pi smoke test"
  timeout 120 pi -p "Reply with exactly: OK" --no-session 2>&1 | tail -3
}

smoke_hermes() {
  if [ "$BACKEND" = "omarchy" ]; then
    ensure_omarchy_running || return 1
  else
    # Hermes pairs with the 30B, which the installer does not pull by default
    # (only the 8B). Download it now if missing - ensure-model is a no-op when
    # it is already present, and never loads (load_model below does, with the
    # 64K ctx Hermes requires).
    #
    # The 30B is a ~18 GB download, so confirm first (standing rule: no model is
    # pulled until the user has chosen). `--yes` skips the prompt; with no
    # terminal available it is skipped, never surprise-pulled. Pi uses the 8B
    # the wizard already installed — no extra download.
    if [ "$ASSUME_YES" != "1" ]; then
      log "Hermes needs the ~18 GB Qwen3-30B-A3B (>=64K ctx); Pi uses the 8B."
      printf '  Download the ~18 GB Qwen3-30B for Hermes? [y/N] ' >&2
      reply=""
      IFS= read -r reply </dev/tty 2>/dev/null || IFS= read -r reply || reply=""
      case "$reply" in
        [yY]|[yY][eE][sS]) ;;
        *) log "skipping the Hermes 30B download (re-run with --yes, or wire Pi instead)"
           return 1 ;;
      esac
    fi
    "${OMA[@]}" ensure-model --model "$MODEL_HERMES_ID" || return 1
    load_model "$HERMES_MODEL" --ctx-size "$HERMES_CTX" --save-options || return 1
  fi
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

# ---- argument selection ----
AGENT=""
ASSUME_YES=0
SELECT_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --agent)  AGENT="${2:-}"; shift 2 ;;
    --agent=*) AGENT="${1#*=}"; shift ;;
    --backend) BACKEND="${2:-}"; shift 2 ;;
    --backend=*) BACKEND="${1#*=}"; shift ;;
    --select-only) SELECT_ONLY=1; shift ;;
    --yes|-y) ASSUME_YES=1; shift ;;
    -h|--help) sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

# ---- omarchy backend: discover the active model (id + endpoint + context) ----
if [ "$BACKEND" = "omarchy" ]; then
  OMARCHY_JSON="$("${OMA[@]}" omarchy-model --json 2>/dev/null)"
  if [ -z "$OMARCHY_JSON" ] || [ "$OMARCHY_JSON" = "null" ]; then
    echo "error: no omarchy model is set up yet." >&2
    echo "       run: ${OMA[*]} omarchy-model --use   (then re-run this script)" >&2
    exit 1
  fi
  {
    read -r OMARCHY_MODEL_ID
    read -r OMARCHY_ENDPOINT
    read -r OMARCHY_CONTEXT
  } < <(printf '%s' "$OMARCHY_JSON" | python3 -c '
import json, sys
d = json.load(sys.stdin)
print(d["model_id"])
print(d["endpoint"])
print(d["context"])
')
  PROVIDER="omarchy-models"
  PI_BASE_URL="$OMARCHY_ENDPOINT"
  HERMES_BASE_URL="$OMARCHY_ENDPOINT"
  PI_MODEL="$OMARCHY_MODEL_ID"
  HERMES_MODEL="$OMARCHY_MODEL_ID"
  HERMES_CTX="$OMARCHY_CONTEXT"
  log "omarchy backend: model=$OMARCHY_MODEL_ID endpoint=$OMARCHY_ENDPOINT ctx=$OMARCHY_CONTEXT"
  if [ "${OMARCHY_CONTEXT:-0}" -lt 65536 ] 2>/dev/null; then
    log "NOTE: this model's context ($OMARCHY_CONTEXT) is below Hermes's 64K minimum —"
    log "      Hermes may refuse it; Pi will still work."
  fi
elif [ "$BACKEND" != "lemonade" ]; then
  echo "unknown backend: $BACKEND (expected lemonade|omarchy)" >&2
  exit 2
fi

# ---- agent selection ----
# Menu text goes to STDERR so --select-only can capture just the choice on
# stdout: smoke.sh asks the agent BEFORE any model is pulled (the answer
# decides which models the deploy downloads), then wires with --agent later.
if [ -z "$AGENT" ]; then
  {
  echo "Select the agent to wire up (reversible — re-run this script any time to switch)."
  echo
  if [ "$BACKEND" = "omarchy" ]; then
    echo "  Backend: the omarchy-models recipe model ($OMARCHY_MODEL_ID) — both agents"
    echo "  share the single model omarchy-models picked for this machine."
    echo
    echo "  1) pi     — Omarchy's built-in coding agent (lighter, snappy interface)."
    echo "  2) hermes — a full-featured agent (stronger on hard tasks, bigger system prompt)."
    echo "  3) both   — wire + smoke-test both, then choose the Omarchy default."
    echo "  4) skip   — no agent now (add one later: bash scripts/wire-agent.sh)"
  else
    echo "  1) pi     — Omarchy's built-in coding agent + the small Qwen3-8B model."
    echo "              Fastest (~104 tok/s, fully GPU-resident, ~40K ctx) — snappy for"
    echo "              everyday edits, but the smallest model, so weakest on hard tasks."
    echo "  2) hermes — a full-featured agent + the large Qwen3-30B-A3B MoE model."
    echo "              More capable at coding, but slower (~37 tok/s, partly CPU-offloaded)"
    echo "              and it requires >=64K ctx — the 8B's ~40K window is too small, so"
    echo "              Hermes pairs with the 30B (256K native)."
    echo "  3) both   — wire + smoke-test both, then choose the Omarchy default."
    echo "  4) skip   — no agent now (add one later: bash scripts/wire-agent.sh)"
  fi
  echo
  echo "You can change the default agent or model later — nothing here is permanent."
  } >&2
  read -r -p "choice [1-4] " c
  case "$c" in
    1) AGENT=pi ;;
    2) AGENT=hermes ;;
    3) AGENT=both ;;
    4) AGENT=skip ;;
    *) echo "invalid choice" >&2; exit 2 ;;
  esac
fi

# --select-only: print the chosen agent on stdout and exit. smoke.sh captures
# it and does the wiring itself after the model steps; nothing is installed or
# recorded here.
if [ "$SELECT_ONLY" = "1" ]; then
  echo "$AGENT"
  exit 0
fi

# ---- record deploy state + back up agent configs (the `oma-ai reset` safety net) ----
# Runs BEFORE any config is touched, so reset can always restore the pre-deploy
# state. Best-effort: if this fails, reset just falls back to detection, so warn
# rather than abort the deploy.
RECORD_ARGS=(deploy-record --backend "$BACKEND")
if [ "$BACKEND" = "omarchy" ]; then
  RECORD_ARGS+=(--recipe "$OMARCHY_MODEL_ID")
else
  RECORD_ARGS+=(--model "$MODEL_PI" --model "$MODEL_HERMES")
fi
if [ -n "$AGENT" ] && [ "$AGENT" != "skip" ]; then
  RECORD_ARGS+=(--agents "$AGENT")
fi
"${OMA[@]}" "${RECORD_ARGS[@]}" || log "WARNING: could not record deploy state - 'oma-ai reset' will rely on detection"

WIRING_RC=0
case "$AGENT" in
  skip)
    log "skipped — nothing to do"
    ;;
  pi)
    install_pi && smoke_pi && set_default_agent pi || WIRING_RC=$?
    ;;
  hermes)
    install_hermes && smoke_hermes && set_default_agent hermes || WIRING_RC=$?
    ;;
  both)
    if install_pi && install_hermes && smoke_pi && smoke_hermes; then
      if [ "$ASSUME_YES" = "1" ]; then
        set_default_agent hermes
      else
        read -r -p "Which agent should be the Omarchy default? [pi/hermes] " d
        case "$d" in
          pi) set_default_agent pi ;;
          *)  set_default_agent hermes ;;
        esac
      fi
    else
      WIRING_RC=1
    fi
    ;;
  *)
    echo "unknown agent: $AGENT (expected pi|hermes|both|skip)" >&2
    exit 2
    ;;
esac

if [ "$WIRING_RC" != "0" ]; then
  log "wire-agent FAILED — the agent may be left pointing at an unreachable model"
  log "Clean it up with the safety net:   oma-ai reset"
  log "(removes the models, restores the agent configs, stops the server)"
  exit "$WIRING_RC"
fi

# Leave the benchmark/share skill with the agent we just wired, so the user can
# ask their agent to "benchmark my model" or "share my setup". Re-runnable;
# best-effort — a missing skill never fails an otherwise-good deploy.
if [ "$AGENT" != "skip" ]; then
  log "installing the oma-ai skills for the agent"
  "${OMA[@]}" skills install --agent "$AGENT" || log "WARNING: could not install agent skills"
fi

log "wire-agent complete — launch via the Omarchy menu (Super+Space) or the agent command"