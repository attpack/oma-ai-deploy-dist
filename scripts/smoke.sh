#!/usr/bin/env bash
# oma-ai-deploy smoke test — run on the test machine.
#
# Usage: git clone <repo> && cd oma-ai-deploy && uv sync && bash scripts/smoke.sh
#
# Flow:
#   0. Pre-flight: system update / kernel check — runs FIRST and stops before any
#      work if updates are pending (a pending kernel update means the machine
#      should be updated + rebooted before anything is deployed on top of it).
#   1. Choose a model backend:
#        lemonade (default) — Lemonade Server + curated Qwen3 models (whitelist).
#        omarchy            — omarchy-models recipe (Omarchy's built-in system).
#   2. Read-only steps (detect, plan), then an omarchy-snapshot offer, then the
#      system-modifying deploy steps. The final step wires a coding agent
#      (Pi/Hermes) to the local model; re-runnable via scripts/wire-agent.sh.
#
# Set OMA_AI_BACKEND=lemonade|omarchy to skip the backend prompt (automation).
set -uo pipefail

if command -v oma-ai >/dev/null 2>&1; then
  OMA=(oma-ai)
else
  OMA=(uv run oma-ai)
fi

# ---- Presentation helpers (colour, boxes, symbols, pauses) ----
# Colour auto-disables when stdout isn't a terminal or NO_COLOR is set, so the
# script stays clean when piped or run under automation.
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
  R=$'\033[0m'; B=$'\033[1m'; D=$'\033[2m'
  RED=$'\033[31m'; GRN=$'\033[32m'; YLW=$'\033[33m'; BLU=$'\033[34m'; CYN=$'\033[36m'
else
  R=''; B=''; D=''; RED=''; GRN=''; YLW=''; BLU=''; CYN=''
fi

hr() { printf '%s\n' "${D}────────────────────────────────────────────────────────────${R}"; }

title() {
  hr
  printf '%s\n' "${B}${CYN} 🍜 oma-ai-deploy${R}   ${D}local AI for Omarchy${R}"
  hr
}

# Step banner: step "1/8" "detect (read-only)"
step() { printf '\n%s\n' "${B}${CYN}▌${R} ${B}$1${R} ${D}$2${R}"; }

ok()   { printf '%s\n' "${GRN}  ✓${R} $*"; }
err()  { printf '%s\n' "${RED}  ✗${R} $*" >&2; }
warn() { printf '%s\n' "${YLW}  ⚠${R} $*"; }
info() { printf '%s\n' "${BLU}  ℹ${R} $*"; }
proc() { printf '%s\n' "${D}      $*${R}"; }

# Boxed panel of plain-text lines (keep the body ASCII — width is by char count).
panel() {
  local -a lines=("$@")
  local line width=0 fill
  for line in "${lines[@]}"; do
    (( ${#line} > width )) && width=${#line}
  done
  fill=$(printf '─%.0s' $(seq 1 $((width + 2))))
  printf '%s\n' "${CYN}╭${fill}╮${R}"
  for line in "${lines[@]}"; do
    printf '%s\n' "${CYN}│${R} $(printf '%-*s' "$width" "$line") ${CYN}│${R}"
  done
  printf '%s\n' "${CYN}╰${fill}╯${R}"
}

# Deliberate pause so important info isn't missed. Skipped when non-interactive.
pause() {
  [ -t 0 ] || return 0
  printf '\n%s' "${B}▶ Press Enter to continue…${R} "
  read -r _ || true
}

# Ask a yes/no-or-default question; returns 0 for yes (default yes), 1 for no.
ask_yn() {  # ask_yn "question [y/N] " -> sets reply (empty = no / no input)
  read -r -p "${B}${CYN}▶${R} $1" reply || reply=""
}

# A step failed AFTER the AI setup began, so the machine may be left with an
# incomplete or unreachable model / a dangling agent config. Point at the
# safety net instead of a bare exit code - `oma-ai reset` removes it cleanly.
fail_reset() {  # fail_reset "what went wrong"
  err "$1"
  echo
  panel \
    "The AI setup may be incomplete, or the model may not be reachable." \
    "Clean it up with the safety net before troubleshooting:" \
    "" \
    "    oma-ai reset" \
    "" \
    "Removes the model(s), restores the agent configs, and stops the server." \
    "Add --purge to also remove the installed packages."
  pause
  exit 1
}

title

# ---- Pre-flight: update / kernel check (FIRST, before anything else) ----
step "pre-flight" "update / kernel check (read-only)"
kernel_gate() {
  local reboot_pending=0 updates pending
  if ! command -v pacman >/dev/null 2>&1; then
    warn "pacman not found - skipping kernel check (non-Omarchy host?)"
    return 0
  fi

  if command -v omarchy >/dev/null 2>&1; then
    # Omarchy: authoritative pending-update check. It refreshes the pacman sync
    # DB, which is stale straight off install media — the fresh-install case
    # where a bare `pacman -Qu` silently misses a pending kernel update.
    # Exit 0 = updates pending, exit 1 = up to date.
    export OMARCHY_PATH="${OMARCHY_PATH:-/usr/share/omarchy}"
    if updates="$(timeout 90 omarchy update available </dev/null 2>/dev/null)"; then
      warn "System updates are pending (on Omarchy this usually includes the kernel):"
      printf '%s\n' "$updates" | sed 's/^/       /' | head -25
      reboot_pending=1
    fi
  else
    # Non-Omarchy fallback: pacman -Qu (may be stale on fresh installs).
    pending="$(pacman -Qu 2>/dev/null | grep -E '^(linux|linux-[a-z0-9.-]+|zen-kernel)[[:space:]]' || true)"
    if [ -n "$pending" ]; then
      warn "Kernel-related updates are pending (run 'sudo pacman -Sy' first for fresh info):"
      printf '%s\n' "$pending" | sed 's/^/       /'
      reboot_pending=1
    fi
  fi

  # Updated-but-not-rebooted: the running kernel's module dir is gone.
  if [ ! -d "/usr/lib/modules/$(uname -r)" ]; then
    warn "Running kernel '$(uname -r)' has no module directory - a kernel update"
    warn "was installed but the machine has not been rebooted into it."
    reboot_pending=1
  fi

  if [ "$reboot_pending" = "1" ]; then
    echo
    panel \
      "Updates are pending. The recommended order is:" \
      "" \
      "  1) update   Super+Space > Update... > Omarchy  (or: omarchy update)" \
      "              (Omarchy snapshots automatically first, so a restore" \
      "               point is created for you - no separate step needed)" \
      "  2) reboot   a pending kernel update needs a reboot to take effect" \
      "  3) re-run   run this script again once you are back up"
    ask_yn "Continue the AI setup anyway, without updating first? (not recommended) [y/N] "
    case "$reply" in
      [yY]*) return 0 ;;
      *) return 1 ;;
    esac
  fi
  ok "Kernel state OK for deploy."
  return 0
}

if ! kernel_gate; then
  echo
  warn "Setup stopped - nothing on your system was changed. This is intentional."
  info "Finish the update + reboot first (steps above), then run this script again."
  pause
  exit 1
fi
echo

# ---- Re-run detection: is there an existing AI deploy? (read-only) ----
# The most important re-run is the repair case ("it's broken"), so this floor is
# pure script - it never depends on a coding agent (which may be the broken
# part). An agent-led upgrade (v2, docs/redeploy-spec.md) layers on top of the
# "update" choice later. Degrades gracefully: if recheck can't run or the parse
# fails, we simply continue with the normal guided flow.
RECHECK_DEPLOYED=""
RECHECK_JSON=""
if RECHECK_JSON="$("${OMA[@]}" recheck --json 2>/dev/null)"; then
  RECHECK_DEPLOYED=$(RECHECK_JSON="$RECHECK_JSON" python3 -c '
import json, os
try:
    print("yes" if json.loads(os.environ["RECHECK_JSON"]).get("has_deployment") else "no")
except Exception:
    print("no")
' 2>/dev/null || echo "no")
fi

if [ "$RECHECK_DEPLOYED" = "yes" ]; then
  step "re-check" "an AI deploy is already on this machine (read-only)"
  RECHECK_JSON="$RECHECK_JSON" python3 -c '
import json, os
d = json.loads(os.environ["RECHECK_JSON"])
print("  backend: " + (d.get("backend") or "-"))
print("  models:  " + (", ".join(d.get("recorded_models") or []) or "-"))
print("  agents:  " + (", ".join(d.get("recorded_agents") or []) or "-"))
if d.get("backend") == "lemonade" and d.get("gpu_matched"):
    if d.get("drift"):
        print()
        print("  The current whitelist suggests: " + (d.get("suggested_model_name") or "-"))
        print("  You do not have it yet. Update installs it and re-wires the agents.")
    else:
        print("  You are on the current whitelist suggestion.")
    removed = d.get("removed_models") or []
    if removed:
        print("  No longer offered by the whitelist: " + ", ".join(removed))
'
  echo
  if [ -t 0 ]; then
    panel \
      "This machine already has an AI deploy. What would you like to do?" \
      "" \
      "  1) Update  - follow the current whitelist (install any newly" \
      "               suggested model, then re-run the guided setup)" \
      "  2) Revert  - remove the AI setup entirely (oma-ai reset)" \
      "  3) Exit    - change nothing"
    rerun_choice=""
    read -r -p "${B}${CYN}▶${R} choice [1-3, default 1] " rerun_choice
    case "$rerun_choice" in
      2)
        step "revert" "removing the AI setup (oma-ai reset)"
        if "${OMA[@]}" reset --yes; then
          ok "Reverted to pre-install. Re-run this script any time for a fresh setup."
        else
          err "reset reported an issue - run 'oma-ai reset' again to inspect."
        fi
        pause
        exit 0
        ;;
      3)
        info "Nothing changed. Re-run this script any time."
        pause
        exit 0
        ;;
      *)
        ok "Updating to the current whitelist - continuing with the guided setup."
        ;;
    esac
  else
    info "existing deploy detected; non-interactive run - continuing with the guided setup (update)."
  fi
  echo
fi

# ---- Backend choice ----
step "choose" "model backend"
panel \
  "1) oma-ai default - Lemonade Server + curated Qwen3 models." \
  "   The tested path: small, fast models with an explicit VRAM fit." \
  "" \
  "2) Omarchy recipe - omarchy-models, Omarchy's built-in system." \
  "   Picks the best model for this machine and checks VRAM/RAM fit" \
  "   for you - no AI or memory knowledge needed."
if [ -n "${OMA_AI_BACKEND:-}" ]; then
  BACKEND="$OMA_AI_BACKEND"
  info "backend (from OMA_AI_BACKEND env): $BACKEND"
else
  read -r -p "${B}${CYN}▶${R} backend [1-2, default 1] " backend_choice
  case "$backend_choice" in
    2) BACKEND=omarchy ;;
    *) BACKEND=lemonade ;;
  esac
fi
case "$BACKEND" in
  lemonade|omarchy) ok "using backend: $BACKEND" ;;
  *) err "invalid OMA_AI_BACKEND: '$BACKEND' (expected lemonade|omarchy)"; exit 2 ;;
esac
echo

# ---- Agent choice (Lemonade backend) — asked BEFORE any model is pulled ----
# The agent decides which model(s) we download: Pi -> the Qwen3-8B, Hermes ->
# the Qwen3-30B-A3B (it needs >=64K ctx). Asking now means a Hermes-only deploy
# never pulls the 8B it would not use. wire-agent.sh --select-only shows its menu
# on stderr and echoes just the choice on stdout (nothing is installed here). The
# omarchy backend shares one recipe model across both agents, so it asks at the
# end instead. Set OMA_AI_AGENT=pi|hermes|both|skip to skip this prompt.
AGENT=""
if [ "$BACKEND" = "lemonade" ]; then
  step "choose" "coding agent"
  if [ -n "${OMA_AI_AGENT:-}" ]; then
    AGENT="$OMA_AI_AGENT"
  elif AGENT="$(bash "$(dirname "$0")/wire-agent.sh" --select-only --backend lemonade)"; then
    :
  else
    AGENT=""
  fi
  case "$AGENT" in
    pi|hermes|both|skip) ok "selected agent: $AGENT" ;;
    "") info "no agent selected - deploying the default model only (add one later: bash scripts/wire-agent.sh)" ;;
    *) err "invalid agent: '$AGENT' (expected pi|hermes|both|skip)"; exit 2 ;;
  esac
fi

# Step totals differ per backend (the kernel check is now a pre-flight, not a step).
if [ "$BACKEND" = "lemonade" ]; then
  step "1/8" "detect (read-only)"
else
  step "1/5" "detect (read-only)"
fi
proc "reading your hardware..."
"${OMA[@]}" detect | tee /tmp/oma-ai-detect.json || exit 1

if [ "$BACKEND" = "lemonade" ]; then
  step "2/8" "whitelist match"
  python3 - <<'EOF'
import json
d = json.load(open("/tmp/oma-ai-detect.json"))
m = d["whitelist_match"]
print("gpu:", m["gpu_id"], "| model:", m["model_id"])
for r in m["reasons"]:
    print(" -", r)
EOF

  step "3/8" "server plan, dry run (read-only)"
  "${OMA[@]}" install-server --dry-run || exit 1
else
  step "2/5" "omarchy-models plan, dry run (read-only)"
  "${OMA[@]}" omarchy-model --use --dry-run || exit 1
fi

# ---- System-modifying steps start here: offer a snapshot rollback point ----
echo
panel \
  "The remaining steps install software and download a model." \
  "" \
  "Two safety nets, for two different things:" \
  "  - omarchy-snapshot: rolls back the SYSTEM (packages + configs)." \
  "  - oma-ai reset:     undoes the AI setup (model + agent wiring)." \
  "" \
  "Model files live OUTSIDE a snapshot, so 'oma-ai reset' is what fully" \
  "undoes the deploy. A snapshot is still recommended for the OS changes."
if command -v omarchy-snapshot >/dev/null 2>&1; then
  ask_yn "Create an omarchy-snapshot restore point now? [Y/n] "
  case "$reply" in
    [nN]*)
      warn "Skipping snapshot - proceeding WITHOUT a rollback point."
      proc "(You can create one later with: omarchy-snapshot create)"
      ;;
    *)
      proc "Creating snapshot (enter your password if asked)..."
      if omarchy-snapshot create; then
        ok "Snapshot created."
        info "If anything goes wrong, roll back via the Omarchy menu (easiest):"
        info "press Super+Space, type \"snapshot\", pick this one - it reboots"
        info "into it and lets you keep the changes or revert them."
        proc "(CLI alternatives: omarchy-snapshot restore / omarchy-snapshot list)"
      else
        err "omarchy-snapshot exited with an error - no rollback point confirmed."
        warn "Continuing; check 'omarchy-snapshot list', or re-run if you need one."
      fi
      ;;
  esac
else
  warn "omarchy-snapshot not found - skipping rollback point."
fi

if [ "$BACKEND" = "lemonade" ]; then
  # Hermes model pairing — mirrors scripts/wire-agent.sh (whitelist.json is the
  # source of truth for the id / registered name). Hermes requires >=64K ctx.
  MODEL_HERMES_ID="qwen3-30b-a3b-q4-km"
  MODEL_HERMES="Qwen3-30B-A3B-Instruct-2507-GGUF-Q4_K_M"
  HERMES_CTX=65536

  step "4/8" "install Lemonade Server"
  "${OMA[@]}" install-server --yes || exit 1

  step "5/8" "model plan, dry run"
  if [ "$AGENT" = "hermes" ]; then
    "${OMA[@]}" install --model "$MODEL_HERMES_ID" --dry-run || exit 1
  else
    "${OMA[@]}" install --dry-run || exit 1
  fi

  step "6/8" "deploy the model for the chosen agent"
  proc "this downloads the model - it may take a few minutes..."
  if [ "$AGENT" = "hermes" ]; then
    # Hermes-only: pull the 30B (NOT the 8B default) and load it at Hermes's
    # minimum context, so this verify gate - and Hermes itself - use the right
    # window. wire-agent.sh reuses the model already loaded here.
    "${OMA[@]}" ensure-model --model "$MODEL_HERMES_ID" || fail_reset "The Hermes model download failed."
    lemonade load "$MODEL_HERMES" --ctx-size "$HERMES_CTX" --save-options || fail_reset "The Hermes model failed to load at ${HERMES_CTX} context."
  else
    # Pi / skip / both (and no agent): the whitelist default 8B. For 'both',
    # wire-agent.sh pulls + loads Hermes's 30B at its 64K ctx during its smoke.
    "${OMA[@]}" install --yes || fail_reset "The model deploy (download/load) failed."
  fi

  step "7/8" "verify + quick inference"
  "${OMA[@]}" verify || fail_reset "The Lemonade server did not pass its health check."
  # lemonade status --json lists LOADED models; /api/v1/models also lists
  # downloaded ones, so it picks the wrong model when several are registered.
  MODEL=$(lemonade status --json | python3 -c 'import json,sys
d = json.load(sys.stdin)
loaded = [m.get("model_name", "") for m in d.get("models", []) if m.get("status") == "ready"]
print(loaded[0] if loaded else "")')
  if [ -z "$MODEL" ]; then
    fail_reset "No model is loaded - the inference test cannot run."
  fi
  info "inference test against: $MODEL"
  proc "sending a test prompt..."
  # enable_thinking=false: Qwen3 thinking mode otherwise eats the token budget.
  # This is a real gate, not just a display: the agent is wired only if the
  # model actually returns a completion. This is what catches an OOM'd or
  # otherwise unreachable model BEFORE it becomes a broken agent config.
  RESP=$(curl -s http://127.0.0.1:13305/api/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: OK\"}],\"max_tokens\":512,\"chat_template_kwargs\":{\"enable_thinking\":false}}")
  echo "$RESP"
  if ! printf '%s' "$RESP" | python3 -c 'import json,sys
try:
    d = json.load(sys.stdin)
    text = (d["choices"][0]["message"].get("content") or "").strip()
    sys.exit(0 if text else 1)
except Exception:
    sys.exit(1)'; then
    fail_reset "The model did not return a valid inference response (it may have run out of memory)."
  fi
  ok "Inference test passed - the model is reachable and responding."

  step "8/8" "agent wiring (interactive; re-runnable standalone)"
  if [ -n "$AGENT" ] && [ "$AGENT" != "skip" ]; then
    bash "$(dirname "$0")/wire-agent.sh" --backend lemonade --agent "$AGENT" || warn "(agent wiring skipped or failed - the deploy above is already verified)"
  else
    info "no agent to wire - this deploy is model-only. Add one later: bash scripts/wire-agent.sh"
  fi
else
  step "3/5" "deploy omarchy-models recipe model"
  # Capture the output so the failure can be explained: `omarchy-models use best
  # text` relies on Omarchy's measured-recipe database, which does not cover
  # every GPU family (amd-gfx1201 / RX 9070 XT has none yet), so there may be
  # nothing for Omarchy to "recommend".
  "${OMA[@]}" omarchy-model --use --yes 2>&1 | tee /tmp/oma-ai-omarchy-deploy.log
  OMARCHY_DEPLOY_RC=${PIPESTATUS[0]}
  if [ "$OMARCHY_DEPLOY_RC" -ne 0 ]; then
    echo
    if grep -qiE "No recommendation|measured on this GPU|not.*measured" /tmp/oma-ai-omarchy-deploy.log; then
      err "Omarchy could not auto-pick a model for this machine."
      echo
      panel \
        "'omarchy-models use best text' ranks models Omarchy has benchmarked on your" \
        "GPU family. Your GPU (amd-gfx1201 / RX 9070 XT) has no measured recipes" \
        "yet, so there is nothing to recommend - a gap in Omarchy's catalog" \
        "coverage, not a problem with your machine."
    else
      err "The omarchy-models deploy failed (exit $OMARCHY_DEPLOY_RC)."
      echo
      panel \
        "If it was a memory error, the desktop may be using GPU memory the model" \
        "needs - closing GPU-heavy apps (or running from a TTY) can help."
    fi
    echo
    panel \
      "The reliable path on this GPU is the oma-ai default backend: Lemonade" \
      "Server + curated Qwen3 models with an explicit VRAM fit (backend 1)." \
      "Re-run this script and choose backend 1." \
      "" \
      "If a partial model was left behind, 'oma-ai reset' removes it cleanly."
    pause
    exit "$OMARCHY_DEPLOY_RC"
  fi

  step "4/5" "verify + quick inference (omarchy endpoint)"
  OMARCHY_JSON="$("${OMA[@]}" omarchy-model --json)"
  if [ -z "$OMARCHY_JSON" ] || [ "$OMARCHY_JSON" = "null" ]; then
    err "no omarchy model is set up - cannot run the inference test"
    exit 1
  fi
  {
    read -r OMARCHY_MODEL
    read -r OMARCHY_EP
  } < <(printf '%s' "$OMARCHY_JSON" | python3 -c '
import json, sys
d = json.load(sys.stdin)
print(d["model_id"])
print(d["endpoint"])
')
  info "inference test against: $OMARCHY_MODEL ($OMARCHY_EP)"
  proc "sending a test prompt..."
  # Real gate (see the Lemonade path): wire the agent only if the model
  # actually returns a completion, so an OOM'd model never becomes a
  # broken agent config.
  RESP=$(curl -s "$OMARCHY_EP/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$OMARCHY_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: OK\"}],\"max_tokens\":512}")
  echo "$RESP"
  if ! printf '%s' "$RESP" | python3 -c 'import json,sys
try:
    d = json.load(sys.stdin)
    text = (d["choices"][0]["message"].get("content") or "").strip()
    sys.exit(0 if text else 1)
except Exception:
    sys.exit(1)'; then
    fail_reset "The omarchy model did not return a valid inference response (it may have run out of memory)."
  fi
  ok "Inference test passed - the model is reachable and responding."

  step "5/5" "agent wiring (interactive; re-runnable standalone)"
  bash "$(dirname "$0")/wire-agent.sh" --backend omarchy || warn "(agent wiring skipped or failed - the deploy above is already verified)"
fi

echo
title
panel \
  "Deploy complete - the local model is running and verified." \
  "" \
  "Safety nets if anything looks wrong later:" \
  "  - oma-ai reset            undo the AI setup (model + agent configs)" \
  "  - Super+Space > snapshot  roll back the whole system" \
  "" \
  "Paste the full output back to the orchestrator."
pause