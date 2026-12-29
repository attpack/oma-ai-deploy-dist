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

kernel_gate() {
  local reboot_pending=0 updates pending
  if ! command -v pacman >/dev/null 2>&1; then
    echo "pacman not found - skipping kernel check (non-Omarchy host?)"
    return 0
  fi

  if command -v omarchy >/dev/null 2>&1; then
    # Omarchy: authoritative pending-update check. It refreshes the pacman sync
    # DB, which is stale straight off install media — the fresh-install case
    # where a bare `pacman -Qu` silently misses a pending kernel update.
    # Exit 0 = updates pending, exit 1 = up to date.
    export OMARCHY_PATH="${OMARCHY_PATH:-/usr/share/omarchy}"
    if updates="$(timeout 90 omarchy update available </dev/null 2>/dev/null)"; then
      echo "!! System updates are pending (on Omarchy this usually includes the kernel):"
      printf '%s\n' "$updates" | sed 's/^/   /' | head -25
      reboot_pending=1
    fi
  else
    # Non-Omarchy fallback: pacman -Qu (may be stale on fresh installs).
    pending="$(pacman -Qu 2>/dev/null | grep -E '^(linux|linux-[a-z0-9.-]+|zen-kernel)[[:space:]]' || true)"
    if [ -n "$pending" ]; then
      echo "!! Kernel-related updates are pending (run 'sudo pacman -Sy' first for fresh info):"
      echo "$pending" | sed 's/^/   /'
      reboot_pending=1
    fi
  fi

  # Updated-but-not-rebooted: the running kernel's module dir is gone.
  if [ ! -d "/usr/lib/modules/$(uname -r)" ]; then
    echo "!! Running kernel '$(uname -r)' has no module directory - a kernel update"
    echo "   was installed but the machine has not been rebooted into it."
    reboot_pending=1
  fi

  if [ "$reboot_pending" = "1" ]; then
    echo ">>>"
    echo ">>> Updates are pending. The safe order is:"
    echo ">>>   1) update: Super+Space → Update... → Omarchy (or CLI: omarchy update)"
    echo ">>>   2) omarchy-snapshot create"
    echo ">>>   3) reboot"
    echo ">>>   4) re-run this script"
    read -r -p ">>> Deploy on top of the current kernel anyway? [y/N] " ans
    case "$ans" in
      [yY]*) return 0 ;;
      *) return 1 ;;
    esac
  fi
  echo "Kernel state OK for deploy."
  return 0
}

# ---- Pre-flight: update / kernel check (FIRST, before anything else) ----
echo "== update / kernel pre-flight check (read-only) =="
if ! kernel_gate; then
  echo ""
  echo "Aborting before any work is done. Update the system first, reboot, then re-run."
  exit 1
fi
echo

# ---- Backend choice ----
echo "== choose model backend =="
echo "  1) oma-ai default — Lemonade Server + curated Qwen3 models."
echo "     The tested path: small, fast models with an explicit VRAM fit (whitelist)."
echo "  2) Omarchy recipe — omarchy-models, Omarchy's built-in local-model system."
echo "     It picks the best model for this machine and checks VRAM/RAM fit for you,"
echo "     so you don't need to know anything about AI or memory."
echo
if [ -n "${OMA_AI_BACKEND:-}" ]; then
  BACKEND="$OMA_AI_BACKEND"
  echo "backend (from OMA_AI_BACKEND env): $BACKEND"
else
  read -r -p "backend [1-2, default 1] " backend_choice
  case "$backend_choice" in
    2) BACKEND=omarchy ;;
    *) BACKEND=lemonade ;;
  esac
fi
case "$BACKEND" in
  lemonade|omarchy) echo "using backend: $BACKEND" ;;
  *) echo "invalid OMA_AI_BACKEND: '$BACKEND' (expected lemonade|omarchy)" >&2; exit 2 ;;
esac
echo

# Step totals differ per backend (the kernel check is now a pre-flight, not a step).
if [ "$BACKEND" = "lemonade" ]; then
  echo "== 1/8 detect (read-only) =="
else
  echo "== 1/5 detect (read-only) =="
fi
"${OMA[@]}" detect | tee /tmp/oma-ai-detect.json || exit 1

if [ "$BACKEND" = "lemonade" ]; then
  echo
  echo "== 2/8 whitelist match =="
  python3 - <<'EOF'
import json
d = json.load(open("/tmp/oma-ai-detect.json"))
m = d["whitelist_match"]
print("gpu:", m["gpu_id"], "| model:", m["model_id"])
for r in m["reasons"]:
    print(" -", r)
EOF

  echo
  echo "== 3/8 server plan, dry run (read-only) =="
  "${OMA[@]}" install-server --dry-run || exit 1
else
  echo
  echo "== 2/5 omarchy-models plan, dry run (read-only) =="
  "${OMA[@]}" omarchy-model --use --dry-run || exit 1
fi

# ---- System-modifying steps start here: offer a snapshot rollback point ----
echo
echo ">>> The remaining steps install software and download a model."
echo ">>> A snapshot is a full restore point: if anything goes wrong you can"
echo ">>> roll the whole system back to this moment. Recommended — but up to you."
echo
if command -v omarchy-snapshot >/dev/null 2>&1; then
  read -r -p ">>> Create an omarchy-snapshot restore point now? [Y/n] " ans
  case "$ans" in
    [nN]*)
      echo ">>> Skipping snapshot — proceeding WITHOUT a rollback point."
      echo ">>> (You can create one later with: omarchy-snapshot create)"
      ;;
    *)
      echo ">>> Creating snapshot (enter your password if asked)..."
      if omarchy-snapshot create; then
        echo ">>> Snapshot created. If anything goes wrong, roll back via the Omarchy"
        echo ">>> menu (easiest): press Super+Space, type \"snapshot\", pick this one"
        echo ">>    — it reboots into it and lets you keep the changes or revert them."
        echo ">>> (CLI alternatives: omarchy-snapshot restore / omarchy-snapshot list)"
      else
        echo "!! omarchy-snapshot exited with an error — no rollback point confirmed." >&2
        echo ">> Continuing; check 'omarchy-snapshot list', or re-run if you need one." >&2
      fi
      ;;
  esac
else
  echo ">>> omarchy-snapshot not found — skipping rollback point."
fi

if [ "$BACKEND" = "lemonade" ]; then
  echo
  echo "== 4/8 install Lemonade Server =="
  "${OMA[@]}" install-server --yes || exit 1

  echo
  echo "== 5/8 model plan, dry run =="
  "${OMA[@]}" install --dry-run || exit 1

  echo
  echo "== 6/8 deploy whitelisted model =="
  "${OMA[@]}" install --yes || exit 1

  echo
  echo "== 7/8 verify + quick inference =="
  "${OMA[@]}" verify || exit 1
  # lemonade status --json lists LOADED models; /api/v1/models also lists
  # downloaded ones, so it picks the wrong model when several are registered.
  MODEL=$(lemonade status --json | python3 -c 'import json,sys
d = json.load(sys.stdin)
loaded = [m.get("model_name", "") for m in d.get("models", []) if m.get("status") == "ready"]
print(loaded[0] if loaded else "")')
  if [ -z "$MODEL" ]; then
    echo "!! no model loaded — cannot run the inference test" >&2
    exit 1
  fi
  echo "inference test against: $MODEL"
  # enable_thinking=false: Qwen3 thinking mode otherwise eats the token budget.
  curl -s http://127.0.0.1:13305/api/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: OK\"}],\"max_tokens\":512,\"chat_template_kwargs\":{\"enable_thinking\":false}}"
  echo
  echo
  echo "== 8/8 agent wiring (interactive; re-runnable standalone) =="
  bash "$(dirname "$0")/wire-agent.sh" --backend lemonade || echo "(agent wiring skipped or failed — the deploy above is already verified)"
else
  echo
  echo "== 3/5 deploy omarchy-models recipe model =="
  # Capture the output so the failure can be explained: `omarchy-models use best
  # text` relies on Omarchy's measured-recipe database, which does not cover
  # every GPU family (amd-gfx1201 / RX 9070 XT has none yet), so there may be
  # nothing for Omarchy to "recommend".
  "${OMA[@]}" omarchy-model --use --yes 2>&1 | tee /tmp/oma-ai-omarchy-deploy.log
  OMARCHY_DEPLOY_RC=${PIPESTATUS[0]}
  if [ "$OMARCHY_DEPLOY_RC" -ne 0 ]; then
    echo ""
    if grep -qiE "No recommendation|measured on this GPU|not.*measured" /tmp/oma-ai-omarchy-deploy.log; then
      echo ">> Omarchy could not auto-pick a model for this machine."
      echo ">>"
      echo ">> 'omarchy-models use best text' ranks models Omarchy has benchmarked on"
      echo ">> your GPU family. Your GPU (amd-gfx1201 / RX 9070 XT) has no measured"
      echo ">> recipes yet, so there is nothing to recommend — a gap in Omarchy's"
      echo ">> catalog coverage, not a problem with your machine."
    else
      echo ">> The omarchy-models deploy failed (exit $OMARCHY_DEPLOY_RC)."
      echo ">> If it was a memory error, the desktop may be using GPU memory the model"
      echo ">> needs — closing GPU-heavy apps (or running from a TTY) can help."
    fi
    echo ">>"
    echo ">> The reliable path on this GPU is the oma-ai default backend: Lemonade"
    echo ">> Server + curated Qwen3 models with an explicit VRAM fit (backend 1)."
    echo ">> Re-run this script and choose backend 1."
    exit "$OMARCHY_DEPLOY_RC"
  fi

  echo
  echo "== 4/5 verify + quick inference (omarchy endpoint) =="
  OMARCHY_JSON="$("${OMA[@]}" omarchy-model --json)"
  if [ -z "$OMARCHY_JSON" ] || [ "$OMARCHY_JSON" = "null" ]; then
    echo "!! no omarchy model is set up — cannot run the inference test" >&2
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
  echo "inference test against: $OMARCHY_MODEL ($OMARCHY_EP)"
  curl -s "$OMARCHY_EP/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$OMARCHY_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: OK\"}],\"max_tokens\":512}"
  echo
  echo
  echo "== 5/5 agent wiring (interactive; re-runnable standalone) =="
  bash "$(dirname "$0")/wire-agent.sh" --backend omarchy || echo "(agent wiring skipped or failed — the deploy above is already verified)"
fi

echo
echo
echo "SMOKE COMPLETE — paste the full output back to the orchestrator."