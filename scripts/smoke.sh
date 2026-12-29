#!/usr/bin/env bash
# oma-ai-deploy smoke test — run on the test machine.
#
# Usage: git clone <repo> && cd oma-ai-deploy && uv sync && bash scripts/smoke.sh
#
# Offers two model backends:
#   lemonade (default) — Lemonade Server + curated Qwen3 models (whitelist).
#   omarchy            — omarchy-models recipe: Omarchy's built-in local-model
#                        system picks the best model for this machine and checks
#                        VRAM/RAM fit for you (no AI knowledge needed).
#
# Early steps are read-only. Later steps modify the system: the script pauses to
# offer an omarchy-snapshot checkpoint. The final step wires a coding agent
# (Pi/Hermes) to the local model; it is re-runnable via scripts/wire-agent.sh.
#
# Set OMA_AI_BACKEND=lemonade|omarchy to skip the backend prompt (automation).
set -uo pipefail

if command -v oma-ai >/dev/null 2>&1; then
  OMA=(oma-ai)
else
  OMA=(uv run oma-ai)
fi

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

# Step totals differ per backend (lemonade has extra server / model-plan steps).
if [ "$BACKEND" = "lemonade" ]; then
  echo "== 1/9 detect (read-only) =="
else
  echo "== 1/6 detect (read-only) =="
fi
"${OMA[@]}" detect | tee /tmp/oma-ai-detect.json || exit 1

if [ "$BACKEND" = "lemonade" ]; then
  echo
  echo "== 2/9 whitelist match =="
  python3 - <<'EOF'
import json
d = json.load(open("/tmp/oma-ai-detect.json"))
m = d["whitelist_match"]
print("gpu:", m["gpu_id"], "| model:", m["model_id"])
for r in m["reasons"]:
    print(" -", r)
EOF

  echo
  echo "== 3/9 server plan, dry run (read-only) =="
  "${OMA[@]}" install-server --dry-run || exit 1
else
  echo
  echo "== 2/6 omarchy-models plan, dry run (read-only) =="
  "${OMA[@]}" omarchy-model --use --dry-run || exit 1
fi

echo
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
    echo ">>> Recommended: run 'omarchy update', take an omarchy-snapshot, reboot, then re-run this deploy."
    read -r -p ">>> Deploy on top of the current kernel anyway? [y/N] " ans
    case "$ans" in
      [yY]*) return 0 ;;
      *) return 1 ;;
    esac
  fi
  echo "Kernel state OK for deploy."
  return 0
}
if [ "$BACKEND" = "lemonade" ]; then
  echo "== 4/9 kernel update check (read-only) =="
else
  echo "== 3/6 kernel update check (read-only) =="
fi
if ! kernel_gate; then
  echo "Aborting before any system changes (kernel gate declined)."
  exit 1
fi

echo
echo ">>> The remaining steps will modify your system."
if command -v omarchy-snapshot >/dev/null 2>&1; then
  read -r -p ">>> Create an omarchy-snapshot rollback point first? [Y/n] " ans
  case "$ans" in
    [nN]*)
      echo ">>> Skipping snapshot — proceeding without a rollback point."
      ;;
    *)
      echo ">>> Creating omarchy-snapshot rollback point (enter your password if asked)..."
      if omarchy-snapshot create; then
        echo ">>> Snapshot created — roll back anytime with: omarchy-snapshot restore"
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
  echo "== 5/9 install Lemonade Server =="
  "${OMA[@]}" install-server --yes || exit 1

  echo
  echo "== 6/9 model plan, dry run =="
  "${OMA[@]}" install --dry-run || exit 1

  echo
  echo "== 7/9 deploy whitelisted model =="
  "${OMA[@]}" install --yes || exit 1

  echo
  echo "== 8/9 verify + quick inference =="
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
  echo "== 9/9 agent wiring (interactive; re-runnable standalone) =="
  bash "$(dirname "$0")/wire-agent.sh" --backend lemonade || echo "(agent wiring skipped or failed — the deploy above is already verified)"
else
  echo
  echo "== 4/6 deploy omarchy-models recipe model =="
  "${OMA[@]}" omarchy-model --use --yes || exit 1

  echo
  echo "== 5/6 verify + quick inference (omarchy endpoint) =="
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
  echo "== 6/6 agent wiring (interactive; re-runnable standalone) =="
  bash "$(dirname "$0")/wire-agent.sh" --backend omarchy || echo "(agent wiring skipped or failed — the deploy above is already verified)"
fi

echo
echo
echo "SMOKE COMPLETE — paste the full output back to the orchestrator."