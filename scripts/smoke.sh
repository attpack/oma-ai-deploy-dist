#!/usr/bin/env bash
# oma-ai-deploy smoke test — run on the RX 9070 XT test machine.
#
# Usage: git clone <repo> && cd oma-ai-deploy && uv sync && bash scripts/smoke.sh
#
# Steps 1-4 are read-only (step 4 is the kernel-update gate). Steps 5+
# modify the system: take an omarchy-snapshot checkpoint before continuing
# (the script pauses to ask). Step 9 wires a coding agent (Pi/Hermes) to the
# local model; it is re-runnable standalone via scripts/wire-agent.sh.
set -uo pipefail

if command -v oma-ai >/dev/null 2>&1; then
  OMA=(oma-ai)
else
  OMA=(uv run oma-ai)
fi

echo "== 1/9 detect (read-only) =="
"${OMA[@]}" detect | tee /tmp/oma-ai-detect.json || exit 1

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

echo
echo "== 4/9 kernel update check (read-only) =="
kernel_gate() {
  local pending="" reboot_pending=0
  if ! command -v pacman >/dev/null 2>&1; then
    echo "pacman not found - skipping kernel check (non-Omarchy host?)"
    return 0
  fi
  # Pending kernel-related upgrades (uses the current sync DB; may be stale).
  pending="$(pacman -Qu 2>/dev/null | grep -E '^(linux|linux-[a-z0-9.-]+|zen-kernel)[[:space:]]' || true)"
  if [ -n "$pending" ]; then
    echo "!! Kernel-related updates are pending (run 'sudo pacman -Sy' first for fresh info):"
    echo "$pending" | sed 's/^/   /'
    reboot_pending=1
  fi
  # Updated-but-not-rebooted: the running kernel's module dir is gone.
  if [ ! -d "/usr/lib/modules/$(uname -r)" ]; then
    echo "!! Running kernel '$(uname -r)' has no module directory - a kernel update"
    echo "   was installed but the machine has not been rebooted into it."
    reboot_pending=1
  fi
  if [ "$reboot_pending" = "1" ]; then
    echo ">>> Recommended: apply updates, take an omarchy-snapshot, reboot, then deploy."
    read -r -p ">>> Deploy on top of the current kernel anyway? [y/N] " ans
    case "$ans" in
      [yY]*) return 0 ;;
      *) return 1 ;;
    esac
  fi
  echo "Kernel state OK for deploy."
  return 0
}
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
bash "$(dirname "$0")/wire-agent.sh" || echo "(agent wiring skipped or failed — the deploy above is already verified)"
echo
echo
echo "SMOKE COMPLETE — paste the full output back to the orchestrator."