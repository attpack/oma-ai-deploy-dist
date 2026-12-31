# Deploy notes — Lemonade on Omarchy

Field notes from real-hardware deploys (RX 9070 XT / gfx1201, Vulkan,
2026-12-30). Read this before adding GPUs or models to the whitelist or
changing `scripts/`. The operational version of this document lives as the
`omarchy-local-ai-deploy` skill in the maintainer's Hermes profile.

## Preflight (before any system change)

1. `omarchy-snapshot create` — rollback point; confirm with `omarchy-snapshot list`.
   **Rollback is best from the Omarchy menu** (Super+Space → type "snapshot"): pick a
   snapshot to reboot into it, with a keep-changes-or-revert choice — more
   discoverable for beginners than `omarchy-snapshot restore` (verified 2026-12-30).
   Over ssh/non-login shells `OMARCHY_PATH` is unset and `omarchy-i18n:47`
   (`set -u`) ABORTS any omarchy-* script (exit 1) — not just cosmetic. Fix:
   `export OMARCHY_PATH=/usr/share/omarchy` (the omarchy-models code path does
   this via `setdefault` in `omarchy_models._env()`).
2. Kernel/update gate — now the FIRST thing `scripts/smoke.sh` does (pre-flight,
   before the backend menu): `omarchy update available` (exit 0 = updates pending;
   refreshes the stale sync DB a fresh install carries, which `pacman -Qu` misses);
   `[ -d /usr/lib/modules/$(uname -r) ]` for updated-but-not-rebooted. Pending
   updates abort the script: update → snapshot → reboot → deploy. To update:
   Super+Space → "Update..." → Omarchy (menu-first), or `omarchy update`.
3. Omarchy blocks raw `sudo pacman -Syu` (pre-transaction hook aborts) — use
   `omarchy update`, `omarchy pkg add`, `omarchy pkg aur add`.

## Safety net — undoing a broken AI install

A beginner's worst outcome is a half-built AI they can't reach and can't remove.
An `omarchy-snapshot` rollback does NOT fix this: snapshots cover the root btrfs
subvolume (OS / packages / configs), but downloaded model files live outside it
and the agent wiring survives — so the OS rolls back while the mess stays (an
"AI setup the agent can never reach", e.g. a model that OOMs on a 16 GB card).

**`oma-ai reset` is the full-undo for the AI layer.** It removes the models
(`omarchy-models remove` / `lemonade delete` + `unload`), restores the agent
configs from pre-wiring backups (Pi models/settings, Hermes config, Omarchy
default-agent), stops `lemond.service`, and with `--purge` also removes packages
(`omarchy pkg drop`). `oma-ai reset --dry-run` previews it; `--yes` skips the
confirmation.

- `wire-agent.sh` runs `oma-ai deploy-record` BEFORE touching any config: it
  backs those configs up and records what was deployed into
  `$XDG_STATE_HOME/oma-ai-deploy/state.json`. Reset prefers that state and falls
  back to live detection (`lemonade list --downloaded` / `omarchy-models status`),
  so it still works after a lost state file or a manual install.
- The deploy is fail-safe: the agent is wired only after the model passes a real
  inference gate (a valid completion, not just a reachable server), so an OOM'd
  or unreachable model never becomes a broken agent config. Every failure path
  points at `oma-ai reset`.
- Snapshots remain the backstop for OS-level changes (Super+Space → "snapshot").
  The two tools cover different layers — use both.

## Agent launch mode — Omarchy auto-approves (`--yolo`)

Omarchy's agent launcher (`/usr/bin/omarchy-agent`, opened via Super+Space or the
`omarchy-agent` menu entry) starts **every** coding agent with its auto-approve
flag: `hermes --yolo`, `crush --yolo`, `cursor-agent --yolo --trust`, `kimi --yolo`,
`qwen --yolo` (verified 2026-12-31 on omarchy 4.6.x). For Hermes that is the red
`⚠ YOLO mode — all approval prompts bypassed` banner: the agent runs shell and file
commands with **no confirmation**.

- This is Omarchy's deliberate "auto-approving modes" design for a local,
  single-user box. `oma-ai-deploy` does not set it, and it is not in Hermes's saved
  config — `hermes config`'s `approvals.mode` stays `smart`; `--yolo` is a per-launch
  override that `omarchy-agent` passes on the command line.
- To run an agent WITH approval prompts, launch it plainly in a terminal (`hermes`,
  `pi`, ...) instead of through the Omarchy agent menu.
- `oma-ai reset` does not change this: it is a property of how Omarchy starts the
  agent, not of the model wiring.

## Server deploy

- Install: `omarchy pkg aur add lemonade-server` (may resolve from the extra
  repo; ships CLI + server in one package).
- **The unit is `lemond.service`** (system service, dedicated `lemonade` user).
  The `lemonade` CLI is an HTTP client: every config/pull/load fails with
  "Could not connect" until the server runs —
  `sudo systemctl enable --now lemond.service` first.
- Backend: `lemonade config set llamacpp.backend=vulkan` (RX 9070 XT / gfx1201
  default; ROCm works but is version-pinned). No Flash Attention on
  gfx1151/gfx1201 in any build — don't chase it.
- lemond's config dir and model cache are lemonade/root-owned and unreadable by
  your user — never hand-edit; CLI/API only.

## Model deploy

- Non-interactive pull REQUIRES checkpoint syntax:
  `lemonade pull <owner/repo>:<QUANT> --source huggingface --alias <id>`.
  A bare-repo pull prompts for a quant selection and fails under scripts.
- **`lemonade load` and the OpenAI API resolve the registered name, not the
  alias**: registered name = `{repo-basename}-{variant}` (e.g.
  `Qwen3-8B-GGUF-Q4_K_M`). Loading the alias fails with "Failed to fetch model
  info". This is why `whitelist.json` carries an explicit `name` field.
- **Slot semantics**: llamacpp "Max Models/Type 1" — `lemonade load`
  auto-evicts the occupant; no manual unload needed. `lemonade status --json`
  lists LOADED models only; `/api/v1/models` lists DOWNLOADED ones — never use
  the API for "what's in the slot".
- Context: Lemonade's default ctx can be tiny (observed 4096) — load with
  `--ctx-size N --save-options` to persist. KV ≈ 98 KB/token on 30B-A3B →
  64K ≈ 6.3 GB (fine on 16 GB VRAM), 256K ≈ 25 GB (needs large-RAM offload).
- Qwen3 true windows: 8B = 40,960; 30B-A3B-Instruct-2507 = 256K native.
  **Hermes requires ≥64K context** → only 2507-series-class models qualify.
- Qwen3 thinking mode eats short responses (empty `content`, full
  `reasoning_content`): send `chat_template_kwargs: {"enable_thinking": false}`
  for one-shot checks, or budget ≥1–2k tokens.

## Agent wiring (encoded in `scripts/wire-agent.sh`)

- **Pi** (ships with Omarchy as `pi-coding-agent`): `~/.pi/agent/models.json` →
  provider `lemonade` with {baseUrl `http://127.0.0.1:13305/api/v1`, api
  `openai-completions`, apiKey dummy, models [{id: <registered name>}]}. Merge
  `defaultProvider`/`defaultModel`/`defaultThinkingLevel: "off"` +
  `modelThinkingLevels` into `~/.pi/agent/settings.json` (preserve existing
  keys — Omarchy themes live there). One-shot test:
  `pi -p "Reply with exactly: OK" --no-session`.
- **Hermes**: `omarchy-install-hermes-cli --now` (the `hermes-desktop` pacman
  package is an Electron shell WITHOUT the CLI). Configure with
  `hermes config set` ONLY — never hand-edit config.yaml:
  `providers.<name>.{name, base_url .../v1, api_mode openai, api_key <dummy>,
  context_length, models}` and `model.{provider, default}`. Test:
  `hermes chat -q "Reply with exactly: OK"` (first run prefills a large system
  prompt — minutes on small GPUs). Always follow the install with
  `hermes update --yes`: the package seeds a pinned, possibly months-old
  commit (observed: a September package seeding v0.21.1 while 1.1.x was
  current). The 0.x→1.x jump verified clean 2026-12-30 (config survived;
  v1.1.2+3057 answered via Lemonade).
- **Version layers (update path)**: the `hermes-desktop` pacman package
  (`omarchy update`) and the git-checkout runtime at `~/.hermes/hermes-agent`
  (`hermes update`) move independently — `omarchy update` never moves the
  runtime, so an install seeded at an old release stays old until
  `hermes update` runs (`--check` reports the gap). `wire-agent.sh` runs
  `hermes update --yes` after install so every deploy finishes on the current
  release; ongoing updates are just `hermes update` (the install's declared
  update mechanism). Never equate package version with runtime
  version; upstream version strings drift between
  release tags, `pyproject.toml`, and machines — diagnose by fetching
  origin, recounting from HEAD, and comparing release tags, never from a
  single cached `hermes --version` line.
- **Default agent**: `omarchy default agent --select <pi|hermes>` writes
  `~/.config/omarchy/defaults/agent` WITHOUT launching (the bare form also opens
  a terminal — fails over ssh).
- Single model slot → pair agents with models and swap on demand
  (pi↔small all-GPU model, hermes↔≥64K model).

## Whitelist model selection (before adding an entry)

- Verify ungated + file exists: HF API `https://huggingface.co/api/models/<repo>`
  (gated flag) and the file listing for the exact `.gguf`. Repos that 401
  (observed: bartowski Qwen3-8B-GGUF) — exclude, don't guess.
- Prefer `unsloth/*-GGUF` repos (reliable, one file per variant). Record the
  registered `name`, quant, and true context window per model.
- Agent compatibility is a whitelist constraint: any model an agent must run
  needs ≥ that agent's minimum ctx (Hermes: 64K as of v0.21).

## Omarchy-models backend (parallel option, 2026-12-30)

- `omarchy-models` (Omarchy ≥4.6) is Omarchy's built-in local-model system:
  `omarchy models use best text` picks a recipe for the machine and checks
  RAM/VRAM fit itself — zero AI knowledge needed. Served OpenAI-compatible at
  `http://127.0.0.1:11435/v1`; `omarchy-models status` gives id/runtime/state/
  endpoint/context (parsed by `src/oma_ai/omarchy_models.py`).
- Subcommands: `use list status start stop hold update remove share network
  pair forget logs link`. `use` has NO dry-run and takes `best` or a recipe id.
- **Catalog reality on amd-gfx1201/16 GB (2026-12-30):** 23 recipes, only 4
  available; only text LLM = Inkling 2 Mini (11.5 GiB pull, 65536 ctx, needs
  4 GiB RAM + 15 GiB GPU-addressable). No Qwen3-8B/30B at all. The catalog is
  young — re-check before trusting "limited" as permanent.
- **GPU contention is a hard limit:** a 15 GiB recipe and Lemonade's ~15 GiB
  resident model cannot coexist on 16 GB. The omarchy backend therefore skips
  the Lemonade install entirely; switching backends means one stack's model is
  simply not loaded while the other runs.
- Skills: `omarchy-agent-skills-link` links Omarchy's agent skills into every
  harness (`~/.hermes/skills/`, `~/.pi/agent/skills/` — the Pi side only from
  4.6.3 on). Skills attach to the harness, not the model.
- Hermes accepts the hyphenated provider key `omarchy-models` (verified via
  `hermes config set/unset`).
- This backend is deliberately PARALLEL to the whitelist path: an Omarchy
  update can rewrite or break their side, so the Lemonade/whitelist deploy
  stays the default and the fallback.

### Serving-engine decision (why Lemonade stays the default)

- Lemonade is not a llama.cpp replacement — it wraps `llama-server` and adds the
  management layer this tool sells: model registry (`pull`/`load`), `lemond.service`,
  auto vulkan/rocm backend, single-slot auto-eviction, and OpenAI/Ollama/Anthropic APIs.
  At the same model/quant its llama.cpp backend performs on par with raw llama.cpp, so
  "straight llama.cpp" buys no speed and means rebuilding all of that by hand.
- Lemonade also accepts a custom `llama-server`/`whisper-server` binary via env var, so a
  raw-binary migration stays a soft option if ever needed.
- It matches the maintainer's own stack (workstation runs Lemonade + gufo). Revisit only
  if Lemonade goes unmaintained, an update breaks the package/service, a needed llama.cpp
  capability is missing, or `omarchy-models` matures enough to become primary.

## Measured baselines (RX 9070 XT 16 GB, Vulkan, 2026-12-30)

| Model | ctx | tok/s gen | tok/s prompt | Notes |
|---|---|---|---|---|
| Qwen3-8B-GGUF-Q4_K_M (4.7 GB) | 40960 | 104.5 | 228 | fully GPU-resident |
| Qwen3-30B-A3B-Instruct-2507-Q4_K_M (17.3 GB) | 65536 | 36.6 | 87.3 | experts partially CPU-offloaded |

## Verification checklist

1. `systemctl is-active lemond.service` → active.
2. `lemonade status` → target model `ready`, Device gpu, expected ctx.
3. curl chat-completions with `enable_thinking:false` → non-empty `content`
   (text landing in `reasoning_content` means thinking leaked).
4. Agent one-shot (`pi -p` / `hermes chat -q`) → expected token.
5. `cat ~/.config/omarchy/defaults/agent` → the wired agent.