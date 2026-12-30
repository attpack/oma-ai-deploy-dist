---
name: oma-ai-share
description: >-
  Benchmark the local AI model on this machine with a standardised, comparable
  test, and/or package a working model + config to share back to the
  oma-ai-deploy project as a community-confirmed whitelist candidate. Use when
  the user asks to "benchmark my model/AI", "test how fast my AI is", "see what
  my model can do", "compare my setup", "share my model", "send my results
  back", "promote my model to the whitelist", or "contribute my setup". Bench
  results must accompany any shared model/config — that is the point of this
  skill.
version: 1
---

# oma-ai-share — benchmark & share your local model

Two jobs, one skill:

1. **`bench`** — run the standardised benchmark so the user can see what their
   model actually does, in numbers that mean the same thing on every machine.
2. **`share`** — package a working model + config **plus its bench results** and
   hand it back to the project, so it can become a community-confirmed entry on
   the GPU whitelist.

Follow the steps exactly. Do not improvise model choices or benchmarks — the
whole value is that everyone runs the *same* test.

## Where the script lives

The benchmark script is bundled with this skill at `scripts/bench.py` (relative
to the folder this file is in). On the user's machine that is one of:

- `~/.pi/agent/skills/oma-ai-share/scripts/bench.py`
- `~/.hermes/skills/oma-ai-share/scripts/bench.py`

Run it with a plain `python3` — it has no dependencies beyond the standard
library.

## Before you bench (both commands)

- **The model must be loaded and the machine idle.** Ask the user to close other
  AI chats/windows first. Your own turn is fine — you pause while the script
  runs.
- **Find the model name.** You are usually configured to use one specific model
  — that is what the user means by "my model". If unsure, run
  `lemonade status --json` and look for the entry with `"status": "ready"`.
  The expected names are `Qwen3-8B-GGUF-Q4_K_M` (Pi) or
  `Qwen3-30B-A3B-Instruct-2507-GGUF-Q4_K_M` (Hermes).
- **Endpoint:** Lemonade (the default) is `http://127.0.0.1:13305`. For the
  omarchy-models backend it is `http://127.0.0.1:11435/v1` and the model name is
  the recipe id.

## Command 1 — `bench`

1. Run (substitute the model name you found):

   ```bash
   python3 <skill-dir>/scripts/bench.py --model "<MODEL NAME>" --json
   ```

   This prints a human summary and a JSON block, and writes `bench.json` to the
   current directory. It takes a minute or two (two tests, each run twice, plus
   warmup).

2. **Present the results plainly.** The two numbers that matter:
   - `gen_speed` → **generation tok/s**: how fast words stream out. ~100 tok/s
     is excellent (fully GPU-resident); ~35–50 tok/s is normal for a large model
     that is part CPU-offloaded; under ~15 tok/s feels slow.
   - `prompt_proc` → **prompt tok/s**: how fast it reads a long prompt.
   - `TTFT` → seconds before the first word appears.

   Translate the numbers for the user in plain language — do not just dump the
   JSON. Compare against the figures above so they know if their result is good.

3. If a test reports `ERROR`, the model is not loaded or the endpoint is down.
   Tell the user to load the model (e.g. via the Omarchy AI menu) and try again.

## Command 2 — `share` (promote a working setup back)

Sharing is only allowed **with** a fresh benchmark — the results are the proof
the setup works. Never skip the bench.

1. **Ask the user for one short note** (a sentence or two): why this model +
   config is worth keeping, e.g. "fastest all-rounder on my 9070 XT" or "the
   best quality I can live with the speed of". Keep it to their words.

2. **Run the benchmark and build the package** in one step:

   ```bash
   python3 <skill-dir>/scripts/bench.py --model "<MODEL NAME>" \
       --package --note "<their note>"
   ```

   This writes `bench.json` **and** `submission.json` (the current directory).
   `submission.json` contains the model, backend, hardware (RAM/GPU), the bench
   results, and the note. It contains **no secrets** — safe to share.

3. **Show the user the package** (`submission.json`) and confirm they want to
   submit it.

4. **Submit it.** Point them at the project's issue tracker and offer to do it
   for them:
   - URL: `https://github.com/attpack/oma-ai-deploy-dist/issues`
   - Title: `[model submission] <MODEL NAME>`
   - Body: paste the contents of `submission.json` in a code block, plus one
     line about their hardware and the note.
   - If the `gh` CLI is installed and authenticated on this machine, you may
     offer to create the issue for them (`gh issue create ...`) — but only with
     their explicit yes, and never paste anything they have not seen.

5. **Set expectations:** the project reviews submissions and promotes
   confirmed-working setups onto the GPU whitelist, so other users get them as a
   tested option. It is not instant, and a submission may be declined if it
   cannot be reproduced.

## Guardrails

- **Bench first, always.** A shared model/config without bench results is not
  accepted — ask for the bench, do not submit without it.
- **Stay directive.** Run the bundled script; do not invent prompts, metrics, or
  model choices. Consistency is the feature.
- **No secrets.** `submission.json` carries model/hardware/bench data only. If
  the user offers to include tokens or keys, decline — they are never needed.
- **User decides.** You prepare and explain the submission; the user gives the
  final go-ahead before anything is posted.