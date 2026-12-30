#!/usr/bin/env python3
"""Standardised local-LLM benchmark for oma-ai-deploy.

Runs a fixed, reproducible workload against an OpenAI-compatible endpoint and
reports metrics that are comparable across machines: generation tok/s, prompt
tok/s and time-to-first-token (TTFT), plus the machine context (model, RAM,
GPU, backend). Use ``--package`` to also write ``submission.json`` — the
artefact a user shares back to the project when promoting a working setup.

Design rules (why it looks like this):

* **Stdlib only.** The user's agent runs this with a bare ``python3``; there is
  no guarantee the project venv is on PATH, so nothing here imports oma_ai or
  any third-party package.
* **Fixed workload.** Every user runs the same prompts, so the numbers mean the
  same thing everywhere. That is what makes results comparable when they are
  sent back to the project.
* **Nonce per request.** A random nonce is threaded through every prompt so
  llama.cpp prefix caching cannot make a repeat run look artificially fast.
* **Token counts come from the server** (``stream_options.include_usage``),
  never by counting SSE chunks — chunk boundaries do not map to tokens.
* **Warmup pass.** The first request pays shader/graph compilation; we discard
  it so the measured numbers reflect steady state.

Usage::

    python3 bench.py --model Qwen3-8B-GGUF-Q4_K_M
    python3 bench.py --url http://127.0.0.1:13305 --model <name> --json
    python3 bench.py --model <name> --package --note "Great all-rounder"

Exit codes: 0 success, 1 the endpoint could not be reached / no usable result.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone

SCHEMA_VERSION = 1
DEFAULT_URL = "http://127.0.0.1:13305"


def nonce() -> str:
    """A short unique token so no two prompts are byte-identical."""
    return format(random.getrandbits(48), "012x")


def normalise_base(url: str) -> str:
    """Accept either 'http://host:port' or '.../v1' and return the bare base."""
    base = url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return base


def stream_request(
    chat_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float = 0.0,
    timeout: int = 600,
) -> dict:
    """One streaming chat request; returns timing + server-reported usage.

    ``ttft`` is time-to-first-token (includes any queueing on a --parallel 1
    slot). ``gen_tok_s`` is (completion_tokens - 1) / generation time, matching
    the convention used across this project's notes.
    """
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": temperature,
    }
    req = urllib.request.Request(
        chat_url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    first_token = last_token = None
    usage = None
    err = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    j = json.loads(data)
                except Exception:
                    continue
                if j.get("usage"):
                    usage = j["usage"]
                choices = j.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        now = time.time()
                        if first_token is None:
                            first_token = now
                        last_token = now
    except Exception as e:  # noqa: BLE001 — surface any transport error verbatim
        err = f"{type(e).__name__}: {e}"

    res = {
        "wall_s": round(time.time() - t0, 3),
        "ttft_s": round(first_token - t0, 3) if first_token else None,
        "gen_time_s": round(last_token - first_token, 3) if first_token else None,
        "err": err,
    }
    if usage:
        pt = usage.get("prompt_tokens") or 0
        ct = usage.get("completion_tokens") or 0
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        res["prompt_tokens"] = pt
        res["completion_tokens"] = ct
        res["cached_tokens"] = cached
        if res["ttft_s"] and pt:
            res["prompt_tok_s"] = round(pt / res["ttft_s"], 1)
        if res["gen_time_s"] and ct > 1:
            res["gen_tok_s"] = round((ct - 1) / res["gen_time_s"], 1)
    return res


def filler(n_blocks: int, tag: str) -> str:
    """Deterministic code-like padding with a unique nonce per block.

    Used to build a measurable prompt-processing workload. No hashing — the
    nonce alone defeats prefix caching.
    """
    out = []
    for i in range(n_blocks):
        out.append(
            f"def handler_{tag}_{i}(req, ctx):  # nonce {nonce()}\n"
            f"    data = ctx.fetch('key_{tag}_{i}', default=None)\n"
            f"    if data is None:\n"
            f"        raise LookupError('missing key {tag}_{i}')\n"
            f"    for item in data.get('items', []):\n"
            f"        item['seen_at'] = ctx.now()\n"
            f"    return {{'status': 'ok', 'count': len(data.get('items', []))}}\n"
        )
    return "\n".join(out)


def run_test(
    chat_url: str,
    model: str,
    name: str,
    make_messages,
    max_tokens: int,
    runs: int = 2,
) -> dict:
    """Run one test ``runs`` times (fresh nonce each run) and average."""
    results = []
    for i in range(runs):
        r = stream_request(chat_url, model, make_messages(), max_tokens)
        r["run"] = i
        results.append(r)
        time.sleep(1)
    ok = [r for r in results if not r["err"]]
    summary: dict = {"test": name, "results": results}
    if ok:
        summary["prompt_tok_s"] = round(
            sum(r.get("prompt_tok_s", 0) for r in ok) / len(ok), 1
        )
        summary["gen_tok_s"] = round(
            sum(r.get("gen_tok_s", 0) for r in ok) / len(ok), 1
        )
        ttfts = [r["ttft_s"] for r in ok if r["ttft_s"]]
        summary["ttft_s"] = round(sum(ttfts) / len(ttfts), 3) if ttfts else None
        summary["prompt_tokens"] = ok[0].get("prompt_tokens")
        summary["completion_tokens"] = ok[0].get("completion_tokens")
        summary["cached_tokens"] = ok[0].get("cached_tokens")
    else:
        summary["error"] = results[0]["err"]
    return summary


def discover_model(models_url: str) -> str | None:
    """Fallback when --model is omitted: use the first model the server lists."""
    try:
        with urllib.request.urlopen(models_url, timeout=10) as r:
            data = json.load(r)
        models = data.get("data") or []
        if models:
            return models[0].get("id")
    except Exception:
        pass
    return None


def capture_environment(base_url: str, model: str) -> dict:
    """Best-effort machine context so a submitted result is interpretable."""
    env: dict = {"endpoint_base": base_url, "model": model}

    # Total RAM from /proc/meminfo (Linux).
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    env["ram_total_gb"] = round(kb / 1024 / 1024, 1)
                    break
    except Exception:
        pass

    # GPU names from lspci (best effort; VRAM needs rocm-smi, left to the
    # sharing flow / oma-ai detect which knows the backend properly).
    try:
        out = subprocess.run(
            ["lspci"], capture_output=True, text=True, timeout=10
        ).stdout
        gpus = [
            line.split(None, 2)[-1].strip()
            for line in out.splitlines()
            if any(k in line for k in ("VGA", "Display", "3D controller"))
        ]
        if gpus:
            env["gpu"] = gpus
    except Exception:
        pass

    # Backend inference from the port (Lemonade 13305, omarchy-models 11435).
    if ":13305" in base_url:
        env["backend"] = "lemonade"
    elif ":11435" in base_url:
        env["backend"] = "omarchy-models"
    else:
        env["backend"] = "unknown"

    env["platform"] = platform.platform()
    env["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return env


def oma_ai_version() -> str | None:
    """Best effort: only resolvable if this runs inside the project env."""
    try:
        from importlib.metadata import version

        return version("oma-ai")
    except Exception:
        return None


def build_submission(env: dict, bench: dict, note: str) -> dict:
    """The package a user shares back: model + hardware + bench + note."""
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": env["timestamp"],
        "model": env["model"],
        "backend": env["backend"],
        "endpoint_base": env["endpoint_base"],
        "hardware": {
            "ram_total_gb": env.get("ram_total_gb"),
            "gpu": env.get("gpu"),
        },
        "oma_ai_version": oma_ai_version(),
        "bench": bench,
        "notes": note or "",
    }


def print_human_summary(bench: dict, env: dict) -> None:
    print()
    print("  Standardised local-model benchmark")
    print("  " + "-" * 46)
    print(f"  model : {env['model']}")
    print(f"  backend: {env['backend']}   endpoint: {env['endpoint_base']}")
    if env.get("ram_total_gb"):
        print(f"  RAM   : {env['ram_total_gb']} GB")
    if env.get("gpu"):
        print(f"  GPU   : {', '.join(env['gpu'])}")
    print()
    for t in bench["tests"]:
        if "error" in t:
            print(f"  {t['test']:<14} ERROR: {t['error']}")
            continue
        gen = t.get("gen_tok_s")
        prompt = t.get("prompt_tok_s")
        ttft = t.get("ttft_s")
        parts = []
        if gen is not None:
            parts.append(f"gen {gen} tok/s")
        if prompt is not None:
            parts.append(f"prompt {prompt} tok/s")
        if ttft is not None:
            parts.append(f"TTFT {ttft}s")
        print(f"  {t['test']:<14} {'  '.join(parts)}")
    print()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", help="Registered model name (else taken from the server)")
    p.add_argument(
        "--url", default=DEFAULT_URL, help=f"Server base URL (default {DEFAULT_URL})"
    )
    p.add_argument("--out", help="Write bench JSON here (default bench.json)")
    p.add_argument(
        "--package", action="store_true", help="Also write submission.json for sharing"
    )
    p.add_argument("--note", default="", help="Short note for a shared submission")
    p.add_argument("--json", action="store_true", help="Print full JSON to stdout")
    args = p.parse_args()

    base = normalise_base(args.url)
    chat_url = base + "/v1/chat/completions"
    models_url = base + "/v1/models"

    model = args.model or discover_model(models_url)
    if not model:
        print("error: no --model given and the server listed no models.", file=sys.stderr)
        return 1

    n = nonce()
    print(f"benchmarking {model} at {chat_url} (nonce {n})", flush=True)

    # Warmup: small request + a prefill request (stabilises the pipeline).
    stream_request(chat_url, model, [{"role": "user", "content": f"Say hi. [{n}]"}], 16)
    stream_request(
        chat_url,
        model,
        [{"role": "user", "content": f"Reply READY only. [{n}]\n\n{filler(12, 'w' + n)}"}],
        8,
    )

    tests = []
    tests.append(
        run_test(
            chat_url,
            model,
            "gen_speed",
            lambda: [
                {
                    "role": "user",
                    "content": (
                        "Write a detailed 400-word explanation of how database "
                        f"B-tree indexes work. Reference nonce {nonce()} somewhere "
                        "in the text. Do not use headings."
                    ),
                }
            ],
            512,
        )
    )
    tests.append(
        run_test(
            chat_url,
            model,
            "prompt_proc",
            lambda: [
                {
                    "role": "user",
                    "content": (
                        "Review this code for issues, but first reply with only "
                        "the word READY.\n\n"
                        f"{filler(30, 'm' + nonce())}\n\n[nonce {nonce()}]"
                    ),
                }
            ],
            8,
        )
    )

    bench = {"model": model, "endpoint_base": base, "tests": tests}
    env = capture_environment(base, model)

    out_path = args.out or "bench.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bench, f, indent=2)
    print(f"wrote {out_path}", flush=True)

    if args.package:
        submission = build_submission(env, bench, args.note)
        sub_path = "submission.json"
        with open(sub_path, "w", encoding="utf-8") as f:
            json.dump(submission, f, indent=2)
        print(f"wrote {sub_path} (share this back to the project)", flush=True)

    print_human_summary(bench, env)
    if args.json:
        print(json.dumps({"environment": env, "bench": bench}, indent=2))

    # Fail loudly if neither test produced a usable number.
    if all("error" in t for t in tests):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())