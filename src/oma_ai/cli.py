"""oma-ai command-line interface.

Subcommands: detect, install-server, install, verify.
`oma-ai wizard` chains them in a Textual TUI for first-time users (Phase 4).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from .detect import detect_system
from .gguf import GGUFError, read_gguf_info
from .lemonade import (
    DEFAULT_SERVER_URL,
    SNAPSHOT_HINT,
    has_lemonade,
    lemond_active,
    lemonade_gate_error,
    plan_download_model,
    plan_install_model,
    plan_install_server,
    run_plan,
    verify_server,
)
from .memory_fit import KV_DTYPE_BYTES, check_fit, select_compute_gpu
from .omarchy_models import (
    active_model,
    omarchy_models_available,
    plan_use_recipe,
)
from .recheck import analyze
from .reset import (
    build_reset_plan,
    downloaded_lemonade_models,
    load_state,
    record_deployment,
    run_reset,
)
from .skills import bundled_skills, install_skills, remove_skills, skill_status
from .whitelist import ModelSpec, load_whitelist, match_gpu


def cmd_detect(args: argparse.Namespace) -> int:
    report = detect_system()
    whitelist = load_whitelist()
    match = match_gpu(report, whitelist)
    output = report.to_dict()
    output["whitelist_match"] = {
        "gpu_id": match.gpu.id if match.gpu else None,
        "model_id": match.model.id if match.model else None,
        "reasons": match.reasons,
    }
    print(json.dumps(output, indent=2))
    return 0


def cmd_wizard(args: argparse.Namespace) -> int:
    """Launch the Textual guided-setup wizard (Phase 4, task 13)."""
    from .wizard import run_wizard  # lazy: Textual loads only for the wizard

    return run_wizard()


def _emit_plan(steps, dry_run: bool, assume_yes: bool) -> int:
    if dry_run:
        for index, step in enumerate(steps, start=1):
            print(f"[{index}/{len(steps)}] {step.description}")
            if step.command is not None:
                print("    $ " + " ".join(step.command))
            if step.snapshot_required:
                print(f"    ! {SNAPSHOT_HINT}")
        print("\n(dry run - nothing was executed)")
        return 0
    return run_plan(steps, assume_yes=assume_yes)


def cmd_install_server(args: argparse.Namespace) -> int:
    report = detect_system()
    match = match_gpu(report, load_whitelist())
    if match.reasons:
        for reason in match.reasons:
            print(f"note: {reason}", file=sys.stderr)
    steps = plan_install_server(match.gpu)
    return _emit_plan(steps, dry_run=args.dry_run, assume_yes=args.yes)


def cmd_install(args: argparse.Namespace) -> int:
    report = detect_system()
    match = match_gpu(report, load_whitelist())
    if match.gpu is None:
        print("error: no whitelisted GPU match - cannot install a model", file=sys.stderr)
        for reason in match.reasons:
            print(f"  - {reason}", file=sys.stderr)
        print("v1 supports the RX 9070 XT only; GPU PRs welcome (see README).", file=sys.stderr)
        return 1
    if match.model is None:
        print("error: GPU matched but no whitelisted model fits this machine", file=sys.stderr)
        for reason in match.reasons:
            print(f"  - {reason}", file=sys.stderr)
        return 1
    model = match.model
    if args.model is not None:
        found = next((m for m in match.gpu.models if m.id == args.model), None)
        if found is None:
            available = ", ".join(m.id for m in match.gpu.models)
            print(f"error: unknown model '{args.model}' (available: {available})", file=sys.stderr)
            return 2
        model = found
    gate_error = lemonade_gate_error(model)
    if gate_error:
        print(f"error: {gate_error}", file=sys.stderr)
        return 1
    steps = plan_install_model(
        match.gpu,
        model,
        report=report,
        ctx=args.ctx_size,
        kv_dtype=args.kv_dtype,
        force_ctx=args.force_ctx,
    )
    return _emit_plan(steps, dry_run=args.dry_run, assume_yes=args.yes)


def cmd_ensure_model(args: argparse.Namespace) -> int:
    """Download a whitelisted model if it is not on disk yet (never loads it).

    Called by scripts/wire-agent.sh before wiring an agent to a non-default
    model: Hermes pairs with the 30B, which the installer does not pull by
    default (only the 8B). Loading is left to the caller because it needs
    agent-specific flags (``--ctx-size``) and the loader skips an
    already-loaded model, which would pin the wrong context window.
    """
    report = detect_system()
    match = match_gpu(report, load_whitelist())
    if match.gpu is None:
        print("error: no whitelisted GPU match - cannot resolve a model", file=sys.stderr)
        for reason in match.reasons:
            print(f"  - {reason}", file=sys.stderr)
        return 1
    model = match.model
    if args.model is not None:
        found = next((m for m in match.gpu.models if m.id == args.model), None)
        if found is None:
            available = ", ".join(m.id for m in match.gpu.models)
            print(f"error: unknown model '{args.model}' (available: {available})", file=sys.stderr)
            return 2
        model = found
    if model is None:
        print("error: GPU matched but no whitelisted model fits this machine", file=sys.stderr)
        return 1
    gate_error = lemonade_gate_error(model)
    if gate_error:
        print(f"error: {gate_error}", file=sys.stderr)
        return 1
    load_name = model.name or f"{model.repo.split('/')[-1]}-{model.quant}"
    downloaded = downloaded_lemonade_models() if has_lemonade() else None
    if downloaded is not None and load_name in downloaded:
        print(f"already downloaded: {load_name}")
        return 0
    return run_plan(plan_download_model(match.gpu, model), assume_yes=True)


def cmd_verify(args: argparse.Namespace) -> int:
    ok, message = verify_server(args.url or DEFAULT_SERVER_URL)
    print(message)
    return 0 if ok else 1


def cmd_omarchy_model(args: argparse.Namespace) -> int:
    """Set up (or just report) an omarchy-models recipe model.

    Default action reports the active model; ``--use`` sets one up first.
    omarchy-models picks the model and checks VRAM/RAM fit, so the user never
    has to reason about model size or memory.
    """
    if not omarchy_models_available():
        print(
            "error: omarchy-models not found — is this an Omarchy system?",
            file=sys.stderr,
        )
        return 1
    if args.use:
        steps = plan_use_recipe(args.recipe)
        rc = _emit_plan(steps, dry_run=args.dry_run, assume_yes=args.yes)
        if rc != 0:
            return rc
    info = active_model()
    if args.json:
        print(json.dumps(info, indent=2))
        return 0
    if info is None:
        print("No omarchy model is set up yet.")
        print("Set one up with: oma-ai omarchy-model --use")
        return 0
    state = "active" if info["active"] else "inactive"
    print(f"model:    {info['model_id']} ({info['name']})")
    print(f"endpoint: {info['endpoint']}")
    print(f"context:  {info['context']}")
    print(f"state:    {state}")
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    """Full-undo safety net: remove models, unwire agents, stop the server."""
    packages = args.package or None
    if args.purge and not packages:
        # Only lemonade-server is a package the deploy actually installs on
        # Omarchy. pi-coding-agent ships with Omarchy itself (wire-agent skips
        # it when already present), so it is never the deploy's to remove —
        # dropping it would take out the OS's built-in agent. Users who want
        # more gone can pass explicit --package flags.
        packages = ["lemonade-server"]
    plan = build_reset_plan(remove_packages=args.purge, packages=packages)
    return run_reset(plan, assume_yes=args.yes, dry_run=args.dry_run)


def cmd_deploy_record(args: argparse.Namespace) -> int:
    """Record what a deploy installed + back up agent configs (for reset).

    Called by scripts/wire-agent.sh *before* it touches any config, so reset
    always has a clean pre-deploy snapshot to restore.
    """
    agents = [a for a in (args.agents or "").split(",") if a and a != "skip"]
    state = record_deployment(
        args.backend,
        models=args.model or [],
        recipes=args.recipe or [],
        agents=agents,
    )
    backed = [n for n, info in state["config_backups"].items() if info["existed"]]
    print(f"recorded deploy state (backend={args.backend})")
    print(f"  models:  {', '.join(state['models']) or '-'}")
    print(f"  recipes: {', '.join(state['recipes']) or '-'}")
    print(f"  agents:  {', '.join(state['agents']) or '-'}")
    print(f"  backed up agent configs: {', '.join(backed) or '(none existed yet)'}")
    return 0


def _print_recheck(result, lemond_running, models_on_disk) -> None:
    """Human-readable `oma-ai recheck` report."""
    if not result.has_deployment:
        print("No oma-ai deployment is recorded on this machine.")
        print("Running the installer will do a fresh setup.")
        return
    print("An AI deployment is recorded on this machine:")
    print(f"  backend: {result.backend or '-'}")
    print(f"  models:  {', '.join(result.recorded_models) or '-'}")
    print(f"  agents:  {', '.join(result.recorded_agents) or '-'}")
    if result.recorded_recipes:
        print(f"  recipes: {', '.join(result.recorded_recipes)}")
    if result.backend == "lemonade":
        if lemond_running is None:
            print("  server:  (couldn't check - is lemonade installed?)")
        elif lemond_running:
            on_disk = ", ".join(models_on_disk) if models_on_disk else "(none)"
            print(f"  server:  lemond is running; on disk: {on_disk}")
        else:
            print("  server:  lemond is NOT running")
    print()
    if result.backend == "lemonade" and result.gpu_matched:
        if result.drift:
            print(f"The current whitelist suggests: {result.suggested_model_name}")
            print(f"You have right now:             {', '.join(result.recorded_models)}")
            print("'Update' would install the suggested model and re-wire the agents.")
        else:
            print(f"You are on the current whitelist suggestion ({result.suggested_model_name}).")
        if result.removed_models:
            print(f"No longer offered by the whitelist: {', '.join(result.removed_models)}")
    elif result.backend == "lemonade":
        print("This GPU is not in the current whitelist - no model suggestion.")


def cmd_recheck(args: argparse.Namespace) -> int:
    """Read-only: report an existing deploy + whether the whitelist drifted."""
    state = load_state()
    report = detect_system()
    whitelist = load_whitelist(args.whitelist) if args.whitelist else load_whitelist()
    result = analyze(state, report, whitelist)

    # Best-effort live checks (lemonade backend only; None = couldn't check).
    lemond_running: bool | None = None
    models_on_disk: list[str] | None = None
    if result.backend == "lemonade" and has_lemonade():
        lemond_running = lemond_active()
        if lemond_running:
            models_on_disk = downloaded_lemonade_models()

    if args.json:
        payload = result.to_dict()
        payload["lemond_running"] = lemond_running
        payload["models_on_disk"] = models_on_disk
        print(json.dumps(payload, indent=2))
        return 0
    _print_recheck(result, lemond_running, models_on_disk)
    return 0


def cmd_skills(args: argparse.Namespace) -> int:
    """Install/remove the bundled agent skills (benchmark + share)."""
    agents = ["pi", "hermes"] if args.agent == "both" else [args.agent]
    if args.action == "install":
        lines = install_skills(agents)
        for line in lines:
            print(line)
        if not lines:
            print("no bundled skills found to install")
        return 0
    if args.action == "remove":
        lines = remove_skills(agents)
        for line in lines:
            print(line)
        if not lines:
            print("no bundled skills installed to remove")
        return 0
    # status
    status = skill_status(agents)
    names = bundled_skills()
    if args.json:
        print(json.dumps({"bundled": names, "status": status}, indent=2))
        return 0
    print(f"bundled skills: {', '.join(names) or '(none)'}")
    for agent, skills in status.items():
        for name, installed in skills.items():
            print(f"  {agent}: {name} - {'installed' if installed else 'not installed'}")
    return 0


def _resolve_model_spec(model_arg: str):
    """Resolve ``--model`` to a ModelSpec: a whitelisted id, or a GGUF file path.

    For a GGUF file the VRAM footprint is the file size (weights on disk) and the
    architecture dimensions come from the header; for a whitelisted id the spec
    (including its curated ``min_vram_bytes`` footprint) comes from the whitelist.
    """
    whitelist = load_whitelist()
    for gpu in whitelist.gpus:
        for model in gpu.models:
            if model.id == model_arg:
                return model, f"whitelist:{model.id}"
    if os.path.exists(model_arg):
        info = read_gguf_info(model_arg)
        spec = ModelSpec(
            id=info.architecture,
            repo="",
            quant="",
            name=info.name or info.architecture,
            min_vram_bytes=info.file_size_bytes,
            n_layers=info.n_layers,
            n_kv_heads=info.n_kv_heads,
            head_dim=info.head_dim,
        )
        return spec, f"gguf:{model_arg}"
    raise ValueError(
        f"unknown model {model_arg!r} — not a whitelisted id and not an existing .gguf file"
    )


def _print_memory_report(spec, source, fit, gpu, args, ram_bytes) -> None:
    def gib(b: int) -> str:
        return f"{b / 1024**3:.1f}"

    print(f"Memory fit: {spec.name}  ({source})")
    print(f"  Requested ctx   : {args.ctx}")
    print(
        f"  KV dtype        : {args.kv_dtype}"
        f" ({KV_DTYPE_BYTES.get(args.kv_dtype, 2)} bytes/element)"
    )
    print(f"  Model footprint : {gib(fit.model_footprint_bytes)} GiB")
    if fit.kv_bytes_per_token:
        print(
            f"  KV cache       : {fit.kv_bytes_per_token / 1024**2:.2f} MiB/token"
            f"  ({spec.n_layers} layers · {spec.n_kv_heads} kv heads · {spec.head_dim} head_dim)"
        )
    if gpu is not None:
        print(
            f"  GPU            : {gpu.name} — {gib(gpu.vram_bytes)} GiB VRAM"
            f" ({gib(fit.vram_available_bytes)} GiB usable after headroom)"
        )
    print(f"  System RAM      : {gib(ram_bytes)} GiB")
    print(f"  Safe ctx        : {fit.safe_ctx}")
    if fit.fits:
        print(f"  ✓ ctx {args.ctx} fits — safe up to {fit.safe_ctx} on this machine")
    else:
        print(f"  ✗ ctx {args.ctx} is UNSAFE — it exceeds the safe ctx {fit.safe_ctx}:")
        for reason in fit.reasons:
            print(f"      - {reason}")
        if fit.safe_ctx:
            print(f"    Suggested: --ctx {fit.safe_ctx}")


def cmd_check_memory(args: argparse.Namespace) -> int:
    """Diagnostic: does this model + context window fit this machine's memory?"""
    try:
        spec, source = _resolve_model_spec(args.model)
    except (ValueError, GGUFError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = detect_system()
    fit = check_fit(report, spec, args.ctx, kv_dtype=args.kv_dtype)
    gpu = select_compute_gpu(report)

    if args.json:
        out = fit.to_dict()
        out["model"] = {"id": spec.id, "name": spec.name, "source": source}
        out["kv_dtype"] = args.kv_dtype
        out["ram_bytes"] = report.ram_bytes
        if gpu is not None:
            out["gpu"] = {"name": gpu.name, "vram_bytes": gpu.vram_bytes}
        print(json.dumps(out, indent=2))
    else:
        _print_memory_report(spec, source, fit, gpu, args, report.ram_bytes)

    return 0 if fit.fits else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oma-ai",
        description="Local AI installer for new Omarchy users (v1: RX 9070 XT).",
    )
    parser.add_argument("--version", action="version", version=f"oma-ai {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    detect = subparsers.add_parser("detect", help="Detect hardware and print a JSON report")
    detect.set_defaults(handler=cmd_detect)

    wizard = subparsers.add_parser(
        "wizard", help="Guided first-run setup (interactive Textual wizard)"
    )
    wizard.set_defaults(handler=cmd_wizard)

    install_server = subparsers.add_parser(
        "install-server", help="Install/configure Lemonade Server"
    )
    install_server.add_argument("--dry-run", action="store_true", help="Print the plan only")
    install_server.add_argument("--yes", action="store_true", help="Skip confirmations")
    install_server.set_defaults(handler=cmd_install_server)

    install = subparsers.add_parser("install", help="Deploy the whitelisted model")
    install.add_argument("--dry-run", action="store_true", help="Print the plan only")
    install.add_argument("--yes", action="store_true", help="Skip confirmations")
    install.add_argument("--model", help="Pick a non-default whitelisted model by id")
    install.add_argument(
        "--ctx-size",
        type=int,
        help="Requested context window. The memory-fit guard caps it if unsafe "
        "(pass --force-ctx to override). Omit to let Lemonade choose.",
    )
    install.add_argument(
        "--kv-dtype",
        default="fp16",
        choices=sorted(KV_DTYPE_BYTES),
        help="KV cache dtype for the fit check (fp16 is the conservative default)",
    )
    install.add_argument(
        "--force-ctx",
        action="store_true",
        help="Override the memory-fit guard: load the requested ctx even if unsafe "
        "(warns — may spill to RAM / OOM)",
    )
    install.set_defaults(handler=cmd_install)

    ensure_model = subparsers.add_parser(
        "ensure-model",
        help="Download a whitelisted model if missing, without loading it (used by wire-agent.sh)",
    )
    ensure_model.add_argument(
        "--model", help="Whitelisted model id to ensure (default: the GPU's default model)"
    )
    ensure_model.set_defaults(handler=cmd_ensure_model)

    verify = subparsers.add_parser("verify", help="Health-check the local Lemonade server")
    verify.add_argument("--url", help=f"Server URL (default: {DEFAULT_SERVER_URL})")
    verify.set_defaults(handler=cmd_verify)

    omarchy_model = subparsers.add_parser(
        "omarchy-model",
        help=(
            "Set up / report an omarchy-models recipe model "
            "(auto-picked for this machine — no AI/VRAM knowledge needed)"
        ),
    )
    omarchy_model.add_argument(
        "--use",
        action="store_true",
        help="set up + run a recipe (default action: just report the active model)",
    )
    omarchy_model.add_argument(
        "--recipe",
        help="recipe id to pass to --use (default: the best text model for this machine)",
    )
    omarchy_model.add_argument(
        "--json",
        action="store_true",
        help="print the active model as JSON (for scripts / agent wiring)",
    )
    omarchy_model.add_argument(
        "--dry-run", action="store_true", help="with --use: print the plan only"
    )
    omarchy_model.add_argument(
        "--yes", action="store_true", help="with --use: skip confirmations"
    )
    omarchy_model.set_defaults(handler=cmd_omarchy_model)

    reset = subparsers.add_parser(
        "reset",
        help=(
            "Full-undo safety net: remove the models, restore the agent "
            "configs, and stop the server (cleans up a broken/messy AI install)"
        ),
    )
    reset.add_argument("--dry-run", action="store_true", help="Print the plan only")
    reset.add_argument("--yes", "-y", action="store_true", help="Skip the confirmation")
    reset.add_argument(
        "--purge",
        action="store_true",
        help="also remove the packages the deploy installed (default: lemonade-server) with `omarchy pkg drop`",
    )
    reset.add_argument(
        "--package",
        action="append",
        help="package to remove with --purge (repeatable; overrides the defaults)",
    )
    reset.set_defaults(handler=cmd_reset)

    deploy_record = subparsers.add_parser(
        "deploy-record",
        help="record what a deploy installed + back up agent configs (used by the deploy scripts)",
    )
    deploy_record.add_argument(
        "--backend", required=True, choices=["lemonade", "omarchy"], help="which backend was deployed"
    )
    deploy_record.add_argument(
        "--model", action="append", help="Lemonade model name to record (repeatable)"
    )
    deploy_record.add_argument(
        "--recipe", action="append", help="omarchy-models recipe to record (repeatable)"
    )
    deploy_record.add_argument(
        "--agents", default="", help="comma-separated agents wired (pi,hermes)"
    )
    deploy_record.set_defaults(handler=cmd_deploy_record)

    recheck = subparsers.add_parser(
        "recheck",
        help=(
            "report an existing AI deploy + whether the current whitelist now "
            "suggests a different model (read-only; used on re-runs)"
        ),
    )
    recheck.add_argument(
        "--json", action="store_true", help="machine-readable output (for scripts / smoke.sh)"
    )
    recheck.add_argument(
        "--whitelist",
        help="whitelist JSON to compare against (default: the bundled whitelist)",
    )
    recheck.set_defaults(handler=cmd_recheck)

    skills = subparsers.add_parser(
        "skills",
        help="Install/remove the bundled agent skills (benchmark + share back)",
    )
    skills.add_argument("action", choices=["install", "remove", "status"])
    skills.add_argument(
        "--agent", default="both", choices=["pi", "hermes", "both"],
        help="Which agent(s) to target (default: both)",
    )
    skills.add_argument("--json", action="store_true", help="JSON output (status)")
    skills.set_defaults(handler=cmd_skills)

    check_memory = subparsers.add_parser(
        "check-memory",
        help="Check whether a model + context window fits this machine's memory (OOM-risk diagnostic)",
    )
    check_memory.add_argument(
        "--model", required=True, help="whitelisted model id, or a path to a .gguf file"
    )
    check_memory.add_argument("--ctx", required=True, type=int, help="context window to check")
    check_memory.add_argument(
        "--kv-dtype",
        default="fp16",
        choices=sorted(KV_DTYPE_BYTES),
        help="KV cache dtype (default: fp16 — the conservative choice)",
    )
    check_memory.add_argument("--json", action="store_true", help="machine-readable output")
    check_memory.set_defaults(handler=cmd_check_memory)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())