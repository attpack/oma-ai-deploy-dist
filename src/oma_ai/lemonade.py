"""Lemonade Server install / model deploy / verify planner.

Everything is planned as explicit command steps first. Real execution only
happens with --yes, and every system-modifying step prints an
omarchy-snapshot reminder (see PROJECT.md repo rules).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

from .detect import SystemReport
from .memory_fit import apply_ctx_guard
from .whitelist import GpuSpec, ModelSpec

DEFAULT_SERVER_URL = "http://127.0.0.1:13305"
SNAPSHOT_HINT = (
    "System-modifying step. Take an omarchy-snapshot checkpoint first "
    "(omarchy-snapshot), then re-run with --yes to proceed."
)


@dataclass
class Step:
    description: str
    command: list[str] | None = None  # None = informational only
    snapshot_required: bool = False
    allow_failure: bool = False  # probe steps expected to fail on fresh machines


def has_lemonade() -> bool:
    return shutil.which("lemonade") is not None


# Per-process cache of a SUCCESSFUL version probe only. The Lemonade version
# cannot change mid-run (the wizard installs the server before model pick), and
# `lemonade --version` is a Python CLI startup — re-probing per model in the
# pick list would add seconds. None (not installed / probe failed) is never
# cached, so a fresh machine re-probes after the server-install step.
_VERSION_CACHE: dict[str, str] = {}


def get_lemonade_version() -> str | None:
    """Return the installed Lemonade version string, or None if not installed.
    
    Parses `lemonade --version` output. Expected format: version string like
    "2026.48.3" or "2026.51" (year.month[.patch]). Returns None if the command
    fails or produces unparseable output. Successful results are cached.
    """
    if "version" in _VERSION_CACHE:
        return _VERSION_CACHE["version"]
    if not has_lemonade():
        return None
    try:
        proc = subprocess.run(
            ["lemonade", "--version"],
            capture_output=True,
            timeout=10,
            check=False,
            text=True,
        )
        if proc.returncode != 0:
            return None
        # Extract version from output; could be "lemonade 2026.48.3" or just "2026.48.3"
        # Try to find a version-like pattern (digits and dots)
        import re
        match = re.search(r'(\d+\.\d+(?:\.\d+)?)', proc.stdout)
        if match:
            _VERSION_CACHE["version"] = match.group(1)
            return match.group(1)
        return None
    except (OSError, subprocess.SubprocessError, TimeoutError):
        return None


def version_meets_minimum(installed: str | None, minimum: str) -> bool:
    """Check if installed version meets or exceeds minimum version.
    
    Versions are year.month[.patch] format (e.g., "2026.48.3", "2026.51").
    Comparison is done component-by-component as integers.
    
    Args:
        installed: The installed version string, or None if not installed
        minimum: The minimum required version string (e.g., "2026.51")
    
    Returns:
        True if installed >= minimum, False otherwise. An empty minimum means
        "no gate" and always passes. Returns False if installed is None and a
        gate exists.
    """
    if not minimum:  # empty minimum = no gate
        return True
    if installed is None:
        return False
    
    # Parse versions into tuples of ints
    def parse_version(v: str) -> tuple[int, ...]:
        try:
            return tuple(int(x) for x in v.split("."))
        except (ValueError, AttributeError):
            return (0,)
    
    inst = parse_version(installed)
    min_v = parse_version(minimum)
    
    # Pad shorter tuple with zeros for comparison
    max_len = max(len(inst), len(min_v))
    inst_padded = inst + (0,) * (max_len - len(inst))
    min_padded = min_v + (0,) * (max_len - len(min_v))
    
    return inst_padded >= min_padded


def lemonade_gate_error(model: ModelSpec) -> str | None:
    """Refusal message if the installed Lemonade is below model.min_lemonade.

    Returns None when the model has no gate, the gate is satisfied, or Lemonade
    is not installed yet (the server-install step pulls the latest release, so
    gating a fresh machine would be a false negative).
    """
    if not model.min_lemonade:
        return None
    installed = get_lemonade_version()
    if installed is None:
        return None
    if not version_meets_minimum(installed, model.min_lemonade):
        return (
            f"{model.id} requires Lemonade >= {model.min_lemonade} "
            f"(installed: {installed}). Update Lemonade Server first: "
            f"`omarchy pkg add lemonade-server` (or update via the Omarchy menu)."
        )
    return None


def lemond_active() -> bool:
    """True if the system lemond.service unit is currently active."""
    try:
        proc = subprocess.run(
            ["systemctl", "is-active", "--quiet", "lemond.service"],
            capture_output=True,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _service_steps() -> list[Step]:
    """Steps to make sure the Lemonade server service is running."""
    if lemond_active():
        return [Step("Lemonade server service (lemond.service) is already running")]
    return [
        Step(
            "Enable and start the Lemonade server service (lemond.service)",
            ["sudo", "systemctl", "enable", "--now", "lemond.service"],
            snapshot_required=True,
        ),
        Step("Give the server a moment to bind its port", ["sleep", "3"]),
    ]


def plan_install_server(gpu: GpuSpec | None) -> list[Step]:
    """Plan Lemonade Server installation + backend configuration."""
    steps: list[Step] = [
        Step(
            "Check for an existing Lemonade installation",
            ["lemonade", "--version"],
            allow_failure=True,  # expected to fail on a fresh machine
        ),
    ]
    if not has_lemonade():
        # lemonade-server ships in Arch's EXTRA repo (verified on the
        # factory-reset testpc, 2027-01-01), so use `omarchy pkg add`
        # (official repos) — NOT `omarchy pkg aur add`: the AUR variant
        # returns false for extra-repo packages, which surfaced as a hard
        # step failure under the wizard's non-interactive (stdin=DEVNULL) runner.
        steps.append(
            Step(
                "Install lemonade-server from Arch's extra repo",
                ["omarchy", "pkg", "add", "lemonade-server"],
                snapshot_required=True,
            )
        )
    else:
        steps.append(
            Step("Lemonade is already installed - skipping package step")
        )
    steps.extend(_service_steps())
    if gpu is not None:
        steps.append(
            Step(
                f"Set the llama.cpp backend to '{gpu.default_backend}' — the "
                f"curated, known-good choice for this GPU (an alternative "
                f"({', '.join(gpu.alternative_backends) or 'none'}) exists; "
                f"benchmarking later confirms the better one — nothing to "
                f"choose now)",
                ["lemonade", "config", "set", f"llamacpp.backend={gpu.default_backend}"],
                snapshot_required=True,
            )
        )
    else:
        steps.append(
            Step("No whitelisted GPU match - keeping Lemonade defaults (Vulkan)")
        )
    steps.append(Step("Check server status", ["lemonade", "status"], allow_failure=True))
    return steps


def plan_download_model(gpu: GpuSpec, model: ModelSpec) -> list[Step]:
    """Plan ONLY the download (pull) of a whitelisted model - no load step.

    ``oma-ai ensure-model`` uses this so the agent-wiring step can guarantee a
    non-default model is on disk before it is loaded with agent-specific flags.
    Hermes pairs with the 30B (the installer only pulls the 8B by default), so
    wiring Hermes must download it first. Loading is deliberately left to the
    caller: the loader skips an already-loaded model, so loading here - without
    the agent's ``--ctx-size`` - would pin the wrong context window.
    """
    # Registry checkpoint syntax: owner/repo:variant (variant == the quant
    # name on HF GGUF repos). Confirmed on the RX 9070 XT test box: a bare
    # repo pull prompts for variant selection and fails non-interactively.
    pull = ["lemonade", "pull", f"{model.repo}:{model.quant}", "--source", "huggingface"]
    if model.id:
        pull += ["--alias", model.id]
    return [
        Step(
            f"Download {model.id} ({model.repo}, {model.quant}) from Hugging Face",
            pull,
        ),
    ]


def plan_install_model(
    gpu: GpuSpec,
    model: ModelSpec,
    report: SystemReport | None = None,
    ctx: int | None = None,
    kv_dtype: str = "fp16",
    force_ctx: bool = False,
) -> list[Step]:
    """Plan model download + load for a matched GPU/model pair.

    When ``report`` and ``ctx`` are both given, the memory-fit guard (Task 17)
    caps an unsafe context window before the load step and records
    what/why/how-to-override as NOTE steps. ``force_ctx`` honours an unsafe ctx
    with a warning instead of capping it. With no ``ctx`` the load step is
    unchanged (Lemonade's own default applies).
    """
    # `lemonade load` resolves the registered name, not pull's alias.
    # Lemonade names checkpoint pulls "{repo-basename}-{variant}"; the
    # whitelist can pin it explicitly via ModelSpec.name.
    load_name = model.name or f"{model.repo.split('/')[-1]}-{model.quant}"
    steps: list[Step] = plan_download_model(gpu, model)

    load_cmd = ["lemonade", "load", load_name]
    if report is not None and ctx is not None:
        effective, notes = apply_ctx_guard(
            report, model, ctx, kv_dtype=kv_dtype, override=force_ctx
        )
        for note in notes:
            steps.append(Step(note))
        if effective <= 0:
            steps.append(
                Step(
                    "Memory-fit guard: this model does not fit the machine's usable "
                    "VRAM, so the load step is skipped",
                )
            )
            return steps
        load_cmd += ["--ctx-size", str(effective)]

    steps.append(
        Step(
            f"Load the model into the running server (registered name: {load_name})",
            load_cmd,
        ),
    )
    steps.append(
        Step(
            "NOTE: exact checkpoint syntax (repo:quant) and per-model backend flags "
            "must be confirmed on the RX 9070 XT test machine; adjust here if the "
            "pull grabs the wrong quant",
        ),
    )
    steps.append(
        Step(
            "Verify with `oma-ai verify` (and optionally `oma-ai install --dry-run` "
            "output) before marking the milestone done",
        ),
    )
    return steps


def run_plan(steps: list[Step], assume_yes: bool = False, input_fn: Callable[[str], str] = input) -> int:
    """Execute a plan step by step. Returns a process exit code."""
    for index, step in enumerate(steps, start=1):
        print(f"[{index}/{len(steps)}] {step.description}")
        if step.command is None:
            continue
        print("    $ " + " ".join(step.command))
        if step.snapshot_required:
            print(f"    ! {SNAPSHOT_HINT}")
        if not assume_yes:
            answer = input_fn("    Proceed? [y/N] ").strip().lower()
            if answer != "y":
                print("    skipped by user")
                continue
        try:
            result = subprocess.run(step.command, check=False)
            returncode = result.returncode
        except OSError as exc:
            if step.allow_failure:
                print(f"    ({exc.__class__.__name__}: {exc} - allowed for this step)")
                continue
            print(f"    FAILED: {exc}")
            return 127
        if returncode != 0:
            if step.allow_failure:
                print(f"    (exit {returncode} - allowed for this step)")
                continue
            print(f"    FAILED (exit {returncode})")
            return returncode
    return 0


def fetch_models(base_url: str = DEFAULT_SERVER_URL, timeout: float = 5.0) -> list[str]:
    """GET /api/v1/models and return model ids. Raises on failure."""
    url = base_url.rstrip("/") + "/api/v1/models"
    request = urllib.request.Request(url)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return [model.get("id", "") for model in payload.get("data", [])]


def verify_server(base_url: str = DEFAULT_SERVER_URL, timeout: float = 5.0) -> tuple[bool, str]:
    """Health-check the local Lemonade server (OpenAI-compatible endpoint)."""
    try:
        models = fetch_models(base_url, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - any failure is a failed health check
        return False, f"server not reachable at {base_url}: {exc}"
    if not models:
        return True, f"server reachable at {base_url}, but no models are loaded yet"
    return True, f"server OK at {base_url}; models: {', '.join(models)}"