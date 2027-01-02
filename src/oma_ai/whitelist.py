"""GPU -> model whitelist: bundled data, schema validation, matching.

The whitelist is the single source of truth for which models may be deployed
on which GPUs. It is curated JSON in the repo, validated by pytest, and grown
via community PRs (see PROJECT.md). No AI-driven model picking.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from importlib import resources

from .detect import AMD_VENDOR, SystemReport

GPU_ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
PCI_ID_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{4}$")
ALLOWED_BACKENDS = {"vulkan", "rocm", "system"}

GIB = 1024**3


@dataclass
class ModelSpec:
    id: str
    repo: str
    quant: str
    name: str = ""  # Lemonade registered name; defaults to repo-basename-quant
    file: str | None = None
    min_vram_bytes: int = 0
    min_ram_bytes: int = 0
    default: bool = False
    notes: str = ""
    # Memory-fit guard (Phase 3e): architecture for KV-cache estimation. 0 = unknown.
    n_layers: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0
    # Agent-aware suitability flags (docs/agent-wiring-spec.md, Task A).
    needs_offload: bool = False  # weights exceed VRAM -> partial CPU offload
    kv_safe: bool = False        # q8_0 KV safe? False = fp16-only (conservative)
    pairs_with: list[str] = field(default_factory=list)  # agents validated for
    known_issues: str = ""       # caveat shown to the user at pick time
    # Roster metadata (Path B): role/vision drive selection + display.
    vision: bool = False         # model accepts image input (multimodal)
    role: str = ""               # curated role label, e.g. "hermes-fast", "fallback"
    # Hybrid / sliding-window attention (Path B KV model). Only the counted
    # layers grow their KV cache with context; linear (Gated DeltaNet) and
    # sliding-window layers hold a fixed-size or window-bounded state that is
    # accounted for in min_vram_bytes instead. 0 = unspecified -> n_layers
    # (uniform attention), which keeps every pre-Path-B entry backward compatible.
    kv_layers: int = 0
    attention_type: str = ""     # "uniform" | "hybrid_linear" | "sliding_window"
    floor_exception: bool = False  # explicitly allowed below an agent's min_ctx
    # Uncensored / abliterated variants — a user-facing toggle in the model list
    # (the wizard can show/hide them); curated like any other whitelist entry.
    uncensored: bool = False
    # Minimum Lemonade release whose bundled llama.cpp can load this model's
    # architecture (e.g. "2026.51"); empty = no gate. The installer must refuse
    # below this — the whitelist is the functionality gateway. MiniCPM5 (stock +
    # uncensored) needs llama.cpp b12847+ (minicpm5_moe), i.e. Lemonade >= 2026.51.
    min_lemonade: str = ""


@dataclass
class AgentSpec:
    """A coding agent's context requirement (docs/agent-wiring-spec.md)."""

    id: str
    name: str
    min_ctx: int = 0  # minimum context the agent needs (hermes: 65536)


@dataclass
class GpuSpec:
    id: str
    name: str
    pci_ids: list[str] = field(default_factory=list)
    vram_bytes_min: int = 0
    default_backend: str = "vulkan"
    alternative_backends: list[str] = field(default_factory=list)
    models: list[ModelSpec] = field(default_factory=list)


@dataclass
class Whitelist:
    version: int = 1
    gpus: list[GpuSpec] = field(default_factory=list)
    agents: list[AgentSpec] = field(default_factory=list)


@dataclass
class MatchResult:
    gpu: GpuSpec | None
    model: ModelSpec | None
    reasons: list[str] = field(default_factory=list)


def validate_whitelist(data: object) -> list[str]:
    """Return human-readable schema errors; an empty list means valid."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["top-level JSON must be an object"]
    if data.get("version") != 1:
        errors.append("version must be 1")
    gpus = data.get("gpus")
    if not isinstance(gpus, list) or not gpus:
        errors.append("gpus must be a non-empty list")
        return errors
    seen_gpu_ids: set[str] = set()
    for i, gpu in enumerate(gpus):
        where = f"gpus[{i}]"
        if not isinstance(gpu, dict):
            errors.append(f"{where} must be an object")
            continue
        gid = gpu.get("id")
        if not isinstance(gid, str) or not GPU_ID_RE.match(gid):
            errors.append(f"{where}.id must be a lowercase slug, got {gid!r}")
        if isinstance(gid, str) and gid in seen_gpu_ids:
            errors.append(f"{where}.id duplicate: {gid}")
        if isinstance(gid, str):
            seen_gpu_ids.add(gid)
        if not isinstance(gpu.get("name"), str) or not gpu.get("name", "").strip():
            errors.append(f"{where}.name must be a non-empty string")
        pci = gpu.get("pci_ids")
        if not isinstance(pci, list) or not pci or not all(
            isinstance(p, str) and PCI_ID_RE.match(p) for p in pci
        ):
            errors.append(f"{where}.pci_ids must be a non-empty list of 'xxxx:yyyy'")
        if not isinstance(gpu.get("vram_bytes_min", 0), int) or gpu.get("vram_bytes_min", 0) < 0:
            errors.append(f"{where}.vram_bytes_min must be a non-negative integer")
        backend = gpu.get("default_backend", "vulkan")
        if backend not in ALLOWED_BACKENDS:
            errors.append(f"{where}.default_backend must be one of {sorted(ALLOWED_BACKENDS)}")
        alts = gpu.get("alternative_backends", [])
        if not isinstance(alts, list) or any(b not in ALLOWED_BACKENDS for b in alts):
            errors.append(f"{where}.alternative_backends must be a list of allowed backends")
        if isinstance(alts, list) and backend in alts:
            errors.append(f"{where}.alternative_backends must not contain the default_backend")
        models = gpu.get("models")
        if not isinstance(models, list) or not models:
            errors.append(f"{where}.models must be a non-empty list")
            continue
        seen_model_ids: set[str] = set()
        n_default = 0
        for j, model in enumerate(models):
            mw = f"{where}.models[{j}]"
            if not isinstance(model, dict):
                errors.append(f"{mw} must be an object")
                continue
            mid = model.get("id")
            if not isinstance(mid, str) or not GPU_ID_RE.match(mid):
                errors.append(f"{mw}.id must be a lowercase slug, got {mid!r}")
            if isinstance(mid, str) and mid in seen_model_ids:
                errors.append(f"{mw}.id duplicate: {mid}")
            if isinstance(mid, str):
                seen_model_ids.add(mid)
            repo = model.get("repo")
            if not isinstance(repo, str) or not REPO_RE.match(repo):
                errors.append(f"{mw}.repo must look like 'owner/name', got {repo!r}")
            if not isinstance(model.get("quant"), str) or not model.get("quant", "").strip():
                errors.append(f"{mw}.quant must be a non-empty string")
            mfile = model.get("file")
            if mfile is not None and (not isinstance(mfile, str) or not mfile.endswith(".gguf")):
                errors.append(f"{mw}.file must be a '.gguf' filename or null")
            for key in (
                "min_vram_bytes",
                "min_ram_bytes",
                "n_layers",
                "n_kv_heads",
                "head_dim",
                "kv_layers",
            ):
                value = model.get(key, 0)
                if not isinstance(value, int) or value < 0:
                    errors.append(f"{mw}.{key} must be a non-negative integer")
            for key in ("needs_offload", "kv_safe"):
                if key in model and not isinstance(model[key], bool):
                    errors.append(f"{mw}.{key} must be a boolean")
            pw = model.get("pairs_with", [])
            if not isinstance(pw, list) or any(not isinstance(p, str) for p in pw):
                errors.append(f"{mw}.pairs_with must be a list of strings")
            if "known_issues" in model and not isinstance(model["known_issues"], str):
                errors.append(f"{mw}.known_issues must be a string")
            for key in ("vision", "floor_exception", "uncensored"):
                if key in model and not isinstance(model[key], bool):
                    errors.append(f"{mw}.{key} must be a boolean")
            if "role" in model and not isinstance(model["role"], str):
                errors.append(f"{mw}.role must be a string")
            if "attention_type" in model and not isinstance(model["attention_type"], str):
                errors.append(f"{mw}.attention_type must be a string")
            if "min_lemonade" in model and not isinstance(model["min_lemonade"], str):
                errors.append(f"{mw}.min_lemonade must be a string")
            kv_l = model.get("kv_layers", 0)
            n_l = model.get("n_layers", 0)
            if isinstance(kv_l, int) and isinstance(n_l, int):
                if kv_l > 0 and n_l > 0 and kv_l > n_l:
                    errors.append(
                        f"{mw}.kv_layers ({kv_l}) cannot exceed n_layers ({n_l})"
                    )
            if model.get("default") is True:
                n_default += 1
            elif "default" in model and model["default"] is not False:
                errors.append(f"{mw}.default must be a boolean")
        if n_default != 1:
            errors.append(f"{where} must have exactly one default model (found {n_default})")
    agents = data.get("agents", [])
    if not isinstance(agents, list):
        errors.append("agents must be a list")
        agents = []
    seen_agent_ids: set[str] = set()
    for i, agent in enumerate(agents):
        where = f"agents[{i}]"
        if not isinstance(agent, dict):
            errors.append(f"{where} must be an object")
            continue
        aid = agent.get("id")
        if not isinstance(aid, str) or not GPU_ID_RE.match(aid):
            errors.append(f"{where}.id must be a lowercase slug, got {aid!r}")
        if isinstance(aid, str) and aid in seen_agent_ids:
            errors.append(f"{where}.id duplicate: {aid}")
        if isinstance(aid, str):
            seen_agent_ids.add(aid)
        if not isinstance(agent.get("name"), str) or not agent.get("name", "").strip():
            errors.append(f"{where}.name must be a non-empty string")
        mctx = agent.get("min_ctx", 0)
        if not isinstance(mctx, int) or mctx < 0:
            errors.append(f"{where}.min_ctx must be a non-negative integer")
    return errors


def _to_whitelist(data: dict) -> Whitelist:
    gpus = []
    for gpu in data["gpus"]:
        models = [
            ModelSpec(
                id=m["id"],
                repo=m["repo"],
                quant=m["quant"],
                name=m.get("name", ""),
                file=m.get("file"),
                min_vram_bytes=m.get("min_vram_bytes", 0),
                min_ram_bytes=m.get("min_ram_bytes", 0),
                default=m.get("default", False),
                notes=m.get("notes", ""),
                n_layers=m.get("n_layers", 0),
                n_kv_heads=m.get("n_kv_heads", 0),
                head_dim=m.get("head_dim", 0),
                needs_offload=m.get("needs_offload", False),
                kv_safe=m.get("kv_safe", False),
                pairs_with=list(m.get("pairs_with", [])),
                known_issues=m.get("known_issues", ""),
                vision=m.get("vision", False),
                role=m.get("role", ""),
                kv_layers=m.get("kv_layers", 0),
                attention_type=m.get("attention_type", ""),
                floor_exception=m.get("floor_exception", False),
                uncensored=m.get("uncensored", False),
                min_lemonade=m.get("min_lemonade", ""),
            )
            for m in gpu["models"]
        ]
        gpus.append(
            GpuSpec(
                id=gpu["id"],
                name=gpu["name"],
                pci_ids=list(gpu["pci_ids"]),
                vram_bytes_min=gpu.get("vram_bytes_min", 0),
                default_backend=gpu.get("default_backend", "vulkan"),
                alternative_backends=list(gpu.get("alternative_backends", [])),
                models=models,
            )
        )
    agents = [
        AgentSpec(id=a["id"], name=a["name"], min_ctx=a.get("min_ctx", 0))
        for a in data.get("agents", [])
    ]
    return Whitelist(version=data["version"], gpus=gpus, agents=agents)


def load_whitelist(path: str | None = None) -> Whitelist:
    """Load and validate the whitelist (bundled by default). Raises ValueError."""
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        ref = resources.files("oma_ai").joinpath("data", "whitelist.json")
        data = json.loads(ref.read_text(encoding="utf-8"))
    errors = validate_whitelist(data)
    if errors:
        raise ValueError("invalid whitelist:\n- " + "\n- ".join(errors))
    return _to_whitelist(data)


def _model_fits_ram(model: ModelSpec, report: SystemReport) -> bool:
    if report.ram_bytes and model.min_ram_bytes and report.ram_bytes < model.min_ram_bytes:
        return False
    return True


def match_gpu(report: SystemReport, whitelist: Whitelist) -> MatchResult:
    """Match detected hardware against the whitelist.

    VRAM is checked at GPU level; per-model min_vram_bytes is informational
    in v1 (llama.cpp can offload to system RAM). min_ram_bytes is enforced.
    Models with min_lemonade gates are filtered by installed Lemonade version.
    """
    amd_gpus = [g for g in report.gpus if g.vendor == AMD_VENDOR]
    if not amd_gpus:
        return MatchResult(None, None, ["no AMD GPU found via lspci (v1 supports AMD only)"])
    reasons: list[str] = []
    
    # Check installed Lemonade version for min_lemonade gates
    from .lemonade import get_lemonade_version, version_meets_minimum
    lemonade_version = get_lemonade_version()
    
    for gpu in amd_gpus:
        for spec in whitelist.gpus:
            if gpu.pci_id not in spec.pci_ids:
                continue
            if spec.vram_bytes_min and (gpu.vram_bytes or 0) < spec.vram_bytes_min:
                reasons.append(
                    f"{gpu.name} [{gpu.pci_id}]: VRAM {gpu.vram_bytes} below required "
                    f"{spec.vram_bytes_min} bytes"
                )
                continue
            # Filter models by RAM fit and Lemonade version gate.
            # Gate only applies when Lemonade IS installed: on a fresh machine
            # the server install step pulls the latest release, so a gate would
            # be a false negative there.
            fitting = [m for m in spec.models if _model_fits_ram(m, report)]
            
            gated_out: list[str] = []
            version_fitting: list[ModelSpec] = []
            for m in fitting:
                if (
                    m.min_lemonade
                    and lemonade_version is not None
                    and not version_meets_minimum(lemonade_version, m.min_lemonade)
                ):
                    gated_out.append(
                        f"{m.id}: requires Lemonade >= {m.min_lemonade} "
                        f"(installed: {lemonade_version}) - update Lemonade Server first"
                    )
                else:
                    version_fitting.append(m)
            
            if gated_out:
                reasons.extend(gated_out)
            
            if not version_fitting:
                reasons.append(
                    f"{gpu.name} [{gpu.pci_id}]: no whitelisted model fits available RAM "
                    f"({report.ram_bytes} bytes) or Lemonade version ({lemonade_version or 'not installed'})"
                )
                return MatchResult(gpu=spec, model=None, reasons=reasons)
            
            version_fitting.sort(key=lambda m: (not m.default, m.id))
            model = version_fitting[0]
            return MatchResult(
                gpu=spec,
                model=model,
                reasons=reasons + [f"matched {gpu.name} -> {spec.id}, model {model.id}"],
            )
        reasons.append(
            f"GPU {gpu.name} [{gpu.pci_id}] is not in the whitelist "
            f"(v1 covers the RX 9070 XT only)"
        )
    return MatchResult(None, None, reasons)