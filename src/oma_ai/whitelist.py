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
            ):
                value = model.get(key, 0)
                if not isinstance(value, int) or value < 0:
                    errors.append(f"{mw}.{key} must be a non-negative integer")
            if model.get("default") is True:
                n_default += 1
            elif "default" in model and model["default"] is not False:
                errors.append(f"{mw}.default must be a boolean")
        if n_default != 1:
            errors.append(f"{where} must have exactly one default model (found {n_default})")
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
    return Whitelist(version=data["version"], gpus=gpus)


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
    """
    amd_gpus = [g for g in report.gpus if g.vendor == AMD_VENDOR]
    if not amd_gpus:
        return MatchResult(None, None, ["no AMD GPU found via lspci (v1 supports AMD only)"])
    reasons: list[str] = []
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
            fitting = [m for m in spec.models if _model_fits_ram(m, report)]
            fitting.sort(key=lambda m: (not m.default, m.id))
            if not fitting:
                reasons.append(
                    f"{gpu.name} [{gpu.pci_id}]: no whitelisted model fits available RAM "
                    f"({report.ram_bytes} bytes)"
                )
                return MatchResult(gpu=spec, model=None, reasons=reasons)
            model = fitting[0]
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