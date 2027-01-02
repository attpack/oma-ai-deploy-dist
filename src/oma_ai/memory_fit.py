"""Memory-fit guard: size the context window to the hardware so the KV cache
never spills out of VRAM into system RAM.

This is the guard behind STATE.md finding #5 — a full-stack OOM when a 65536-token
context outgrew a 30 GB box: the model fit VRAM at t=0, but as the conversation
grew the KV cache spilled to RAM and systemd OOM-killed the whole stack.

Core rule: **model weights + KV cache must fit in available VRAM (after headroom)**
so nothing spills to RAM.

    safe_ctx = (vram_available - model_footprint) * SAFETY_PERCENT / 100
               // kv_bytes_per_token // granularity * granularity

Pure computation only: every function takes explicit values or an injected
``SystemReport``, so the whole module is pytest-able with fake hardware. The real
collectors (``detect_system``) stay behind explicit calls in the CLI. Design:
``docs/memory-fit-guard-spec.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .detect import SystemReport
from .whitelist import ModelSpec

# --- Tunable constants -------------------------------------------------------
# Calibrated against the measured testpc budget (install-compatible-model.sh):
# Qwen3-8B on a 15.9 GiB card -> safe_ctx 40960 (the proven default), with
# 32768/40960 safe and 65536 flagged. Re-validated on real hardware in Phase 3e.
VRAM_HEADROOM_BYTES = 1_610_612_736  # 1.5 GiB reserved for desktop/compositor
RAM_HEADROOM_BYTES = 4_294_967_296  # 4 GiB reserved for gateway/desktop/OS (RAM check, v1.1)
SAFETY_PERCENT = 70  # spend 70% of the leftover VRAM on KV (calibration above)
CTX_GRANULARITY = 2_048  # round ctx down to a multiple of 2048

# KV cache element sizes, in bytes. fp16 is the conservative default (largest
# KV -> lowest safe_ctx); the finding-#5 crash ran q8_0, which is supported.
KV_DTYPE_BYTES = {"fp16": 2, "q8_0": 1, "q4_0": 1, "fp32": 4}
DEFAULT_KV_DTYPE = "fp16"


@dataclass
class MemoryFit:
    """Whether a model+ctx fits a machine, and the arithmetic behind it."""

    fits: bool
    requested_ctx: int
    safe_ctx: int
    vram_available_bytes: int
    model_footprint_bytes: int
    kv_bytes_per_token: int
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "fits": self.fits,
            "requested_ctx": self.requested_ctx,
            "safe_ctx": self.safe_ctx,
            "vram_available_bytes": self.vram_available_bytes,
            "model_footprint_bytes": self.model_footprint_bytes,
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "reasons": list(self.reasons),
        }


def kv_bytes_per_token(
    n_layers: int, n_kv_heads: int, head_dim: int, kv_dtype_bytes: int
) -> int:
    """KV cache bytes per token: 2 (K and V) * layers * kv_heads * head_dim * dtype.

    Returns 0 when any dimension is unknown/non-positive (callers treat that as
    "cannot estimate" rather than dividing by zero). Qwen3-8B fp16:
    2*36*8*128*2 = 147456 bytes = 0.14 MiB/token.
    """
    if n_layers <= 0 or n_kv_heads <= 0 or head_dim <= 0 or kv_dtype_bytes <= 0:
        return 0
    return 2 * n_layers * n_kv_heads * head_dim * kv_dtype_bytes


def safe_ctx_for(
    vram_available_bytes: int,
    model_footprint_bytes: int,
    kv_bytes_per_token: int,
    safety_percent: int = SAFETY_PERCENT,
    granularity: int = CTX_GRANULARITY,
) -> int:
    """Largest ctx whose KV cache fits in the VRAM left over after the model.

    Integer arithmetic throughout (no float drift). Returns 0 when the model
    alone does not fit or KV cannot be estimated (kv_bytes_per_token <= 0).
    """
    if kv_bytes_per_token <= 0:
        return 0
    budget = vram_available_bytes - model_footprint_bytes
    if budget <= 0:
        return 0
    usable = budget * safety_percent // 100
    if granularity <= 0:
        return usable // kv_bytes_per_token
    return usable // kv_bytes_per_token // granularity * granularity


def select_compute_gpu(report: SystemReport):
    """Pick the compute GPU: the one reporting the most VRAM (the discrete card).

    On a hybrid box this skips the iGPU (tiny GTT-reserved VRAM) and lands on the
    dGPU that actually runs the model — the distinction finding #3 got wrong.
    """
    best = None
    for gpu in report.gpus:
        if gpu.vram_bytes is None:
            continue
        if best is None or gpu.vram_bytes > best.vram_bytes:
            best = gpu
    return best


def _gib(b: int) -> str:
    return f"{b / 1024**3:.1f}"


def effective_kv_layers(model: ModelSpec) -> int:
    """Layers whose KV cache grows with context (Path B KV model).

    Uniform-attention models keep KV in every layer, so this is ``n_layers``.
    Hybrid (Gated DeltaNet) and sliding-window models only grow KV in their
    full/global-attention layers; their linear and sliding-window layers hold a
    fixed-size or window-bounded state that is accounted for in
    ``min_vram_bytes`` instead. ``kv_layers == 0`` means unspecified -> fall
    back to ``n_layers`` (uniform assumption), keeping pre-Path-B entries
    backward compatible.
    """
    return model.kv_layers if model.kv_layers > 0 else model.n_layers


def check_fit(
    report: SystemReport,
    model: ModelSpec,
    requested_ctx: int,
    kv_dtype: str = DEFAULT_KV_DTYPE,
) -> MemoryFit:
    """Check whether ``requested_ctx`` fits this machine for ``model``.

    Applies the core VRAM rule (model footprint + KV cache within available VRAM
    after headroom). The model's VRAM footprint is ``model.min_vram_bytes`` (it
    already covers weights + buffers — e.g. 6 GiB for the ~5 GB Qwen3-8B file).
    The secondary RAM-budget check for intentionally-offloaded models is v1.1.
    """
    reasons: list[str] = []
    kv_dtype_bytes = KV_DTYPE_BYTES.get(kv_dtype, 2)
    kv_per_token = kv_bytes_per_token(
        effective_kv_layers(model), model.n_kv_heads, model.head_dim, kv_dtype_bytes
    )
    footprint = model.min_vram_bytes

    gpu = select_compute_gpu(report)
    if gpu is None or gpu.vram_bytes is None:
        return MemoryFit(
            fits=False,
            requested_ctx=requested_ctx,
            safe_ctx=0,
            vram_available_bytes=0,
            model_footprint_bytes=footprint,
            kv_bytes_per_token=kv_per_token,
            reasons=["no GPU with reported VRAM; cannot verify memory fit"],
        )

    vram_available = gpu.vram_bytes - VRAM_HEADROOM_BYTES

    if kv_per_token <= 0:
        return MemoryFit(
            fits=False,
            requested_ctx=requested_ctx,
            safe_ctx=0,
            vram_available_bytes=vram_available,
            model_footprint_bytes=footprint,
            kv_bytes_per_token=0,
            reasons=[
                "model architecture unknown (n_layers/n_kv_heads/head_dim); "
                "cannot estimate the KV cache"
            ],
        )

    if vram_available <= 0:
        return MemoryFit(
            fits=False,
            requested_ctx=requested_ctx,
            safe_ctx=0,
            vram_available_bytes=vram_available,
            model_footprint_bytes=footprint,
            kv_bytes_per_token=kv_per_token,
            reasons=[
                f"VRAM ({_gib(gpu.vram_bytes)} GiB) minus headroom "
                f"({_gib(VRAM_HEADROOM_BYTES)} GiB) leaves nothing usable"
            ],
        )

    if footprint >= vram_available:
        return MemoryFit(
            fits=False,
            requested_ctx=requested_ctx,
            safe_ctx=0,
            vram_available_bytes=vram_available,
            model_footprint_bytes=footprint,
            kv_bytes_per_token=kv_per_token,
            reasons=[
                f"model footprint {_gib(footprint)} GiB >= available VRAM "
                f"{_gib(vram_available)} GiB; the model alone does not fit"
            ],
        )

    safe = safe_ctx_for(vram_available, footprint, kv_per_token)
    fits = requested_ctx <= safe
    if not fits:
        reasons.append(
            f"requested ctx {requested_ctx} exceeds the safe ctx {safe} for this "
            f"machine: model {_gib(footprint)} GiB + KV "
            f"{kv_per_token / 1024**2:.2f} MiB/token must fit {_gib(vram_available)} "
            f"GiB usable VRAM; a larger ctx spills the KV cache to RAM and risks "
            f"an OOM kill"
        )
    return MemoryFit(
        fits=fits,
        requested_ctx=requested_ctx,
        safe_ctx=safe,
        vram_available_bytes=vram_available,
        model_footprint_bytes=footprint,
        kv_bytes_per_token=kv_per_token,
        reasons=reasons,
    )


def apply_ctx_guard(
    report: SystemReport,
    model: ModelSpec,
    requested_ctx: int,
    kv_dtype: str = "fp16",
    override: bool = False,
) -> tuple[int, list[str]]:
    """Apply the memory-fit guard to a ctx for the install path.

    This is the "auto-cap + inform" behaviour from the memory-fit spec: the
    install path should never hand ``lemonade load`` a context window the
    machine cannot hold — that is exactly how the finding-#5 OOM happened.

    Returns ``(effective_ctx, notes)``:

    - **ctx fits** → ``requested_ctx`` unchanged, no notes.
    - **ctx unsafe, no override** → capped to ``fit.safe_ctx``; the notes say
      what was capped, why, and how to force the original value.
    - **ctx unsafe, ``override=True``** → ``requested_ctx`` honoured (the
      caller has decided the user explicitly asked for it), but the notes warn
      it exceeds the safe ctx and may spill / OOM.

    ``effective_ctx == 0`` means no context window is safe (the model alone
    does not fit); the caller should refuse to load rather than pass 0.
    """
    fit = check_fit(report, model, requested_ctx, kv_dtype=kv_dtype)
    if fit.fits:
        return requested_ctx, []

    if override:
        return requested_ctx, [
            f"WARNING override: ctx {requested_ctx} exceeds this machine's safe "
            f"ctx {fit.safe_ctx} — the KV cache may spill to RAM and risk an "
            f"OOM kill (you asked to override the cap)."
        ]

    if fit.safe_ctx <= 0:
        # No safe ctx exists: the model alone does not fit, or headroom leaves
        # nothing usable. Refuse rather than hand lemonade a bogus ctx.
        return 0, [
            *fit.reasons,
            "No safe context window exists for this model on this machine; "
            "refusing to load.",
        ]

    # Approved inform wording (docs/memory-fit-guard-spec.md): what was capped,
    # why, the OOM risk, and how to override. Numbers are computed for this
    # machine / model / ctx.
    needed_gib = (
        fit.model_footprint_bytes + requested_ctx * fit.kv_bytes_per_token
    ) / 1024**3
    return fit.safe_ctx, [
        f"Context capped {requested_ctx} -> {fit.safe_ctx} to fit this machine: "
        f"model ~{_gib(fit.model_footprint_bytes)} GiB + KV "
        f"~{fit.kv_bytes_per_token / 1024**2:.2f} MiB/token must fit "
        f"~{_gib(fit.vram_available_bytes)} GiB usable VRAM; {requested_ctx} "
        f"needs ~{needed_gib:.1f} GiB -> OOM risk. Override with --force-ctx "
        f"(not recommended — a cap prevents crashes)."
    ]


# --- RAM-side budget (finding #5 protection; docs/agent-wiring-spec.md Task B) ---


@dataclass
class RamBudget:
    """Whether a model's RAM footprint + KV cache fits system RAM.

    The finding-#5 lesson: **VRAM-fit does not imply RAM-safe.** For offloaded
    models (weights exceed VRAM) part of the model lives in system RAM, and at
    long contexts the KV cache can spill into RAM as well. This budget requires
    the model's RAM requirement (``min_ram_bytes``) plus the KV cache to fit
    physical RAM (after ``RAM_HEADROOM_BYTES``), paralleling :class:`MemoryFit`
    so the two guards can later be combined (min of the safe ctx's).

    ``safe_ctx`` is the largest context whose KV cache fits RAM after the model's
    RAM footprint; ``fits`` is ``requested_ctx <= safe_ctx``.
    """

    fits: bool
    requested_ctx: int
    safe_ctx: int
    ram_available_bytes: int
    model_ram_bytes: int
    kv_bytes_per_token: int
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "fits": self.fits,
            "requested_ctx": self.requested_ctx,
            "safe_ctx": self.safe_ctx,
            "ram_available_bytes": self.ram_available_bytes,
            "model_ram_bytes": self.model_ram_bytes,
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "reasons": list(self.reasons),
        }


def check_ram_budget(
    report: SystemReport,
    model: ModelSpec,
    requested_ctx: int,
    kv_dtype: str = DEFAULT_KV_DTYPE,
) -> RamBudget:
    """Check whether system RAM can hold the model + KV cache at ``requested_ctx``.

    Complements the VRAM rule in :func:`check_fit`. The VRAM rule sizes ctx so the
    KV cache stays in VRAM; this budget catches what that rule misses —
    intentionally-offloaded models (the 30B), ``--force-ctx`` overrides past the
    VRAM cap, and unified-memory APUs where "VRAM" and RAM are one shared pool.

    Conservative by design: ``min_ram_bytes`` (the model's RAM requirement,
    covering offloaded weights) is a fixed footprint, and the KV cache at
    ``requested_ctx`` must also fit whatever RAM is left. Constants are calibrated
    against real hardware in Phase 4 testing (the finding-#5 soak).
    """
    reasons: list[str] = []
    kv_dtype_bytes = KV_DTYPE_BYTES.get(kv_dtype, 2)
    kv_per_token = kv_bytes_per_token(
        effective_kv_layers(model), model.n_kv_heads, model.head_dim, kv_dtype_bytes
    )

    if not report.ram_bytes:
        return RamBudget(
            fits=True,
            requested_ctx=requested_ctx,
            safe_ctx=0,
            ram_available_bytes=0,
            model_ram_bytes=model.min_ram_bytes,
            kv_bytes_per_token=kv_per_token,
            reasons=["system RAM unknown; cannot verify the RAM budget (assuming OK)"],
        )

    ram_available = report.ram_bytes - RAM_HEADROOM_BYTES
    if ram_available <= 0:
        return RamBudget(
            fits=False,
            requested_ctx=requested_ctx,
            safe_ctx=0,
            ram_available_bytes=ram_available,
            model_ram_bytes=model.min_ram_bytes,
            kv_bytes_per_token=kv_per_token,
            reasons=[
                f"system RAM ({_gib(report.ram_bytes)} GiB) minus headroom "
                f"({_gib(RAM_HEADROOM_BYTES)} GiB) leaves nothing usable"
            ],
        )

    if kv_per_token <= 0:
        return RamBudget(
            fits=False,
            requested_ctx=requested_ctx,
            safe_ctx=0,
            ram_available_bytes=ram_available,
            model_ram_bytes=model.min_ram_bytes,
            kv_bytes_per_token=0,
            reasons=[
                "model architecture unknown (n_layers/n_kv_heads/head_dim); "
                "cannot estimate the KV cache for the RAM budget"
            ],
        )

    # RAM left for the KV cache after the model's fixed RAM footprint.
    safe = safe_ctx_for(ram_available, model.min_ram_bytes, kv_per_token)
    fits = requested_ctx <= safe
    if not fits:
        reasons.append(
            f"RAM budget: model needs ~{_gib(model.min_ram_bytes)} GiB and the KV "
            f"cache at ctx {requested_ctx} must fit what's left of ~"
            f"{_gib(ram_available)} GiB (after {_gib(RAM_HEADROOM_BYTES)} GiB "
            f"headroom); safe RAM ctx ≈ {safe} — a larger ctx spills the KV cache "
            f"to RAM and risks an OOM kill (finding #5)"
        )
    return RamBudget(
        fits=fits,
        requested_ctx=requested_ctx,
        safe_ctx=safe,
        ram_available_bytes=ram_available,
        model_ram_bytes=model.min_ram_bytes,
        kv_bytes_per_token=kv_per_token,
        reasons=reasons,
    )