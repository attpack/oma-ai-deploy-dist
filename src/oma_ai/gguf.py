"""Minimal stdlib GGUF header reader.

Reads just enough of a ``.gguf`` file's metadata to estimate the KV-cache cost:
architecture, layer count, KV-head count, head dimension, and file size. No
third-party dependencies — the header is a simple binary format (verified
empirically against a real Qwen3-4B GGUF, not guessed).

Layout (v2/v3), little-endian throughout::

    magic        4s   b"GGUF"
    version      I    2 or 3
    tensor_count Q    (v2+)
    kv_count     Q    (v2+)
    <kv_count metadata key/value pairs, each:>
        key          Q-prefixed string (uint64 length + bytes)
        value_type   I    (see _TYPES)
        value        depends on type

The keys this reader needs (``<arch>.block_count``, ``<arch>.attention.
head_count_kv``, etc.) all appear before the large tokenizer vocabulary array,
so parsing stops as soon as they are found. Design: docs/memory-fit-guard-spec.md.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass

GGUF_MAGIC = b"GGUF"

# GGUF value-type enum (ggml.h / gguf spec).
_T_STRING = 8
_T_ARRAY = 9

# Arrays larger than this are skipped rather than materialised: the tokenizer
# vocabulary can hold >200k strings, and we only need small architecture arrays.
_MAX_ARRAY_READ = 1 << 16


class GGUFError(Exception):
    """Raised when a file is not a readable GGUF or lacks the keys we need."""


@dataclass
class GGUFInfo:
    """The architecture + size facts the memory-fit guard needs from a GGUF."""

    path: str
    version: int
    architecture: str  # general.architecture, e.g. "qwen3"
    name: str  # general.name
    n_layers: int  # <arch>.block_count
    n_kv_heads: int  # <arch>.attention.head_count_kv (falls back to head_count)
    head_dim: int  # <arch>.attention.key_length (falls back to embd_len / n_heads)
    n_heads: int  # <arch>.attention.head_count
    embedding_length: int  # <arch>.embedding_length
    file_size_bytes: int


def _read_string(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def _skip_value(f, t: int) -> None:
    """Advance past a value of type ``t`` without storing it."""
    if t in (0, 1):
        f.read(1)
    elif t in (2, 3):
        f.read(2)
    elif t in (4, 5, 6):
        f.read(4)
    elif t == 7:  # bool is a single byte, not a uint32
        f.read(1)
    elif t == _T_STRING:
        (n,) = struct.unpack("<Q", f.read(8))
        f.seek(n, 1)
    elif t in (10, 11, 12):
        f.read(8)
    elif t == _T_ARRAY:
        (et,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            _skip_value(f, et)
    else:
        raise GGUFError(f"unknown GGUF value type {t}")


def _read_value(f, t: int):
    """Read a value; arrays are returned as lists (capped at _MAX_ARRAY_READ)."""
    if t in (0, 1):
        return struct.unpack("<b" if t == 1 else "<B", f.read(1))[0]
    if t in (2, 3):
        return struct.unpack("<h" if t == 3 else "<H", f.read(2))[0]
    if t == 4:
        return struct.unpack("<I", f.read(4))[0]
    if t == 5:
        return struct.unpack("<i", f.read(4))[0]
    if t == 6:
        return struct.unpack("<f", f.read(4))[0]
    if t == 7:  # bool is a single byte, not a uint32
        return bool(f.read(1)[0])
    if t == _T_STRING:
        return _read_string(f)
    if t == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if t == 11:
        return struct.unpack("<q", f.read(8))[0]
    if t == 12:
        return struct.unpack("<d", f.read(8))[0]
    if t == _T_ARRAY:
        (et,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        if n > _MAX_ARRAY_READ:
            for _ in range(n):  # too large to hold (e.g. the vocab); skip it
                _skip_value(f, et)
            return None
        return [_read_value(f, et) for _ in range(n)]
    raise GGUFError(f"unknown GGUF value type {t}")


def read_gguf_info(path: str) -> GGUFInfo:
    """Parse a GGUF header and return the architecture + size facts.

    Raises :class:`GGUFError` if the file is not a GGUF, or is missing the
    architecture keys needed to estimate the KV cache.
    """
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        if f.read(4) != GGUF_MAGIC:
            raise GGUFError(f"{path}: not a GGUF file (bad magic)")
        (version,) = struct.unpack("<I", f.read(4))
        if version < 2:
            raise GGUFError(f"{path}: GGUF version {version} not supported (need 2 or 3)")
        struct.unpack("<Q", f.read(8))  # tensor_count (unused)
        (kv_count,) = struct.unpack("<Q", f.read(8))

        meta: dict = {}
        arch: str | None = None
        needed: set[str] = set()
        for _ in range(kv_count):
            key = _read_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            value = _read_value(f, vtype)
            if value is not None:  # scalars/strings/arrays stored; oversized arrays skipped
                meta[key] = value
            if key == "general.architecture" and isinstance(value, str):
                arch = value
                needed = {
                    f"{arch}.block_count",
                    f"{arch}.attention.head_count",
                    f"{arch}.attention.head_count_kv",
                    f"{arch}.attention.key_length",
                    f"{arch}.embedding_length",
                }
            if needed and needed.issubset(meta):
                break  # have everything; skip the (large) tokenizer vocab

        def need(key: str):
            if key not in meta:
                raise GGUFError(f"{path}: missing metadata key {key!r}")
            return meta[key]

        def scalar(v):
            # head_count/head_count_kv may be per-layer arrays (e.g. Inkling's
            # loop architecture); reduce to the max so the KV estimate stays
            # conservative and never understates the cache.
            if isinstance(v, list):
                return max(v) if v else 0
            return v

        n_heads = scalar(need(f"{arch}.attention.head_count"))
        n_kv_heads = scalar(meta.get(f"{arch}.attention.head_count_kv", n_heads))
        embedding_length = need(f"{arch}.embedding_length")
        head_dim = meta.get(f"{arch}.attention.key_length") or (
            embedding_length // n_heads if n_heads else 0
        )
        return GGUFInfo(
            path=path,
            version=version,
            architecture=arch,
            name=meta.get("general.name", ""),
            n_layers=need(f"{arch}.block_count"),
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            n_heads=n_heads,
            embedding_length=embedding_length,
            file_size_bytes=file_size,
        )