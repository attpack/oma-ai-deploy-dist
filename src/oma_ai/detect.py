"""Hardware detection: GPU, VRAM, RAM, OS. Read-only, no side effects.

Parsing helpers are pure functions so tests can feed them recorded output;
collectors touch the real system only when called explicitly.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field

AMD_VENDOR = "1002"

_SLOT_RE = re.compile(
    r"^(?P<slot>(?:[0-9a-fA-F]{4}:)?[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])\s+(?P<desc>.*)$"
)
_PCI_ID_RE = re.compile(r"\[(?P<vendor>[0-9a-fA-F]{4}):(?P<device>[0-9a-fA-F]{4})\]")
_GPU_CLASS_HINTS = ("VGA", "Display", "3D controller")


@dataclass
class GpuInfo:
    slot: str | None = None
    name: str = ""
    vendor: str = ""
    device: str = ""
    vram_bytes: int | None = None

    @property
    def pci_id(self) -> str:
        if self.vendor and self.device:
            return f"{self.vendor}:{self.device}"
        return ""


@dataclass
class SystemReport:
    os_id: str = ""
    os_pretty: str = ""
    ram_bytes: int | None = None
    gpus: list[GpuInfo] = field(default_factory=list)
    kfd_available: bool = False

    def to_dict(self) -> dict:
        return {
            "os_id": self.os_id,
            "os_pretty": self.os_pretty,
            "ram_bytes": self.ram_bytes,
            "kfd_available": self.kfd_available,
            "gpus": [
                {
                    "slot": g.slot,
                    "name": g.name,
                    "pci_id": g.pci_id,
                    "vram_bytes": g.vram_bytes,
                }
                for g in self.gpus
            ],
        }


def parse_lspci(text: str) -> list[GpuInfo]:
    """Parse `lspci -nn` output; keep display/3D controllers with a PCI id."""
    gpus: list[GpuInfo] = []
    for line in text.strip().splitlines():
        m = _SLOT_RE.match(line.strip())
        if not m:
            continue
        desc = m.group("desc")
        if not any(hint in desc for hint in _GPU_CLASS_HINTS):
            continue
        pm = _PCI_ID_RE.search(desc)
        if not pm:
            continue
        name = re.sub(
            r"\s*\[[0-9a-fA-F]{4}:[0-9a-fA-F]{4}\]\s*(\(rev [0-9a-fA-F]+\))?\s*$",
            "",
            desc,
        ).strip()
        gpus.append(
            GpuInfo(
                slot=m.group("slot"),
                name=name or desc.strip(),
                vendor=pm.group("vendor").lower(),
                device=pm.group("device").lower(),
            )
        )
    return gpus


def read_vram_for_slot(slot: str, sysfs_drm: str = "/sys/class/drm") -> int | None:
    """Read mem_info_vram_total for the drm card bound to a PCI slot."""
    if not slot:
        return None
    try:
        cards = glob.glob(os.path.join(sysfs_drm, "card[0-9]*"))
    except OSError:
        return None
    for card in sorted(cards):
        base = os.path.basename(card)
        if "-" in base:  # connector entries like card1-DP-1
            continue
        dev = os.path.join(card, "device")
        try:
            real = os.path.realpath(dev)
        except OSError:
            continue
        if not real.endswith(slot):
            continue
        try:
            with open(os.path.join(dev, "mem_info_vram_total")) as fh:
                return int(fh.read().strip())
        except (OSError, ValueError):
            return None
    return None


def read_meminfo_total(path: str = "/proc/meminfo") -> int | None:
    """Return MemTotal from /proc/meminfo in bytes."""
    try:
        with open(path) as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def read_os_release(path: str = "/etc/os-release") -> tuple[str, str]:
    """Return (ID, PRETTY_NAME) from an os-release file."""
    data: dict[str, str] = {}
    try:
        with open(path) as fh:
            for line in fh:
                if "=" in line:
                    key, _, value = line.partition("=")
                    data[key.strip()] = value.strip().strip('"')
    except OSError:
        pass
    return data.get("ID", ""), data.get("PRETTY_NAME", "")


def detect_system() -> SystemReport:
    """Collect a full hardware report from the live system (read-only)."""
    os_id, os_pretty = read_os_release()
    ram = read_meminfo_total()
    kfd = os.path.exists("/dev/kfd")
    gpus: list[GpuInfo] = []
    if shutil.which("lspci"):
        try:
            proc = subprocess.run(
                ["lspci", "-nn"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            gpus = parse_lspci(proc.stdout)
        except (subprocess.SubprocessError, OSError):
            gpus = []
    for gpu in gpus:
        if gpu.vendor == AMD_VENDOR:
            gpu.vram_bytes = read_vram_for_slot(gpu.slot or "")
    return SystemReport(
        os_id=os_id,
        os_pretty=os_pretty,
        ram_bytes=ram,
        gpus=gpus,
        kfd_available=kfd,
    )