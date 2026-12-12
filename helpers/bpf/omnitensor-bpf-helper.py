#!/usr/bin/python3
"""Privileged eBPF helper: load the probes, export aggregates, hold nothing else.

Runs as a *system* unit with CAP_BPF and CAP_PERFMON because the OmniTensor
service cannot: it is an unprivileged user unit, and on a host with
``kernel.unprivileged_bpf_disabled=2`` there is no unprivileged load path.

The privilege split is the whole point, so this process is deliberately small.
It loads a pre-built CO-RE object, reads two histogram maps, and serves them as
JSON on a unix socket.  It never reads a pid, a comm, or a path out of the
kernel, because the maps do not contain any — the aggregation happens in BPF,
which is what makes the exported data safe for an unprivileged reader.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

AGGREGATE_VERSION = 1
BPFTOOL = "/usr/sbin/bpftool"
DEFAULT_OBJECT = "/usr/lib/omnitensor/bpf/runq_latency.bpf.o"
DEFAULT_PIN_DIR = "/sys/fs/bpf/omnitensor"
DEFAULT_SOCKET = "/run/omnitensor/bpf-aggregate.sock"
HISTOGRAMS = (("runq_latency_us", "us"), ("block_latency_us", "us"))
MAX_SLOTS = 27
# Every bpftool call is bounded. This helper serves one connection at a time
# and reads the maps per request, so a bpftool that never returns wedges the
# privileged process permanently: later collectors then block in the listen
# backlog with no error, and `Restart=on-failure` cannot recover a process that
# is hung rather than dead.
BPFTOOL_TIMEOUT_SECONDS = 10.0
LOAD_TIMEOUT_SECONDS = 30.0
BPF_OBJECT_NAME_MAX = 15
REQUIRED_MAPS = {
    "runq_latency_us": ("array", MAX_SLOTS),
    "block_latency_us": ("array", MAX_SLOTS),
    "wakeup_at": ("hash", 10_240),
}
REQUIRED_LINKS = ("on_wakeup", "on_switch", "on_block_complete")


def verify_pins(pin_dir: Path) -> None:
    """Require every map and attached link produced by the CO-RE object."""
    if not pin_dir.is_dir():
        raise OSError(f"BPF pin directory is absent: {pin_dir}")
    for name, (expected_type, expected_entries) in REQUIRED_MAPS.items():
        result = subprocess.run(
            [BPFTOOL, "map", "show", "pinned", str(pin_dir / name), "-j"],
            check=True,
            capture_output=True,
            text=True,
            timeout=BPFTOOL_TIMEOUT_SECONDS,
        )
        document = json.loads(result.stdout)
        if isinstance(document, list) and len(document) == 1:
            document = document[0]
        # libbpf pins maps under their full ELF names, while BPF_MAP_CREATE
        # truncates the kernel-visible name to BPF_OBJ_NAME_LEN - 1 bytes.
        if not isinstance(document, dict) or (
            document.get("name"),
            document.get("type"),
            document.get("max_entries"),
        ) != (name[:BPF_OBJECT_NAME_MAX], expected_type, expected_entries):
            raise ValueError(f"BPF map layout is invalid: {name}")
    for name in REQUIRED_LINKS:
        subprocess.run(
            [BPFTOOL, "link", "show", "pinned", str(pin_dir / name)],
            check=True,
            capture_output=True,
            timeout=BPFTOOL_TIMEOUT_SECONDS,
        )


def load_probes(object_path: Path, pin_dir: Path) -> None:
    """Auto-attach and pin every probe; a partial prior load fails closed."""
    if pin_dir.exists():
        verify_pins(pin_dir)
        return
    subprocess.run(
        [
            BPFTOOL,
            "prog",
            "loadall",
            str(object_path),
            str(pin_dir),
            "pinmaps",
            str(pin_dir),
            "autoattach",
        ],
        check=True,
        capture_output=True,
        timeout=LOAD_TIMEOUT_SECONDS,
    )
    verify_pins(pin_dir)


def read_histogram(pin_dir: Path, name: str) -> list[int]:
    """One map's bucket counts, in slot order."""
    result = subprocess.run(
        [BPFTOOL, "map", "dump", "pinned", str(pin_dir / name), "-j"],
        check=True,
        capture_output=True,
        text=True,
        timeout=BPFTOOL_TIMEOUT_SECONDS,
    )
    buckets: dict[int, int] = {}
    for entry in json.loads(result.stdout):
        key = _packed(entry.get("key", []))
        buckets[key] = _packed(entry.get("value", []))
    return [buckets.get(slot, 0) for slot in range(MAX_SLOTS)]


def _packed(words: list) -> int:
    value = 0
    for index, byte in enumerate(words):
        value |= int(byte, 16) << (8 * index) if isinstance(byte, str) else byte << (8 * index)
    return value


def aggregate(pin_dir: Path) -> dict:
    return {
        "version": AGGREGATE_VERSION,
        "collectedAtMs": int(time.time() * 1000),
        "histograms": [
            {"name": name, "unit": unit, "buckets": read_histogram(pin_dir, name)}
            for name, unit in HISTOGRAMS
        ],
        "counters": [],
    }


def activated_listener():
    """Take ownership of the one Unix stream listener passed by systemd."""
    if (os.environ.pop("LISTEN_PID", ""), os.environ.pop("LISTEN_FDS", "")) != (
        str(os.getpid()),
        "1",
    ):
        raise ValueError("one systemd listening socket is required")
    server = socket.socket(fileno=3)
    try:
        if (
            server.family != socket.AF_UNIX
            or server.type != socket.SOCK_STREAM
            or server.getsockname() != DEFAULT_SOCKET
            or not server.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
        ):
            raise ValueError("unexpected systemd socket")
        server.set_inheritable(False)
        return server
    except BaseException:
        server.close()
        raise


def serve(server, pin_dir: Path) -> None:
    while True:
        connection, _ = server.accept()
        with connection:
            connection.settimeout(2.0)
            try:
                payload = aggregate(pin_dir)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
                payload = {"version": AGGREGATE_VERSION, "error": "aggregate unavailable"}
            try:
                connection.sendall(json.dumps(payload, separators=(",", ":")).encode() + b"\n")
            except (TimeoutError, BrokenPipeError, ConnectionResetError):
                continue


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-once", action="store_true")
    arguments = parser.parse_args(argv)

    # This process owns CAP_BPF and CAP_PERFMON. Its installed object, bpffs
    # namespace, and socket are therefore policy, not command-line inputs.
    # Tests inject temporary constants before calling main; production callers
    # can only select the read-only one-shot output mode.
    pin_dir = Path(DEFAULT_PIN_DIR)
    try:
        load_probes(Path(DEFAULT_OBJECT), pin_dir)
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        OSError,
        ValueError,
    ) as error:
        # Fail loudly: a helper that runs without its probes would serve empty
        # histograms, which a reader cannot tell from an idle kernel.
        print(f"could not load BPF probes: {error}", file=sys.stderr)
        return 1
    if arguments.print_once:
        print(json.dumps(aggregate(pin_dir), indent=1))
        return 0
    try:
        with activated_listener() as server:
            serve(server, pin_dir)
    except (OSError, ValueError) as error:
        print(f"could not serve BPF aggregates: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
