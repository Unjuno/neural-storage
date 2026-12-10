#!/usr/bin/env python3
"""Paired black-box storage benchmark. Counts logical file bytes, not device writes."""
import argparse
import hashlib
import json
import platform
import random
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(exe, delta, *args):
    command = [str(exe), *(["--delta"] if delta else []), *map(str, args)]
    start = time.perf_counter_ns()
    p = subprocess.run(command, capture_output=True, text=True, timeout=180)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    check(p.returncode == 0, f"{command}: {p.returncode}: {p.stderr}")
    return dict(line.split("=", 1) for line in p.stdout.splitlines() if "=" in line), elapsed


def records(path):
    """Independent framing-length parser for complete logs (not a CRC oracle)."""
    data = path.read_bytes()
    check(data[:8] == b"NSEJNL1\n", "bad file magic")
    at, sizes, kinds = 32, [], []
    while at < len(data):
        check(data[at:at+8] == b"NSEBEG1\n", "bad record magic")
        seq, size, _, kind = struct.unpack_from("<QQII", data, at+8)
        end = at + 72 + size
        check(seq == len(sizes)+1 and end <= len(data), "bad record length/sequence")
        check(data[end-32:end-24] == b"NSECOM1\n", "bad footer")
        sizes.append(end-at)
        kinds.append(kind)
        at = end
    check(at == len(data), "trailing bytes")
    return sizes, kinds


def trial(exe, directory, initial, patches, delta):
    directory.mkdir()
    j = directory / "store"
    run(exe, False, "init", j)
    models = [bytearray(raw) for raw in initial]
    handles = []
    for i, raw in enumerate(initial):
        inp = directory / f"object-{i}"
        inp.write_bytes(raw)
        fields, _ = run(exe, delta, "put", j, 7, 1, len(raw), inp)
        handles.append(fields["handle"])
    initial_size = j.stat().st_size
    writes, reads, sizes = [], [], []
    for step, (obj, off, patch) in enumerate(patches):
        f = directory / "patch"
        f.write_bytes(patch)
        before = j.stat().st_size
        fields, elapsed = run(exe, delta, "write", j, 7, handles[obj], off, f)
        check(int(fields["journal_sequence"]) == len(initial)+step+1, "unexpected commit sequence")
        writes.append(elapsed)
        sizes.append(j.stat().st_size-before)
        models[obj][off:off+len(patch)] = patch
        # Each CLI invocation reopens; compare all logical bytes of each object,
        # including untouched objects (independent Python bytearray oracle).
        for i, model in enumerate(models):
            dest = directory / f"read-{step}-{i}"
            _, elapsed = run(exe, False, "read", j, 7, handles[i], 0, len(model), dest)
            reads.append(elapsed)
            check(dest.read_bytes() == model, "byte preservation failed")
    growth = j.stat().st_size-initial_size
    record_sizes, kinds = records(j)
    check(record_sizes[len(initial):] == sizes and growth == sum(sizes), "framing count mismatch")
    return {"initial_B": initial_size, "growth_B": growth, "total_B": j.stat().st_size,
            "record_B": sizes, "delta_updates": kinds[len(initial):].count(2),
            "write_ms_median": statistics.median(writes),
            "write_ms_range": [min(writes), max(writes)],
            "read_ms_median": statistics.median(reads),
            "read_ms_range": [min(reads), max(reads)],
            "verified_reads": len(reads), "commits": len(kinds)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store", type=Path)
    ap.add_argument("repo", type=Path)
    ap.add_argument("--updates", type=int, default=8)
    args = ap.parse_args()
    if not 1 <= args.updates <= 32:
        ap.error("updates must be 1..32")
    exe = args.store.resolve()
    root = args.repo.resolve()
    # Fixed evaluation fixtures, no learned parameter or policy tuning on them.
    rng = random.Random(20261210)
    source = (root/"src/archive.cpp").read_bytes()[:65536]
    docs = (root/"docs/direct-compute.md").read_bytes()[:65536]
    random_data = rng.randbytes(65536)
    ramp = bytes(range(256))*256
    workloads = {"source_docs": [source, docs],
                 "incompressible": [random_data],
                 "structured_ramp": [ramp],
                 "mixed_objects": [ramp, random_data, source]}
    print(json.dumps({"kind":"CPU_CLI_NOT_GPU", "platform":platform.platform(),
                      "cpu":platform.processor(), "clock":"uncontrolled", "batch":1,
                      "seed":20261210, "updates":args.updates}), flush=True)
    with tempfile.TemporaryDirectory(prefix="nse-delta-bench-") as tmp:
        directory = Path(tmp)
        for name, initial in workloads.items():
            model = [bytearray(raw) for raw in initial]
            patches = []
            for step in range(args.updates):
                obj = step % len(model)
                size = len(model[obj])
                # Include a two-byte page-boundary patch, sparse single-byte
                # edits and a full 4 KiB replacement to exercise fallback.
                length = min(size, 4096 if step%4 == 3 else 2 if step%4 == 0 else 1)
                off = min(4095, size-length) if step%4 == 0 else rng.randrange(size-length+1)
                patch = bytes(v^255 for v in model[obj][off:off+length])
                model[obj][off:off+length] = patch
                patches.append((obj, off, patch))
            full = trial(exe, directory/(name+"-full"), initial, patches, False)
            adaptive = trial(exe, directory/(name+"-delta"), initial, patches, True)
            check(all(d <= f for f, d in zip(full["record_B"], adaptive["record_B"])),
                  "adaptive write exceeds full baseline")
            print(json.dumps({"case":name, "input_B":[len(x) for x in initial],
                              "input_sha256":[hashlib.sha256(x).hexdigest() for x in initial],
                              "changed_B":sum(len(p[2]) for p in patches),
                              "full":full, "adaptive":adaptive,
                              "growth_reduction":1-adaptive["growth_B"]/full["growth_B"]}), flush=True)
    print("DELTA_BENCH_PASS")


if __name__ == "__main__":
    main()
