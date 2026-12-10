#!/usr/bin/env python3
"""Reproducible Phase C.3/C.4/C.6 evaluation harness.

Runs nse_nonlinear_bench across 12 diverse datasets (real source/docs, OS page
metadata, pruned INT8 weights, BF16 tensor bytes, 2D nonlinear block/majority/
step matrices, sparse 1%, low-rank, random incompressible, and high-frequency
bit-0 negative control), then measures external compressor baselines (zstd, lz4,
and 4 KiB independently framed DEFLATE) on the exact same byte sequences.

Strictly separates:
  - Deterministic exact byte / operation counts
  - CPU wall-clock measurements (median of 5 trials)
  - Hypothetical analytical GPU simulation (NOT measured GPU timings)
"""

import json
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path


def deflate_4k_framed_bytes(data: bytes) -> int:
    """4 KiB independent page DEFLATE (level 3) with NSE-equivalent 64B header + 24B/page dir."""
    page_size = 4096
    pages = (len(data) + page_size - 1) // page_size
    total = 64 + pages * 24
    for off in range(0, len(data), page_size):
        chunk = data[off : off + page_size]
        comp = zlib.compress(chunk, level=3)
        total += len(comp) if len(comp) < len(chunk) else len(chunk)
    return total


def run_cli_compressor(cmd: list[str], data: bytes) -> int | None:
    if shutil.which(cmd[0]) is None:
        return None
    proc = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    return len(proc.stdout)


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: phase_c_eval.py <nse_nonlinear_bench> <repo_root> [out_json]", file=sys.stderr)
        return 2

    bench_bin = Path(sys.argv[1]).resolve()
    repo_root = Path(sys.argv[2]).resolve()
    out_json = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None

    with tempfile.TemporaryDirectory() as tmpdir:
        proc = subprocess.run(
            [str(bench_bin), str(repo_root), tmpdir],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        rows = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
        for row in rows:
            raw_path = Path(tmpdir) / f"{row['name']}.bin"
            data = raw_path.read_bytes()
            assert len(data) == row["raw_bytes"]
            row["deflate_4k_bytes"] = deflate_4k_framed_bytes(data)
            row["zstd_stream_bytes"] = run_cli_compressor(["zstd", "-3", "-q", "-c"], data)
            row["lz4_stream_bytes"] = run_cli_compressor(["lz4", "-1", "-q", "-c"], data)

    if out_json is not None:
        out_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    hdr = (
        f"{'Dataset':<24} {'RawB':>7} {'NSE_B':>7} {'Dfl4K':>7} {'Zstd':>7} {'LZ4':>7} "
        f"{'LegW':>8} {'NL_W':>8} {'DictW':>8} {'CPU_D/NL(B1)':>12} {'CPU_D/NL(B16)':>13} {'GPU_SimB1':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        z_s = str(r["zstd_stream_bytes"]) if r["zstd_stream_bytes"] is not None else "n/a"
        l_s = str(r["lz4_stream_bytes"]) if r["lz4_stream_bytes"] is not None else "n/a"
        spd1 = r["cpu_dense_b1_ms"] / max(1e-6, r["cpu_nl_b1_ms"])
        spd16 = r["cpu_dense_b16_ms"] / max(1e-6, r["cpu_nl_b16_ms"])
        print(
            f"{r['name']:<24} {r['raw_bytes']:>7} {r['packed_bytes']:>7} {r['deflate_4k_bytes']:>7} "
            f"{z_s:>7} {l_s:>7} {r['legacy_work_b1']:>8} {r['nl_work_b1']:>8} {r['dict_work_b1']:>8} "
            f"{spd1:>11.2f}x {spd16:>12.2f}x {r['gpu_sim_b1_speedup_overlap']:>8.2f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
