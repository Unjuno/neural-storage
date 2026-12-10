#!/usr/bin/env python3
"""Reproducible Phase D evaluation harness.

Runs nse_gno_os_bench across 10 diverse workloads (real source/docs, OS page
metadata with CoW updates, pruned INT8 weights, BF16 tensor bytes, sparse 1%,
low-rank, structured affine, random incompressible, and frequent update trace)
and adds external compressor baselines (4 KiB framed DEFLATE, zstd -3, lz4 -1).
"""

import json
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path


def deflate_4k_framed_bytes(data: bytes) -> int:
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
        print("usage: phase_d_eval.py <nse_gno_os_bench> <repo_root> [out_json]", file=sys.stderr)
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
            data = (Path(tmpdir) / f"{row['name']}.bin").read_bytes()
            assert len(data) == row["raw_bytes"]
            row["deflate_4k_bytes"] = deflate_4k_framed_bytes(data)
            row["zstd_stream_bytes"] = run_cli_compressor(["zstd", "-3", "-q", "-c"], data)
            row["lz4_stream_bytes"] = run_cli_compressor(["lz4", "-1", "-q", "-c"], data)

    if out_json is not None:
        out_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    hdr = (
        f"{'Workload':<24} {'RawB':>7} {'ArenaB':>7} {'Dfl4K':>7} {'Zstd':>7} "
        f"{'TLBHit':>7} {'CoW_WA':>7} {'CPU_D/GNO':>9} {'GPU16M_Spd':>10}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        z_s = str(r["zstd_stream_bytes"]) if r["zstd_stream_bytes"] is not None else "n/a"
        spd = r["cpu_dense_ms"] / max(1e-6, r["cpu_gno_sched_ms"])
        print(
            f"{r['name']:<24} {r['raw_bytes']:>7} {r['arena_used_bytes']:>7} {r['deflate_4k_bytes']:>7} "
            f"{z_s:>7} {r['tlb_hit_rate']:>6.1%} {r['cow_write_amp']:>7.4f} {spd:>8.2f}x "
            f"{r['gpu_sim_16m_cvas_async_spd']:>9.2f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
