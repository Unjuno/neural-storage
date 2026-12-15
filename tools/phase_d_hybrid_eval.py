#!/usr/bin/env python3
"""Reproducible Phase B/C/D Hybrid CVAS evaluation harness.

Compares PR #9 baseline CVAS against Hybrid Multi-Codec CVAS (Neural + BlockLz +
BytePlaneLz + SparsePage + ExactLowRankPage) and external baselines (Dfl4K, zstd -3, lz4 -1)
across all 12 workloads, including CPU Batched GEMM (K=1, K=8) and hypothetical 16 MiB GPU sim.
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
        print("usage: phase_d_hybrid_eval.py <nse_gno_hybrid_bench> <repo_root> [out_json]", file=sys.stderr)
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
        all_rows = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
        rows = [r for r in all_rows if "kind" not in r]
        dedup_rows = [r for r in all_rows if r.get("kind") == "multi_asid_dedup"]
        prep_rows = [r for r in all_rows if r.get("kind") == "prepared_input_reuse"]
        for row in rows:
            data = (Path(tmpdir) / f"{row['name']}.bin").read_bytes()
            assert len(data) == row["raw_bytes"]
            row["deflate_4k_bytes"] = deflate_4k_framed_bytes(data)
            row["zstd_stream_bytes"] = run_cli_compressor(["zstd", "-3", "-q", "-c"], data)
            row["lz4_stream_bytes"] = run_cli_compressor(["lz4", "-1", "-q", "-c"], data)

    if out_json is not None:
        out_json.write_text(json.dumps(all_rows, indent=2) + "\n", encoding="utf-8")

    hdr = (
        f"{'Workload':<24} {'RawB':>7} {'PR9_B':>7} {'HybB':>7} {'Dfl4K':>7} {'Zstd':>7} "
        f"{'Codec':<13} {'CPU_K1':>7} {'CPU_K8':>7} {'GPU16M':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        z_s = str(r["zstd_stream_bytes"]) if r["zstd_stream_bytes"] is not None else "n/a"
        print(
            f"{r['name']:<24} {r['raw_bytes']:>7} {r['pr9_arena_bytes']:>7} {r['hybrid_total_bytes']:>7} "
            f"{r['deflate_4k_bytes']:>7} {z_s:>7} {r['dominant_codec']:<13} "
            f"{r['cpu_k1_speedup']:>6.2f}x {r['cpu_k8_speedup']:>6.2f}x {r['gpu_sim_16m_spd']:>7.2f}x"
        )
    if dedup_rows:
        print()
        dhdr = f"{'Multi-ASID Dedup (4T+2CoW)':<28} {'Raw4x':>8} {'NoDedup':>8} {'Dedup':>8} {'DedupR':>7} {'vsRaw':>7}"
        print(dhdr)
        print("-" * len(dhdr))
        for r in dedup_rows:
            print(
                f"{r['name']:<28} {r['total_raw_bytes']:>8} {r['arena_no_dedup_cow_bytes']:>8} "
                f"{r['arena_dedup_cow_bytes']:>8} {r['dedup_ratio_after_cow']:>6.2f}x {r['effective_vs_raw_ratio']:>6.2f}x"
            )
    if prep_rows:
        print()
        phdr = f"{'PreparedGemmInput (8 proj)':<28} {'K':>3} {'Unprep_ms':>10} {'Prep_ms':>10} {'Speedup':>8}"
        print(phdr)
        print("-" * len(phdr))
        for r in prep_rows:
            print(
                f"{r['name']:<28} {r['K']:>3} {r['unprepared_8proj_ms']:>10.4f} "
                f"{r['prepared_8proj_ms']:>10.4f} {r['reuse_speedup']:>7.2f}x"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
