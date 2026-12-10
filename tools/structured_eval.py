#!/usr/bin/env python3
"""
Reproducible multi-codec storage & direct-GEMM evaluation harness for NSE Phase B/C/D.
Compares Raw, zstd, lz4, DEFLATE (whole-file & 4 KiB CRC-framed), NSE v5 (pack-index),
SparseCSR (flat ABI + dual CRC), and ExactLowRank + SparseResidual (flat ABI + dual CRC)
across separate Train and Held-Out Test datasets.
"""
import json
import os
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path


def compress_zstd(path: Path) -> int:
    res = subprocess.run(["zstd", "-3", "-c", str(path)], check=True, capture_output=True)
    return len(res.stdout)


def compress_lz4(path: Path) -> int:
    res = subprocess.run(["lz4", "-1", "-c", str(path)], check=True, capture_output=True)
    return len(res.stdout)


def compress_zlib_whole(data: bytes) -> int:
    return len(zlib.compress(data, level=6))


def compress_zlib_4k_framed(data: bytes) -> int:
    # 16-byte header + per-4KiB-page (4B stored len + 4B CRC32 + min(raw, deflate))
    total = 16
    for off in range(0, len(data), 4096):
        page = data[off:off + 4096]
        c = zlib.compress(page, level=6)
        total += 8 + min(len(page), len(c))
    return total


def compress_nse_v5(nse_bin: Path, src_path: Path, tmp_dir: Path) -> int:
    out_path = tmp_dir / (src_path.stem + ".nse")
    if out_path.exists():
        out_path.unlink()
    subprocess.run([str(nse_bin), "pack-index", str(src_path), str(out_path), "4", "8"],
                   check=True, capture_output=True)
    return out_path.stat().st_size


def gpu_sensitivity_sweep():
    """Analytical hypothetical GPU GEMM sweep (explicitly NOT physical GPU measurement)."""
    sweep = []
    # Representative 4% sparse and rank-4 + 2% outlier workloads scaled across M=N in {256, 1024, 4096}
    for dim in [256, 1024, 4096]:
        raw_b = dim * dim
        sp_nnz = int(raw_b * 0.04)
        sp_b = 64 + 4 * (dim + 1) + 3 * sp_nnz
        lr_rank = 4
        lr_res_nnz = int(raw_b * 0.02)
        lr_b = 64 + (dim * lr_rank * 2) + (dim * lr_rank * 1) + 4 * (dim + 1) + 4 * lr_res_nnz
        for bw in [250.0, 1000.0, 3000.0]:
            for k in [1, 16, 64]:
                sm_slots = 128
                eff_mac = (512.0 if k >= 8 else 64.0) * sm_slots
                scalar_mac = 64.0 * sm_slots
                x_b = dim * k
                y_b = dim * k * 8
                x_hbm = x_b * (1.0 + 0.25 * max(0.0, dim / 64.0 - 1.0))

                dense_hbm = raw_b + x_hbm + y_b
                dense_ns = 3000.0 + max((raw_b * k) / eff_mac, dense_hbm / bw)

                sp_hbm = sp_b + x_hbm + y_b
                sp_ns = 3000.0 + max((sp_nnz * k * 2.5) / scalar_mac, sp_hbm / bw)

                z_b = lr_rank * k * 8
                lr_hbm = lr_b + x_b + 2 * z_b + y_b + (x_b + 2 * y_b)
                lr_comp = ((2 * dim * lr_rank * k) / eff_mac) + ((lr_res_nnz * k * 2.5) / scalar_mac)
                lr_unfused_ns = 9000.0 + max(lr_comp, lr_hbm / bw)
                lr_fused_ns = 3000.0 + max(lr_comp, lr_hbm / bw)

                sweep.append({
                    "dim": dim,
                    "raw_bytes": raw_b,
                    "hbm_bw_GBs": bw,
                    "batch_K": k,
                    "hyp_dense_ns": round(dense_ns, 2),
                    "hyp_sparse_4pct_ns": round(sp_ns, 2),
                    "hyp_lowrank_r4_out2_unfused_ns": round(lr_unfused_ns, 2),
                    "hyp_lowrank_r4_out2_fused_ns": round(lr_fused_ns, 2),
                    "speedup_sparse_vs_dense": round(dense_ns / sp_ns, 3),
                    "speedup_lr_unfused_vs_dense": round(dense_ns / lr_unfused_ns, 3),
                    "speedup_lr_fused_vs_dense": round(dense_ns / lr_fused_ns, 3),
                })
    return sweep


def main():
    if len(sys.argv) < 4:
        print("Usage: structured_eval.py BUILD_DIR SOURCE_ROOT OUT_JSON", file=sys.stderr)
        sys.exit(1)
    build_dir = Path(sys.argv[1]).resolve()
    src_root = Path(sys.argv[2]).resolve()
    out_json = Path(sys.argv[3]).resolve()

    bench_bin = build_dir / "nse_structured_bench"
    nse_bin = build_dir / "nse"

    with tempfile.TemporaryDirectory(prefix="nse-eval-") as td:
        td_path = Path(td)
        dump_dir = td_path / "bins"
        proc = subprocess.run([str(bench_bin), str(src_root), str(dump_dir)],
                              check=True, capture_output=True, text=True)
        rows = []
        for line in proc.stdout.strip().splitlines():
            rec = json.loads(line)
            bin_path = dump_dir / (rec["name"] + ".bin")
            raw = bin_path.read_bytes()
            rec["zstd_bytes"] = compress_zstd(bin_path)
            rec["lz4_bytes"] = compress_lz4(bin_path)
            rec["zlib_whole_bytes"] = compress_zlib_whole(raw)
            rec["zlib_4k_framed_bytes"] = compress_zlib_4k_framed(raw)
            rec["nse_v5_bytes"] = compress_nse_v5(nse_bin, bin_path, td_path)
            candidates = [rec["raw_bytes"], rec["sparse_bytes"], rec["nse_v5_bytes"]]
            if rec["lowrank_ok"] and rec["lowrank_bytes"] > 0:
                candidates.append(rec["lowrank_bytes"])
            if rec.get("byte_plane_ok") and rec.get("byte_plane_bytes", 0) > 0:
                candidates.append(rec["byte_plane_bytes"])
            rec["nse_best_lossless_bytes"] = min(candidates)
            rec["cpu_speedup_k16"] = round(rec["cpu_dense_k16_ms"] / max(1e-9, rec["cpu_auto_k16_ms"]), 3)
            rec["mac_reduction_k16"] = round(rec["dense_macs_k16"] / max(1, rec["effective_macs_k16"]), 3)
            rows.append(rec)

    report = {
        "disclaimer": "CPU wall times are measured on x86_64 CPU. All hyp_gpu_* fields are hypothetical analytical simulations, NOT physical GPU measurements.",
        "results": rows,
        "hypothetical_gpu_sensitivity_sweep": gpu_sensitivity_sweep(),
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n")

    # Print concise summary table
    print(f"{'Split':5} {'Name':24} {'Raw':>6} {'zstd':>6} {'z4K':>6} {'v5':>6} {'SpCSR':>6} {'LowRk':>6} {'BPln':>6} {'Route':13} {'MACx':>6} {'CPU16x':>6}")
    for r in rows:
        lr_s = str(r["lowrank_bytes"]) if r["lowrank_ok"] else "-"
        bp_s = str(r["byte_plane_bytes"]) if r.get("byte_plane_ok") else "-"
        print(f"{r['split']:5} {r['name']:24} {r['raw_bytes']:6d} {r['zstd_bytes']:6d} "
              f"{r['zlib_4k_framed_bytes']:6d} {r['nse_v5_bytes']:6d} {r['sparse_bytes']:6d} {lr_s:>6} {bp_s:>6} "
              f"{r['selected_route']:13} {r['mac_reduction_k16']:6.1f} {r['cpu_speedup_k16']:6.2f}")


if __name__ == "__main__":
    main()
