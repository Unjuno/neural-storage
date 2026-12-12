#!/usr/bin/env python3
"""Reproducible multi-dataset benchmark for GPU-Native Neural Storage (Phase A/B/C/D).

Compares Raw, Zstandard (-3), LZ4, whole-stream DEFLATE, 4 KiB paged DEFLATE,
Row Dictionary, CSR Sparse, NSE (default hybrid multi-codec), and NSE (entropy-enabled)
across held-out evaluation datasets, plus Page-CoW/Dedup, CPU batched GEMM, and
hypothetical GPU GEMM sensitivity simulation.
"""

from __future__ import annotations

import json
import os
import platform
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np


def compress_zstd(data: bytes) -> int:
    proc = subprocess.run(
        ["zstd", "-3", "-c", "-q"],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return len(proc.stdout)


def compress_lz4(data: bytes) -> int:
    proc = subprocess.run(
        ["lz4", "-c", "-q"],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return len(proc.stdout)


def compress_deflate_whole(data: bytes) -> int:
    return len(zlib.compress(data, level=6))


def compress_deflate_paged(data: bytes, page_size: int = 4096) -> int:
    # Includes 16 B per-page index entry (offset, size, crc32, flags) for fair random-access accounting.
    total = 0
    for off in range(0, len(data), page_size):
        page = data[off : off + page_size]
        comp = zlib.compress(page, level=6)
        total += min(len(page), len(comp)) + 16
    return total


def compress_row_dict(data: bytes, rows: int, cols: int) -> int:
    if rows * cols != len(data) or cols == 0:
        return len(data)
    unique: dict[bytes, int] = {}
    for r in range(rows):
        row = data[r * cols : (r + 1) * cols]
        if row not in unique:
            unique[row] = len(unique)
    # Header (16 B) + unique rows + 4 B row index per row
    return 16 + len(unique) * cols + rows * 4


def compress_csr_int8(data: bytes, rows: int, cols: int) -> int:
    if rows * cols != len(data) or cols == 0:
        return len(data)
    arr = np.frombuffer(data, dtype=np.uint8)
    nnz = int(np.count_nonzero(arr))
    # (rows + 1) * 4 B row_ptr + nnz * 4 B col_idx + nnz * 1 B value
    return (rows + 1) * 4 + nnz * 5


def run_nse_eval(eval_bin: Path, path: Path, cols: int) -> dict[str, Any]:
    proc = subprocess.run(
        [str(eval_bin), str(path), str(cols)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    out: dict[str, Any] = {"default": {}, "entropy": {}, "gemm_cpu": []}
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        tag = parts[0]
        kv: dict[str, str] = {}
        for tok in parts[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
        if tag == "DATASET":
            rec = {
                "logical_B": int(kv["logical_B"]),
                "rows": int(kv["rows"]),
                "cols": int(kv["cols"]),
                "stored_B": int(kv["stored_B"]),
                "ratio": float(kv["ratio"]),
                "create_ms": float(kv["create_ms"]),
                "mono_pinned_arena_B": int(kv["mono_pinned_arena_B"]),
                "paged_pinned_arena_B": int(kv["paged_pinned_arena_B"]),
                "dedup_saved_B": int(kv["dedup_saved_B"]),
                "mono_write_ms": float(kv["mono_write_ms"]),
                "paged_write_ms": float(kv["paged_write_ms"]),
            }
            if kv["entropy_opt"] == "0":
                out["default"] = rec
            else:
                out["entropy"] = rec
        elif tag == "GEMM_CPU":
            out["gemm_cpu"].append(
                {
                    "K": int(kv["K"]),
                    "route": kv["route"],
                    "reused": int(kv["reused"]),
                    "cold_ms": float(kv["cold_ms"]),
                    "hot_ms": float(kv["hot_ms"]),
                    "hot_ms_per_col": float(kv["hot_ms_per_col"]),
                }
            )
    return out


def run_gpu_sim(eval_bin: Path) -> list[dict[str, Any]]:
    proc = subprocess.run(
        [str(eval_bin), "--sim", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    rows: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if not parts or parts[0] != "GPU_SIM_HYPOTHETICAL":
            continue
        kv = dict(tok.split("=", 1) for tok in parts[1:] if "=" in tok)
        rows.append(
            {
                "name": kv["name"],
                "bw_GBs": float(kv["bw_GBs"]),
                "K": int(kv["K"]),
                "dense_ns": float(kv["dense_ns"]),
                "expanded_ns": float(kv["expanded_ns"]),
                "page_fused_ns": float(kv["page_fused_ns"]),
                "direct_ns": float(kv["direct_ns"]),
                "dense_B": int(kv["dense_B"]),
                "page_fused_B": int(kv["page_fused_B"]),
                "direct_B": int(kv["direct_B"]),
            }
        )
    return rows


def run_pareto_b5(eval_bin: Path, name: str, path: Path, cols: int) -> list[dict[str, Any]]:
    proc = subprocess.run(
        [str(eval_bin), "--pareto", str(path), str(cols)],
        text=True,
        capture_output=True,
        check=True,
    )
    rows: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if not parts or parts[0] != "PARETO_B5":
            continue
        kv = dict(tok.split("=", 1) for tok in parts[1:] if "=" in tok)
        rows.append(
            {
                "name": name,
                "lambda_permille": int(kv["lambda_permille"]),
                "stored_B": int(kv["stored_B"]),
                "route": kv["route"],
                "K": int(kv["K"]),
                "hot_ms": float(kv["hot_ms"]),
                "hot_ms_per_col": float(kv["hot_ms_per_col"]),
            }
        )
    return rows



def run_page_fused_c5(eval_bin: Path, name: str, path: Path, cols: int) -> dict[str, Any] | None:
    proc = subprocess.run(
        [str(eval_bin), "--page-fused", str(path), str(cols)],
        text=True,
        capture_output=True,
        check=True,
    )
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if not parts or parts[0] != "PAGE_FUSED":
            continue
        kv = dict(tok.split("=", 1) for tok in parts[1:] if "=" in tok)
        return {
            "name": name,
            "stored_B": int(kv["stored_B"]),
            "K": int(kv["K"]),
            "dense_route": kv["dense_route"],
            "dense_wb_B": int(kv["dense_wb_B"]),
            "dense_mat_wb_B": int(kv["dense_mat_wb_B"]),
            "dense_hot_ms": float(kv["dense_hot_ms"]),
            "pf_route": kv["pf_route"],
            "pf_wb_B": int(kv["pf_wb_B"]),
            "pf_mat_wb_B": int(kv["pf_mat_wb_B"]),
            "pf_hot_ms": float(kv["pf_hot_ms"]),
            "single_pass": bool(int(kv.get("single_pass", "0"))),
            "partials_saved_B": int(kv.get("partials_saved_B", "0")),
        }
    return None


def build_eval_datasets(repo_root: Path, tmp_dir: Path) -> list[tuple[str, str, Path, int]]:
    # Evaluation seed strictly distinct from any dev/test seeds.
    rng = np.random.default_rng(20261209)
    specs: list[tuple[str, str, Path, int]] = []

    def save_bin(name: str, category: str, payload: bytes, cols: int) -> None:
        p = tmp_dir / f"{name}.bin"
        p.write_bytes(payload)
        specs.append((name, category, p, cols))

    # 1. Real source code & documentation (held-out files)
    for rel, name in [
        ("src/archive.cpp", "real_cpp_archive"),
        ("docs/direct-compute.md", "real_doc_direct_compute"),
    ]:
        p = repo_root / rel
        if p.exists():
            specs.append((name, "source_doc", p, 0))

    # 2. OS pages / metadata / structured log image (64 KiB = 256x256)
    os_buf = bytearray()
    for page_idx in range(16):
        # 4 KiB page: 64-byte header + 63 structured 64-byte PTE/log records
        page = bytearray()
        page += struct.pack("<QQQQQQQQ", 0x4E534550, page_idx, 0x1000 * page_idx, 1, 0, 0, 0, 0)
        for rec in range(63):
            vaddr = (page_idx << 12) + (rec << 6)
            flags = 0x3 if (rec % 4 != 0) else 0x7
            page += struct.pack("<QQQQQQQQ", vaddr, vaddr + 0x100000, flags, page_idx, rec, 0, 0, 0)
        os_buf += page[:4096]
    save_bin("os_page_metadata_64k", "os_pages_meta", bytes(os_buf), 256)

    # 3. Quantized INT8 Neural Network weights (256x256 = 64 KiB, Laplace concentrated)
    nn_w = np.clip(np.round(rng.laplace(loc=0.0, scale=8.0, size=(256, 256))), -128, 127).astype(np.int8)
    save_bin("nn_weights_int8_64k", "nn_weights_int8", nn_w.tobytes(), 256)

    # 4. FP16 and BF16 smooth tensors (256x128 elements = 64 KiB raw bytes each)
    grid = np.linspace(-2.0, 2.0, 256 * 128, dtype=np.float32)
    fp16_vals = (np.sin(grid * 3.0) * 0.75 + 0.1 * np.cos(grid * 11.0)).astype(np.float16)
    save_bin("tensor_fp16_64k", "tensor_fp16", fp16_vals.tobytes(), 256)
    # BF16: upper 16 bits of IEEE-754 float32
    f32_u32 = (np.sin(grid * 3.0) * 0.75 + 0.1 * np.cos(grid * 11.0)).astype(np.float32).view(np.uint32)
    bf16_u16 = (f32_u32 >> 16).astype(np.uint16)
    save_bin("tensor_bf16_64k", "tensor_bf16", bf16_u16.tobytes(), 256)

    # 5. Sparse (95% zeros), Low-rank (rank 4), Structured ramp, Mixed OS/tensor
    sparse = np.zeros((256, 256), dtype=np.int8)
    mask = rng.random((256, 256)) < 0.05
    sparse[mask] = rng.integers(-64, 65, size=int(mask.sum()), dtype=np.int8)
    save_bin("sparse_95_int8_64k", "sparse", sparse.tobytes(), 256)

    u = rng.integers(-8, 9, size=(256, 4), dtype=np.int16)
    v = rng.integers(-8, 9, size=(4, 256), dtype=np.int16)
    lowrank = np.clip((u @ v) // 2, -128, 127).astype(np.int8)
    save_bin("lowrank_r4_int8_64k", "lowrank", lowrank.tobytes(), 256)

    ramp = (np.arange(256 * 256, dtype=np.uint32) & 0xFF).astype(np.uint8)
    save_bin("structured_ramp_64k", "structured", ramp.tobytes(), 256)

    mixed = ramp.copy()
    mixed[:4096] = rng.integers(0, 256, size=4096, dtype=np.uint8)
    save_bin("mixed_1rand_15ramp_64k", "structured_mixed", mixed.tobytes(), 256)

    # 6. Random / incompressible (64 KiB)
    rand_bytes = rng.integers(0, 256, size=256 * 256, dtype=np.uint8)
    save_bin("random_incompressible_64k", "random", rand_bytes.tobytes(), 256)

    return specs


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    eval_bin = Path(sys.argv[1]) if len(sys.argv) > 1 else repo_root / "build-rel" / "nse_rd_eval"
    out_json = Path(sys.argv[2]) if len(sys.argv) > 2 else repo_root / "docs" / "phase-abc-results.json"

    results: dict[str, Any] = {
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "eval_bin": str(eval_bin),
            "note": "CPU measurements are real; gpu_sim_hypothetical entries are analytical simulations, NOT physical GPU measurements.",
        },
        "datasets": [],
        "pareto_b5_cpu": [],
        "page_fused_cpu": [],
        "gpu_sim_hypothetical": [],
    }

    with tempfile.TemporaryDirectory(prefix="nse_rd_bench_") as td:
        specs = build_eval_datasets(repo_root, Path(td))
        for name, category, path, cols in specs:
            raw = path.read_bytes()
            eff_cols = cols if (cols and len(raw) % cols == 0) else len(raw)
            rows = len(raw) // eff_cols
            nse_res = run_nse_eval(eval_bin, path, cols)
            rec = {
                "name": name,
                "category": category,
                "logical_B": len(raw),
                "rows": rows,
                "cols": eff_cols,
                "sizes_B": {
                    "raw": len(raw),
                    "zstd_3": compress_zstd(raw),
                    "lz4": compress_lz4(raw),
                    "deflate_whole": compress_deflate_whole(raw),
                    "deflate_4k_page": compress_deflate_paged(raw, 4096),
                    "row_dict": compress_row_dict(raw, rows, eff_cols),
                    "csr_int8": compress_csr_int8(raw, rows, eff_cols),
                    "nse_default": nse_res["default"]["stored_B"],
                    "nse_entropy": nse_res["entropy"]["stored_B"],
                },
                "nse_default": nse_res["default"],
                "nse_entropy": nse_res["entropy"],
                "gemm_cpu": nse_res["gemm_cpu"],
            }
            results["datasets"].append(rec)
            s = rec["sizes_B"]
            print(
                f"{name:26s} raw={s['raw']:6d} zstd={s['zstd_3']:6d} lz4={s['lz4']:6d} "
                f"def4k={s['deflate_4k_page']:6d} dict={s['row_dict']:6d} csr={s['csr_int8']:6d} "
                f"nse={s['nse_default']:6d} nse_ent={s['nse_entropy']:6d} "
                f"cow_mono={rec['nse_default']['mono_pinned_arena_B']:6d} "
                f"cow_paged={rec['nse_default']['paged_pinned_arena_B']:6d} "
                f"dedup_saved={rec['nse_default']['dedup_saved_B']:6d}"
            )
            if name in {"os_page_metadata_64k", "tensor_fp16_64k", "tensor_bf16_64k", "sparse_95_int8_64k", "nn_weights_int8_64k"}:
                prows = run_pareto_b5(eval_bin, name, path, cols)
                results["pareto_b5_cpu"].extend(prows)
                summary = " | ".join(
                    f"lam={r['lambda_permille']}: {r['stored_B']}B/{r['route']}/{r['hot_ms']:.3f}ms"
                    for r in prows
                )
                print(f"  [PARETO_B5] {name}: {summary}")
            if name in {"tensor_fp16_64k", "tensor_bf16_64k", "nn_weights_int8_64k", "os_page_metadata_64k", "sparse_95_int8_64k"}:
                pf = run_page_fused_c5(eval_bin, name, path, cols)
                if pf:
                    results["page_fused_cpu"].append(pf)
                    print(
                        f"  [PAGE_FUSED] {name}: {pf['dense_route']} mat_wb={pf['dense_mat_wb_B']}B/{pf['dense_hot_ms']:.3f}ms "
                        f"-> {pf['pf_route']} mat_wb={pf['pf_mat_wb_B']}B/{pf['pf_hot_ms']:.3f}ms"
                    )

    results["gpu_sim_hypothetical"] = run_gpu_sim(eval_bin)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} ({len(results['datasets'])} datasets, {len(results['gpu_sim_hypothetical'])} GPU sim rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
