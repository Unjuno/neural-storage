#!/usr/bin/env python3
"""
H7c / H8a / H9b / H10b / H11b / H12b / H13b: Multi-Profile Hypothetical GPU Roofline & Sensitivity Evaluator.

IMPORTANT: ALL NUMBERS PRODUCED BY THIS SCRIPT ARE HYPOTHETICAL_GPU_SIMULATION
ANALYTICAL ESTIMATES. They are NOT physical GPU hardware measurements.

Models hypothetical GPU INT8 GEMM performance for all Neural Storage Engine
structured routes (SparseCSR, ExactLowRank [2-kernel], ExactLowRank_Fused1K
[1-kernel SMEM-Z], ExactLowRank_Fused1K_Persistent [1-kernel Persistent-CTA
SMEM-Z reuse], BytePlane, Direct, Dictionary, Dense) across 3 hardware
profiles, 3 matrix sizes, 5 batch widths, and a 3-dimensional sensitivity sweep
(launch overhead, sparse bandwidth efficiency, and batch width K) to identify
honest Pareto frontiers, crossover points, and 2-kernel vs 1-kernel vs
persistent-CTA fusion trade-offs.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

SIMULATION_LABEL = "HYPOTHETICAL_GPU_SIMULATION"

ROUTES = [
    "SparseCSR",
    "SparseCSR_Fused1K",
    "ExactLowRank",
    "ExactLowRank_Fused1K",
    "ExactLowRank_Fused1K_Persistent",
    "BytePlane",
    "BytePlane_Fused1K",
    "Direct",
    "Dictionary",
    "Dense",
]

HYBRID_CANDIDATES = (
    "ExactLowRank_Fused1K_Persistent",
    "BytePlane_Fused1K",
    "SparseCSR_Fused1K",
    "SparseCSR",
    "Dense",
)

MATRIX_SIZES = [(256, 256), (512, 512), (1024, 1024)]
DEFAULT_K_VALUES = [1, 8, 16, 64, 128]
SWEEP_LAUNCH_MULTIPLIERS = [0.5, 1.0, 2.0]
SWEEP_SPARSE_BW_EFFS = [0.25, 0.50, 0.75]
SWEEP_K_VALUES = [1, 16, 64, 128]


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    hbm_bw_gbps: float          # Peak HBM / LPDDR bandwidth (GB/s)
    l2_bw_gbps: float           # Peak L2 cache bandwidth (GB/s)
    l2_size_mb: float           # L2 cache capacity (MiB)
    tensor_int8_tops: float     # Peak INT8 Tensor Core throughput (TOPS)
    cuda_int8_tops: float       # Peak scalar/DP4A CUDA Core INT8 throughput (TOPS)
    launch_us: float            # Baseline single kernel launch overhead (us)
    sync_us: float              # Inter-kernel / stream sync overhead (us)
    sm_count: int               # Number of Streaming Multiprocessors


HARDWARE_PROFILES: Dict[str, HardwareProfile] = {
    "edge_orin_class": HardwareProfile(
        name="edge_orin_class",
        hbm_bw_gbps=204.0,
        l2_bw_gbps=750.0,
        l2_size_mb=4.0,
        tensor_int8_tops=100.0,
        cuda_int8_tops=6.4,
        launch_us=12.0,
        sync_us=4.0,
        sm_count=16,
    ),
    "datacenter_a100_class": HardwareProfile(
        name="datacenter_a100_class",
        hbm_bw_gbps=2039.0,
        l2_bw_gbps=4800.0,
        l2_size_mb=40.0,
        tensor_int8_tops=624.0,
        cuda_int8_tops=39.0,
        launch_us=5.0,
        sync_us=2.0,
        sm_count=108,
    ),
    "datacenter_h100_class": HardwareProfile(
        name="datacenter_h100_class",
        hbm_bw_gbps=3350.0,
        l2_bw_gbps=8500.0,
        l2_size_mb=50.0,
        tensor_int8_tops=1979.0,
        cuda_int8_tops=134.0,
        launch_us=3.5,
        sync_us=1.5,
        sm_count=132,
    ),
}


@dataclass(frozen=True)
class RouteWorkloadAssumptions:
    """Canonical structural compression assumptions for each route."""
    sparse_density: float = 0.05          # 95% zeros -> 5% NNZ for SparseCSR
    lowrank_rank: int = 8                 # Exact rank-8 factorization
    lowrank_residual_density: float = 0.005  # 0.5% sparse residual
    byteplane_dense_frac: float = 0.50    # 50% low-byte mantissa, 50% constant/sparse exp
    direct_payload_ratio: float = 0.25    # 4x compressed coordinate-model payload
    dict_unique_row_ratio: float = 0.125  # 1/8 unique rows (8x row deduplication)


def select_fused_lowrank_m_tiles_per_cta(rows: int, k_cols: int, sm_count: int) -> int:
    """
    Closed-form SM-aware selector matching nse::select_fused_lowrank_m_tiles_per_cta.
    Balances wave occupancy (grid_x * grid_y_eff vs sm_count) against V^T * X
    replication across row-tile CTAs.
    """
    if rows <= 0:
        return 1
    tiles_m = max(1, math.ceil(rows / 64))
    tiles_k = 1 if k_cols <= 0 else max(1, math.ceil(k_cols / 64))
    sm = max(1, sm_count)
    wave_gy = max(1, sm // tiles_k)
    rep_cap_gy = max(1, 4 // tiles_k)
    target_gy = min(wave_gy, rep_cap_gy)
    m_tiles = math.ceil(tiles_m / target_gy)
    return max(1, min(tiles_m, m_tiles))


def select_fused_byteplane_m_tiles_per_cta(
    m: int,
    k: int,
    sm_count: int,
    tile_m: int = 64,
    tile_k: int = 64,
    max_m_tiles: int = 8,
) -> int:
    """
    Closed-form SM-aware selector matching nse::select_fused_byteplane_m_tiles_per_cta.
    Balances wave occupancy against X_tile read replication across row-tile CTAs.
    """
    if m <= 0 or tile_m <= 0 or max_m_tiles <= 1:
        return 1
    eff_tile_k = 64 if tile_k <= 0 else tile_k
    tiles_m = max(1, math.ceil(m / tile_m))
    tiles_k = 1 if k <= 0 else max(1, math.ceil(k / eff_tile_k))
    sm = max(1, sm_count)
    target_gy = max(1, math.ceil(sm / tiles_k))
    m_tiles = math.ceil(tiles_m / target_gy)
    cap = min(tiles_m, max_m_tiles)
    return max(1, min(cap, m_tiles))


def select_fused_sparse_csr_m_tiles_per_cta(
    m: int,
    k: int,
    sm_count: int,
    tile_m: int = 64,
    tile_k: int = 64,
    max_m_tiles: int = 8,
) -> int:
    """
    Closed-form SM-aware selector matching nse::select_fused_sparse_csr_m_tiles_per_cta.
    Balances wave occupancy against X_tile read replication across row-tile CTAs.
    """
    if m <= 0 or tile_m <= 0 or max_m_tiles <= 1:
        return 1
    eff_tile_k = 64 if tile_k <= 0 else tile_k
    tiles_m = max(1, math.ceil(m / tile_m))
    tiles_k = 1 if k <= 0 else max(1, math.ceil(k / eff_tile_k))
    sm = max(1, sm_count)
    target_gy = max(1, math.ceil(sm / tiles_k))
    m_tiles = math.ceil(tiles_m / target_gy)
    cap = min(tiles_m, max_m_tiles)
    return max(1, min(cap, m_tiles))


def select_hybrid_fused1k_auto(candidate_times_us: Dict[str, float]) -> Tuple[str, float]:
    """
    Closed-form analytical Hybrid Auto-Dispatcher (H10b).
    Selects the lowest modeled latency among ExactLowRank_Fused1K_Persistent,
    BytePlane_Fused1K, SparseCSR, and Dense Tensor-Core fallback.
    """
    best_route = "Dense"
    best_us = candidate_times_us["Dense"]
    for cand in HYBRID_CANDIDATES:
        t_us = candidate_times_us[cand]
        if t_us < best_us:
            best_us = t_us
            best_route = cand
    return best_route, best_us


def _tensor_core_k_efficiency(k: int) -> float:
    """
    INT8 Tensor Core MMA tiles (e.g. m16n8k32) lose efficiency when batch
    width K is smaller than the native N-tile width, and ramp up smoothly
    with K due to better register tiling and pipeline fill.
    """
    if k <= 1:
        return 0.08
    if k <= 4:
        return 0.22
    if k <= 8:
        return 0.42
    if k <= 16:
        return 0.65
    if k <= 32:
        return 0.78
    if k <= 64:
        return 0.86
    return 0.92


def _sm_wave_occupancy(rows: int, k: int, sm_count: int, tile_m: int, tile_n: int,
                       reg_smem_pressure_factor: float) -> float:
    """
    Estimate effective warp/SM occupancy from grid tile parallelism vs SM count,
    derated by register and shared-memory pressure.
    """
    tiles_m = max(1, math.ceil(rows / tile_m))
    tiles_n = max(1, math.ceil(k / tile_n))
    total_blocks = tiles_m * tiles_n
    # Parallelism utilization across SMs (accounts for tail wave quantization)
    waves = total_blocks / float(sm_count)
    if waves < 1.0:
        grid_occ = max(0.10, waves)
    else:
        grid_occ = waves / math.ceil(waves)
        grid_occ = 0.55 + 0.45 * grid_occ
    return max(0.08, min(1.0, grid_occ * reg_smem_pressure_factor))


def _estimate_l2_hit_rate(working_set_bytes: float, l2_size_mb: float,
                          locality_factor: float) -> float:
    """
    Estimate L2 cache hit rate from working set size relative to L2 capacity
    and route-specific spatial/temporal locality.
    """
    l2_bytes = l2_size_mb * 1024.0 * 1024.0
    if working_set_bytes <= 0.25 * l2_bytes:
        capacity_factor = 0.90
    elif working_set_bytes <= 0.75 * l2_bytes:
        capacity_factor = 0.72
    elif working_set_bytes <= 1.5 * l2_bytes:
        capacity_factor = 0.45
    else:
        capacity_factor = 0.20
    return max(0.05, min(0.92, capacity_factor * locality_factor))


def simulate_route(
    profile: HardwareProfile,
    route: str,
    rows: int,
    cols: int,
    k: int,
    launch_mult: float = 1.0,
    sparse_bw_efficiency: float = 0.50,
    assumptions: RouteWorkloadAssumptions = RouteWorkloadAssumptions(),
) -> Dict[str, Any]:
    """
    Simulate one (profile, route, R, C, K) point under the hypothetical GPU
    roofline model.
    """
    dense_macs = float(rows * cols * k)
    x_bytes = float(cols * k)          # INT8 input X
    y_bytes = float(rows * k * 4)      # INT32 output Y
    dense_a_bytes = float(rows * cols) # INT8 matrix A

    launch_us = profile.launch_us * launch_mult
    sync_us = profile.sync_us * launch_mult
    custom_hbm_l2: Tuple[float, float] | None = None
    extra_fields: Dict[str, Any] = {}

    if route == "Dense":
        a_bytes = dense_a_bytes
        total_bytes = a_bytes + x_bytes + y_bytes
        total_ops = 2.0 * dense_macs
        num_kernels = 1
        num_syncs = 0
        bw_eff = 0.85
        locality = 0.85
        reg_smem_factor = 0.92
        occ = _sm_wave_occupancy(rows, k, profile.sm_count, 64, 64, reg_smem_factor)
        peak_tops = profile.tensor_int8_tops * _tensor_core_k_efficiency(k)
        uses_tensor_cores = True
        working_set = a_bytes + x_bytes

    elif route == "SparseCSR":
        nnz = max(1.0, rows * cols * assumptions.sparse_density)
        # 1 B value + 2 B uint16 col index + 4 B row_ptr per row
        a_bytes = nnz * 3.0 + (rows + 1) * 4.0
        # Indirect irregular access into X multiplies effective X traffic
        eff_x_bytes = min(nnz * k, x_bytes * 2.5)
        total_bytes = a_bytes + eff_x_bytes + y_bytes
        total_ops = 2.0 * nnz * k
        num_kernels = 1
        num_syncs = 0
        bw_eff = sparse_bw_efficiency
        locality = 0.55
        reg_smem_factor = 0.78
        occ = _sm_wave_occupancy(rows, k, profile.sm_count, 32, 16, reg_smem_factor)
        peak_tops = profile.cuda_int8_tops * 0.75
        uses_tensor_cores = False
        working_set = a_bytes + x_bytes

    elif route == "SparseCSR_Fused1K":
        # H11b 1-kernel fused SparseCSR persistent-CTA with SMEM X-tile reuse
        # (`x_smem[64][64]`, 4 KiB/CTA), O(1) empty-row skipping, and 0 global
        # decompression buffer writes.
        nnz = max(1.0, rows * cols * assumptions.sparse_density)
        a_bytes = nnz * 3.0 + (rows + 1) * 4.0
        tiles_m = max(1, math.ceil(rows / 64))
        m_tiles_per_cta = select_fused_sparse_csr_m_tiles_per_cta(rows, k, profile.sm_count)
        grid_y_eff = max(1, math.ceil(tiles_m / m_tiles_per_cta))

        # Coalesced X_tile streaming into SMEM eliminates 2.5x irregular global X gathers.
        cold_bytes = a_bytes + x_bytes + y_bytes
        replicated_x_bytes = x_bytes * float(max(0, grid_y_eff - 1))
        total_bytes = cold_bytes + replicated_x_bytes
        total_ops = 2.0 * nnz * k

        num_kernels = 1
        num_syncs = 0
        bw_eff = 0.55 * 0.85 + 0.45 * sparse_bw_efficiency
        locality = 0.86
        reg_smem_factor = 0.84  # 4 KiB x_smem[64][64] per CTA
        occ = _sm_wave_occupancy(grid_y_eff * 64, k, profile.sm_count, 64, 64, reg_smem_factor)
        peak_tops = profile.cuda_int8_tops * 0.82
        uses_tensor_cores = False
        working_set = a_bytes + x_bytes

        cold_l2_hit = _estimate_l2_hit_rate(working_set, profile.l2_size_mb, locality)
        x_l2_hit = _estimate_l2_hit_rate(x_bytes, profile.l2_size_mb, 0.98)
        hbm_b = cold_bytes * (1.0 - cold_l2_hit) + replicated_x_bytes * (1.0 - x_l2_hit)
        l2_b = total_bytes - hbm_b
        custom_hbm_l2 = (hbm_b, l2_b)
        extra_fields = {
            "m_tiles_per_cta": m_tiles_per_cta,
            "grid_y_eff": grid_y_eff,
            "zero_global_decompression_bytes": True,
        }

    elif route == "ExactLowRank":
        r = min(assumptions.lowrank_rank, rows, cols)
        nnz_res = max(0.0, rows * cols * assumptions.lowrank_residual_density)
        u_bytes = float(rows * r)
        v_bytes = float(r * cols)
        z_bytes = float(r * k * 4)  # intermediate Z = V*X (INT32)
        res_bytes = nnz_res * 3.0 + (rows + 1) * 4.0
        a_bytes = u_bytes + v_bytes + res_bytes
        # Stage 1 reads V, X, writes Z; Stage 2 reads U, Z, residual, X (cached), writes Y
        total_bytes = v_bytes + x_bytes + 2.0 * z_bytes + u_bytes + res_bytes + y_bytes
        lowrank_ops = 2.0 * (r * cols * k + rows * r * k)
        res_ops = 2.0 * nnz_res * k
        total_ops = lowrank_ops + res_ops
        num_kernels = 2
        num_syncs = 1
        # Mostly dense U/V traffic with tiny sparse residual tail
        bw_eff = 0.72 * 0.85 + 0.15 * sparse_bw_efficiency
        locality = 0.88
        reg_smem_factor = 0.85
        occ = _sm_wave_occupancy(rows, k, profile.sm_count, 32, 32, reg_smem_factor)
        # Low-rank factors use Tensor Cores when K >= 8; residual uses CUDA cores
        lr_tops = (profile.tensor_int8_tops * _tensor_core_k_efficiency(k) * 0.65
                   if k >= 8 else profile.cuda_int8_tops * 0.85)
        res_tops = profile.cuda_int8_tops * 0.70
        # Weighted harmonic peak TOPS across low-rank and residual ops
        peak_tops = total_ops / (lowrank_ops / lr_tops + max(res_ops, 1.0) / res_tops)
        uses_tensor_cores = k >= 8
        working_set = a_bytes + x_bytes + z_bytes

    elif route == "ExactLowRank_Fused1K":
        # H8a 1-kernel fused shared-memory CTA architecture (64x64 tiles, r <= 8):
        # Z_smem[8][64] (4 KiB/CTA) stays in SMEM -> 0 global-memory Z bytes,
        # 1 kernel launch, 0 inter-kernel syncs.
        # Trade-off: each row-tile CTA (grid_y = ceil(rows/64)) independently
        # computes Z_smem = V^T * X_tile, replicating V^T*X compute and L2 reads
        # across grid_y row-tiles while paying only 1 cold HBM pass for V + X.
        r = min(assumptions.lowrank_rank, rows, cols)
        nnz_res = max(0.0, rows * cols * assumptions.lowrank_residual_density)
        u_bytes = float(rows * r)
        v_bytes = float(r * cols)
        res_bytes = nnz_res * 3.0 + (rows + 1) * 4.0
        a_bytes = u_bytes + v_bytes + res_bytes
        grid_y = max(1, math.ceil(rows / 64))

        # Cold pass: U, V, residual, X, Y (0 global Z bytes).
        cold_bytes = u_bytes + v_bytes + res_bytes + x_bytes + y_bytes
        # Replicated CTA reads of tiny V + X_tile across the remaining (grid_y - 1) row-tiles.
        replicated_vx_bytes = (v_bytes + x_bytes) * float(max(0, grid_y - 1))
        total_bytes = cold_bytes + replicated_vx_bytes

        # Honest compute cost: V^T * X is replicated across grid_y row-tile CTAs.
        proj_ops = 2.0 * float(grid_y * r * cols * k)
        recon_ops = 2.0 * float(rows * r * k)
        lowrank_ops = proj_ops + recon_ops
        res_ops = 2.0 * nnz_res * k
        total_ops = lowrank_ops + res_ops

        num_kernels = 1
        num_syncs = 0
        bw_eff = 0.72 * 0.85 + 0.15 * sparse_bw_efficiency
        locality = 0.92
        reg_smem_factor = 0.88  # 4 KiB SMEM/CTA is very light vs 48-228 KiB/SM
        occ = _sm_wave_occupancy(rows, k, profile.sm_count, 64, 64, reg_smem_factor)
        lr_tops = (profile.tensor_int8_tops * _tensor_core_k_efficiency(k) * 0.65
                   if k >= 8 else profile.cuda_int8_tops * 0.85)
        res_tops = profile.cuda_int8_tops * 0.70
        peak_tops = total_ops / (lowrank_ops / lr_tops + max(res_ops, 1.0) / res_tops)
        uses_tensor_cores = k >= 8
        working_set = a_bytes + x_bytes

        # HBM pays only 1 cold read/write pass; replicated V+X reads hit L2 at high locality.
        cold_l2_hit = _estimate_l2_hit_rate(working_set, profile.l2_size_mb, locality)
        vx_l2_hit = _estimate_l2_hit_rate(v_bytes + x_bytes, profile.l2_size_mb, 0.98)
        hbm_b = cold_bytes * (1.0 - cold_l2_hit) + replicated_vx_bytes * (1.0 - vx_l2_hit)
        l2_b = total_bytes - hbm_b
        custom_hbm_l2 = (hbm_b, l2_b)

    elif route == "ExactLowRank_Fused1K_Persistent":
        # H9b Persistent-CTA Z-Reuse 1-kernel fused ExactLowRank (64x64 tiles, r <= 8):
        # Each CTA computes Z_smem[8][64] (4 KiB) ONCE, synchronizes ONCE, and loops
        # across m_tiles_per_cta row tiles, reducing grid_y from ceil(rows/64) to
        # grid_y_eff = ceil(ceil(rows/64) / m_tiles_per_cta).
        # Cuts replicated V^T * X compute and L2/HBM reads by ~m_tiles_per_cta while
        # honestly accounting for occupancy on (grid_y_eff * 64, k) with 64x64 tiles.
        r = min(assumptions.lowrank_rank, rows, cols)
        nnz_res = max(0.0, rows * cols * assumptions.lowrank_residual_density)
        u_bytes = float(rows * r)
        v_bytes = float(r * cols)
        res_bytes = nnz_res * 3.0 + (rows + 1) * 4.0
        a_bytes = u_bytes + v_bytes + res_bytes

        tiles_m = max(1, math.ceil(rows / 64))
        m_tiles_per_cta = select_fused_lowrank_m_tiles_per_cta(rows, k, profile.sm_count)
        grid_y_eff = max(1, math.ceil(tiles_m / m_tiles_per_cta))

        # Cold pass: U, V, residual, X, Y (0 global Z bytes).
        cold_bytes = u_bytes + v_bytes + res_bytes + x_bytes + y_bytes
        # Replicated CTA reads of V + X_tile across only (grid_y_eff - 1) extra row-tile CTAs.
        replicated_vx_bytes = (v_bytes + x_bytes) * float(max(0, grid_y_eff - 1))
        total_bytes = cold_bytes + replicated_vx_bytes

        # Honest compute cost: V^T * X is executed only grid_y_eff times per K-tile.
        proj_ops = 2.0 * float(grid_y_eff * r * cols * k)
        recon_ops = 2.0 * float(rows * r * k)
        lowrank_ops = proj_ops + recon_ops
        res_ops = 2.0 * nnz_res * k
        total_ops = lowrank_ops + res_ops

        num_kernels = 1
        num_syncs = 0
        bw_eff = 0.72 * 0.85 + 0.15 * sparse_bw_efficiency
        locality = 0.92
        reg_smem_factor = 0.88  # Same 4 KiB SMEM/CTA
        occ = _sm_wave_occupancy(grid_y_eff * 64, k, profile.sm_count, 64, 64, reg_smem_factor)
        lr_tops = (profile.tensor_int8_tops * _tensor_core_k_efficiency(k) * 0.65
                   if k >= 8 else profile.cuda_int8_tops * 0.85)
        res_tops = profile.cuda_int8_tops * 0.70
        peak_tops = total_ops / (lowrank_ops / lr_tops + max(res_ops, 1.0) / res_tops)
        uses_tensor_cores = k >= 8
        working_set = a_bytes + x_bytes

        cold_l2_hit = _estimate_l2_hit_rate(working_set, profile.l2_size_mb, locality)
        vx_l2_hit = _estimate_l2_hit_rate(v_bytes + x_bytes, profile.l2_size_mb, 0.98)
        hbm_b = cold_bytes * (1.0 - cold_l2_hit) + replicated_vx_bytes * (1.0 - vx_l2_hit)
        l2_b = total_bytes - hbm_b
        custom_hbm_l2 = (hbm_b, l2_b)
        extra_fields = {
            "m_tiles_per_cta": m_tiles_per_cta,
            "grid_y_eff": grid_y_eff,
        }

    elif route == "BytePlane":
        # Low-byte dense plane (50% of columns) + constant/sparse high-byte plane
        low_bytes = dense_a_bytes * assumptions.byteplane_dense_frac
        high_bytes = dense_a_bytes * 0.04  # compact high-byte metadata/residuals
        a_bytes = low_bytes + high_bytes
        total_bytes = a_bytes + x_bytes + y_bytes
        low_ops = 2.0 * dense_macs * assumptions.byteplane_dense_frac
        high_ops = 2.0 * (cols * k * 0.5 + rows * k)  # shared high-byte reduction
        total_ops = low_ops + high_ops
        num_kernels = 1
        num_syncs = 0
        bw_eff = 0.78  # slight strided-pack overhead vs flat dense
        locality = 0.82
        reg_smem_factor = 0.80  # extra registers for byte-plane unpacking/combining
        occ = _sm_wave_occupancy(rows, k, profile.sm_count, 64, 32, reg_smem_factor)
        low_tops = profile.tensor_int8_tops * _tensor_core_k_efficiency(k) * 0.82
        high_tops = profile.cuda_int8_tops * 0.85
        peak_tops = total_ops / (low_ops / low_tops + high_ops / high_tops)
        uses_tensor_cores = True
        working_set = a_bytes + x_bytes

    elif route == "BytePlane_Fused1K":
        # H10b 1-kernel fused BytePlane shared-memory unpack-GEMM CTA:
        #   - Constant-plane skipping: 0 global weight bytes for constant planes
        #     via SMEM column-sum reduction (`col_sum_smem[stride][64]`).
        #   - Zero-decompression SMEM unpack: active dense planes unpack directly
        #     into registers (0 global decompression writes).
        #   - Persistent `m_tiles_per_cta` X_tile reuse in `x_smem[64][64]`.
        low_bytes = dense_a_bytes * assumptions.byteplane_dense_frac
        a_bytes = low_bytes  # constant planes contribute 0 global weight reads
        tiles_m = max(1, math.ceil(rows / 64))
        m_tiles_per_cta = select_fused_byteplane_m_tiles_per_cta(rows, k, profile.sm_count)
        grid_y_eff = max(1, math.ceil(tiles_m / m_tiles_per_cta))

        cold_bytes = a_bytes + x_bytes + y_bytes
        replicated_x_bytes = x_bytes * float(max(0, grid_y_eff - 1))
        total_bytes = cold_bytes + replicated_x_bytes

        low_ops = 2.0 * dense_macs * assumptions.byteplane_dense_frac
        const_ops = (
            float(grid_y_eff) * (cols * k * (1.0 - assumptions.byteplane_dense_frac))
            + 2.0 * rows * k
        )
        total_ops = low_ops + const_ops

        num_kernels = 1
        num_syncs = 0
        bw_eff = 0.84  # coalesced plane + X_smem[64][64] streaming
        locality = 0.90
        reg_smem_factor = 0.86  # ~5-6 KiB SMEM/CTA
        occ = _sm_wave_occupancy(grid_y_eff * 64, k, profile.sm_count, 64, 64, reg_smem_factor)
        low_tops = profile.tensor_int8_tops * _tensor_core_k_efficiency(k) * 0.86
        const_tops = profile.cuda_int8_tops * 0.90
        peak_tops = total_ops / (low_ops / low_tops + max(const_ops, 1.0) / const_tops)
        uses_tensor_cores = True
        working_set = a_bytes + x_bytes

        cold_l2_hit = _estimate_l2_hit_rate(working_set, profile.l2_size_mb, locality)
        x_l2_hit = _estimate_l2_hit_rate(x_bytes, profile.l2_size_mb, 0.98)
        hbm_b = cold_bytes * (1.0 - cold_l2_hit) + replicated_x_bytes * (1.0 - x_l2_hit)
        l2_b = total_bytes - hbm_b
        custom_hbm_l2 = (hbm_b, l2_b)
        extra_fields = {
            "m_tiles_per_cta": m_tiles_per_cta,
            "grid_y_eff": grid_y_eff,
            "zero_global_decompression_bytes": True,
        }

    elif route == "Direct":
        # Coordinate-model neural pages: compressed payload + on-the-fly decode in registers
        a_bytes = dense_a_bytes * assumptions.direct_payload_ratio
        total_bytes = a_bytes + x_bytes + y_bytes
        # MACs + ~2.5 scalar decode ops per element of A
        decode_ops = 2.5 * float(rows * cols)
        mac_ops = 2.0 * dense_macs
        total_ops = decode_ops + mac_ops
        num_kernels = 1
        num_syncs = 0
        bw_eff = 0.68
        locality = 0.70
        reg_smem_factor = 0.62  # high register + SMEM pressure for inline model eval
        occ = _sm_wave_occupancy(rows, k, profile.sm_count, 32, 16, reg_smem_factor)
        peak_tops = profile.cuda_int8_tops * 0.72
        uses_tensor_cores = False
        working_set = a_bytes + x_bytes

    elif route == "Dictionary":
        unique_rows = max(1, int(round(rows * assumptions.dict_unique_row_ratio)))
        a_uniq_bytes = float(unique_rows * cols)
        row_map_bytes = float(rows * 4)
        y_uniq_bytes = float(unique_rows * k * 4)
        a_bytes = a_uniq_bytes + row_map_bytes
        # Stage 1: unique-row GEMM (reads A_uniq, X; writes Y_uniq)
        # Stage 2: gather Y_uniq -> Y (reads row_map + Y_uniq; writes Y)
        total_bytes = a_uniq_bytes + x_bytes + 2.0 * y_uniq_bytes + row_map_bytes + y_bytes
        total_ops = 2.0 * float(unique_rows * cols * k)
        num_kernels = 2
        num_syncs = 1
        bw_eff = 0.80
        locality = 0.86
        reg_smem_factor = 0.88
        occ = _sm_wave_occupancy(unique_rows, k, profile.sm_count, 32, 32, reg_smem_factor)
        peak_tops = profile.tensor_int8_tops * _tensor_core_k_efficiency(k) * 0.88
        uses_tensor_cores = True
        working_set = a_bytes + x_bytes + y_uniq_bytes

    else:
        raise ValueError(f"Unknown route: {route}")

    if custom_hbm_l2 is not None:
        hbm_bytes, l2_bytes = custom_hbm_l2
        l2_hit_rate = l2_bytes / max(total_bytes, 1.0)
    else:
        l2_hit_rate = _estimate_l2_hit_rate(working_set, profile.l2_size_mb, locality)
        hbm_bytes = total_bytes * (1.0 - l2_hit_rate)
        l2_bytes = total_bytes * l2_hit_rate

    eff_hbm_bw_gbps = max(1e-6, profile.hbm_bw_gbps * bw_eff)
    eff_l2_bw_gbps = max(1e-6, profile.l2_bw_gbps * bw_eff)
    # Time in microseconds: bytes / (GB/s) * 1e-3 = us (since 1 GB/s = 1e9 B/s = 1e3 B/us)
    mem_time_us = (hbm_bytes / (eff_hbm_bw_gbps * 1e3)) + (l2_bytes / (eff_l2_bw_gbps * 1e3))

    eff_peak_tops = max(1e-6, peak_tops * occ)
    # 1 TOPS = 1e12 ops/s = 1e6 ops/us
    compute_time_us = total_ops / (eff_peak_tops * 1e6)

    overhead_us = num_kernels * launch_us + num_syncs * sync_us
    kernel_body_us = max(mem_time_us, compute_time_us)
    total_time_us = overhead_us + kernel_body_us

    if overhead_us >= kernel_body_us:
        bottleneck = "launch_sync_bound"
    elif mem_time_us >= compute_time_us:
        bottleneck = "memory_bound"
    else:
        bottleneck = "compute_bound"

    rec: Dict[str, Any] = {
        "simulation_label": SIMULATION_LABEL,
        "profile": profile.name,
        "route": route,
        "rows": rows,
        "cols": cols,
        "k": k,
        "launch_mult": launch_mult,
        "sparse_bw_efficiency": sparse_bw_efficiency,
        "uses_tensor_cores": uses_tensor_cores,
        "num_kernels": num_kernels,
        "num_syncs": num_syncs,
        "a_stored_bytes": int(round(a_bytes)),
        "total_bytes": int(round(total_bytes)),
        "total_ops": int(round(total_ops)),
        "l2_hit_rate": round(l2_hit_rate, 4),
        "occupancy": round(occ, 4),
        "reg_smem_pressure_factor": round(reg_smem_factor, 4),
        "overhead_us": round(overhead_us, 4),
        "mem_time_us": round(mem_time_us, 4),
        "compute_time_us": round(compute_time_us, 4),
        "total_time_us": round(total_time_us, 4),
        "bottleneck": bottleneck,
        "effective_tops": round((total_ops / (total_time_us * 1e6)), 4),
        "effective_bw_gbps": round((total_bytes / (total_time_us * 1e3)), 2),
        "arithmetic_intensity": round(total_ops / max(total_bytes, 1.0), 3),
    }
    rec.update(extra_fields)
    return rec


def _median(values: List[float]) -> float:
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return s[mid]
    return round(0.5 * (s[mid - 1] + s[mid]), 3)


def run_baseline_grid() -> List[Dict[str, Any]]:
    """Run all 3 profiles x 3 sizes x 5 K values x all routes at nominal settings."""
    results: List[Dict[str, Any]] = []
    for profile in HARDWARE_PROFILES.values():
        for rows, cols in MATRIX_SIZES:
            for k in DEFAULT_K_VALUES:
                dense_rec = simulate_route(profile, "Dense", rows, cols, k)
                dense_us = dense_rec["total_time_us"]
                for route in ROUTES:
                    rec = (dense_rec if route == "Dense"
                           else simulate_route(profile, route, rows, cols, k))
                    rec["speedup_vs_dense"] = round(dense_us / rec["total_time_us"], 3)
                    results.append(rec)
    return results


def run_sensitivity_sweep() -> Dict[str, Any]:
    """
    Sweep launch_us (x0.5, x1.0, x2.0), sparse_bw_efficiency (0.25, 0.50, 0.75),
    and batch_K (1, 16, 64, 128) across all profiles and matrix sizes.
    Compute honest Pareto & crossover analysis showing where compressed direct
    GEMM beats dense Tensor Cores and where dense Tensor Cores win.
    """
    sweep_rows: List[Dict[str, Any]] = []
    compressed_routes = [r for r in ROUTES if r != "Dense"]

    # Track per-route win counts vs Dense across all sweep cells
    wins_vs_dense: Dict[str, int] = {r: 0 for r in compressed_routes}
    fused1k_wins_vs_2k = 0
    fused1k_speedups_vs_2k: List[float] = []
    pers_wins_vs_2k = 0
    pers_speedups_vs_2k: List[float] = []
    pers_wins_vs_fused1k = 0
    pers_ties_vs_fused1k = 0
    pers_speedups_vs_fused1k: List[float] = []
    bp_fused_wins_vs_bp = 0
    bp_fused_ties_vs_bp = 0
    bp_fused_speedups_vs_bp: List[float] = []
    csr_fused_wins_vs_csr = 0
    csr_fused_ties_vs_csr = 0
    csr_fused_speedups_vs_csr: List[float] = []
    hybrid_non_regressing_vs_dense = 0
    hybrid_strict_wins_vs_dense = 0
    hybrid_ties_with_dense = 0
    hybrid_speedups_vs_dense: List[float] = []
    hybrid_selected_counts: Dict[str, int] = {r: 0 for r in HYBRID_CANDIDATES}
    orin_edge_resolutions: List[Dict[str, Any]] = []
    total_cells = 0

    # Track crossover summary by (profile, matrix_size, k) at nominal launch & sparse_bw
    crossover_points: List[Dict[str, Any]] = []

    for profile in HARDWARE_PROFILES.values():
        for rows, cols in MATRIX_SIZES:
            for k in SWEEP_K_VALUES:
                for launch_mult in SWEEP_LAUNCH_MULTIPLIERS:
                    for sparse_bw_eff in SWEEP_SPARSE_BW_EFFS:
                        total_cells += 1
                        dense_rec = simulate_route(
                            profile, "Dense", rows, cols, k,
                            launch_mult=launch_mult,
                            sparse_bw_efficiency=sparse_bw_eff,
                        )
                        dense_us = dense_rec["total_time_us"]
                        route_speedups: Dict[str, float] = {}
                        route_times_us: Dict[str, float] = {}
                        pers_rec: Dict[str, Any] = {}
                        best_route = "Dense"
                        best_us = dense_us
                        for route in compressed_routes:
                            rec = simulate_route(
                                profile, route, rows, cols, k,
                                launch_mult=launch_mult,
                                sparse_bw_efficiency=sparse_bw_eff,
                            )
                            if route == "ExactLowRank_Fused1K_Persistent":
                                pers_rec = rec
                            route_times_us[route] = rec["total_time_us"]
                            sp = round(dense_us / rec["total_time_us"], 3)
                            route_speedups[route] = sp
                            if rec["total_time_us"] < dense_us:
                                wins_vs_dense[route] += 1
                            if rec["total_time_us"] < best_us:
                                best_us = rec["total_time_us"]
                                best_route = route

                        lr_2k_us = route_times_us["ExactLowRank"]
                        lr_1k_us = route_times_us["ExactLowRank_Fused1K"]
                        lr_pers_us = route_times_us["ExactLowRank_Fused1K_Persistent"]
                        bp_base_us = route_times_us["BytePlane"]
                        bp_fused_us = route_times_us["BytePlane_Fused1K"]
                        csr_base_us = route_times_us["SparseCSR"]
                        csr_fused_us = route_times_us["SparseCSR_Fused1K"]

                        bp_vs_base = round(bp_base_us / bp_fused_us, 3)
                        bp_fused_speedups_vs_bp.append(bp_vs_base)
                        if bp_fused_us < bp_base_us:
                            bp_fused_wins_vs_bp += 1
                        elif bp_fused_us == bp_base_us:
                            bp_fused_ties_vs_bp += 1

                        csr_vs_base = round(csr_base_us / csr_fused_us, 3)
                        csr_fused_speedups_vs_csr.append(csr_vs_base)
                        if csr_fused_us < csr_base_us:
                            csr_fused_wins_vs_csr += 1
                        elif csr_fused_us == csr_base_us:
                            csr_fused_ties_vs_csr += 1

                        hybrid_cand_times = {
                            "ExactLowRank_Fused1K_Persistent": lr_pers_us,
                            "BytePlane_Fused1K": bp_fused_us,
                            "SparseCSR_Fused1K": csr_fused_us,
                            "SparseCSR": csr_base_us,
                            "Dense": dense_us,
                        }
                        hybrid_route, hybrid_us = select_hybrid_fused1k_auto(hybrid_cand_times)
                        hybrid_selected_counts[hybrid_route] += 1
                        hybrid_sp = round(dense_us / hybrid_us, 3)
                        hybrid_speedups_vs_dense.append(hybrid_sp)
                        if hybrid_us <= dense_us:
                            hybrid_non_regressing_vs_dense += 1
                        if hybrid_us < dense_us:
                            hybrid_strict_wins_vs_dense += 1
                        elif hybrid_us == dense_us:
                            hybrid_ties_with_dense += 1

                        if (
                            profile.name == "edge_orin_class"
                            and rows == 256
                            and cols == 256
                            and k == 128
                            and sparse_bw_eff == 0.25
                        ):
                            orin_edge_resolutions.append({
                                "simulation_label": SIMULATION_LABEL,
                                "profile": profile.name,
                                "shape": f"{rows}x{cols}",
                                "k": k,
                                "launch_mult": launch_mult,
                                "sparse_bw_efficiency": sparse_bw_eff,
                                "dense_us": dense_us,
                                "exact_lowrank_fused1k_persistent_us": lr_pers_us,
                                "byteplane_fused1k_us": bp_fused_us,
                                "hybrid_selected_route": hybrid_route,
                                "hybrid_us": hybrid_us,
                                "hybrid_speedup_vs_dense": hybrid_sp,
                            })

                        fused_vs_2k = round(lr_2k_us / lr_1k_us, 3)
                        fused1k_speedups_vs_2k.append(fused_vs_2k)
                        if lr_1k_us < lr_2k_us:
                            fused1k_wins_vs_2k += 1

                        pers_vs_2k = round(lr_2k_us / lr_pers_us, 3)
                        pers_speedups_vs_2k.append(pers_vs_2k)
                        if lr_pers_us < lr_2k_us:
                            pers_wins_vs_2k += 1

                        pers_vs_f1k = round(lr_1k_us / lr_pers_us, 3)
                        pers_speedups_vs_fused1k.append(pers_vs_f1k)
                        if lr_pers_us < lr_1k_us:
                            pers_wins_vs_fused1k += 1
                        elif lr_pers_us == lr_1k_us:
                            pers_ties_vs_fused1k += 1

                        cell = {
                            "simulation_label": SIMULATION_LABEL,
                            "profile": profile.name,
                            "shape": f"{rows}x{cols}",
                            "k": k,
                            "launch_mult": launch_mult,
                            "sparse_bw_efficiency": sparse_bw_eff,
                            "dense_us": dense_us,
                            "dense_bottleneck": dense_rec["bottleneck"],
                            "best_route": best_route,
                            "best_us": round(best_us, 4),
                            "best_speedup_vs_dense": round(dense_us / best_us, 3),
                            "speedups_vs_dense": route_speedups,
                            "exact_lowrank_2k_us": lr_2k_us,
                            "exact_lowrank_fused1k_us": lr_1k_us,
                            "exact_lowrank_fused1k_persistent_us": lr_pers_us,
                            "persistent_m_tiles_per_cta": pers_rec["m_tiles_per_cta"],
                            "persistent_grid_y_eff": pers_rec["grid_y_eff"],
                            "fused1k_speedup_vs_2k": fused_vs_2k,
                            "persistent_speedup_vs_2k": pers_vs_2k,
                            "persistent_speedup_vs_fused1k": pers_vs_f1k,
                            "byteplane_fused1k_us": bp_fused_us,
                            "byteplane_fused1k_speedup_vs_byteplane": bp_vs_base,
                            "sparse_csr_fused1k_us": csr_fused_us,
                            "sparse_csr_fused1k_speedup_vs_sparse_csr": csr_vs_base,
                            "hybrid_selected_route": hybrid_route,
                            "hybrid_us": round(hybrid_us, 4),
                            "hybrid_speedup_vs_dense": hybrid_sp,
                        }
                        sweep_rows.append(cell)

                        if launch_mult == 1.0 and sparse_bw_eff == 0.50:
                            beating_dense = [r for r, sp in route_speedups.items() if sp > 1.0]
                            losing_to_dense = [r for r, sp in route_speedups.items() if sp <= 1.0]
                            crossover_points.append({
                                "profile": profile.name,
                                "shape": f"{rows}x{cols}",
                                "k": k,
                                "dense_us": dense_us,
                                "best_route": best_route,
                                "best_speedup_vs_dense": round(dense_us / best_us, 3),
                                "routes_beating_dense": beating_dense,
                                "routes_losing_to_dense": losing_to_dense,
                            })

    # Pareto frontier summary: for each (profile, route), find the max K where
    # it still beats Dense at 1024x1024 under nominal settings, and its min/max speedup.
    pareto_summary: List[Dict[str, Any]] = []
    for profile in HARDWARE_PROFILES.values():
        for route in compressed_routes:
            matching = [
                row for row in sweep_rows
                if row["profile"] == profile.name and row["shape"] == "1024x1024"
            ]
            sps = [row["speedups_vs_dense"][route] for row in matching]
            win_ks = sorted({
                row["k"] for row in matching
                if row["launch_mult"] == 1.0 and row["sparse_bw_efficiency"] == 0.50
                and row["speedups_vs_dense"][route] > 1.0
            })
            lose_ks = sorted({
                row["k"] for row in matching
                if row["launch_mult"] == 1.0 and row["sparse_bw_efficiency"] == 0.50
                and row["speedups_vs_dense"][route] <= 1.0
            })
            pareto_summary.append({
                "profile": profile.name,
                "route": route,
                "shape": "1024x1024",
                "min_speedup_vs_dense": min(sps),
                "max_speedup_vs_dense": max(sps),
                "nominal_winning_K": win_ks,
                "nominal_losing_K": lose_ks,
            })

    return {
        "simulation_label": SIMULATION_LABEL,
        "total_sweep_cells": total_cells,
        "win_counts_vs_dense": wins_vs_dense,
        "win_rates_vs_dense": {
            r: round(cnt / float(total_cells), 4) for r, cnt in wins_vs_dense.items()
        },
        "fused1k_vs_2k_summary": {
            "simulation_label": SIMULATION_LABEL,
            "fused1k_wins_vs_2k": fused1k_wins_vs_2k,
            "total_cells": total_cells,
            "fused1k_win_rate_vs_2k": round(fused1k_wins_vs_2k / float(total_cells), 4),
            "min_speedup_vs_2k": min(fused1k_speedups_vs_2k),
            "median_speedup_vs_2k": _median(fused1k_speedups_vs_2k),
            "max_speedup_vs_2k": max(fused1k_speedups_vs_2k),
        },
        "fused1k_persistent_summary": {
            "simulation_label": SIMULATION_LABEL,
            "total_cells": total_cells,
            "wins_vs_dense": wins_vs_dense["ExactLowRank_Fused1K_Persistent"],
            "win_rate_vs_dense": round(
                wins_vs_dense["ExactLowRank_Fused1K_Persistent"] / float(total_cells), 4
            ),
            "wins_vs_fused1k": pers_wins_vs_fused1k,
            "ties_vs_fused1k": pers_ties_vs_fused1k,
            "win_rate_vs_fused1k": round(pers_wins_vs_fused1k / float(total_cells), 4),
            "min_speedup_vs_fused1k": min(pers_speedups_vs_fused1k),
            "median_speedup_vs_fused1k": _median(pers_speedups_vs_fused1k),
            "max_speedup_vs_fused1k": max(pers_speedups_vs_fused1k),
            "wins_vs_2k": pers_wins_vs_2k,
            "win_rate_vs_2k": round(pers_wins_vs_2k / float(total_cells), 4),
            "min_speedup_vs_2k": min(pers_speedups_vs_2k),
            "median_speedup_vs_2k": _median(pers_speedups_vs_2k),
            "max_speedup_vs_2k": max(pers_speedups_vs_2k),
        },
        "byteplane_fused1k_summary": {
            "simulation_label": SIMULATION_LABEL,
            "total_cells": total_cells,
            "wins_vs_dense": wins_vs_dense["BytePlane_Fused1K"],
            "win_rate_vs_dense": round(
                wins_vs_dense["BytePlane_Fused1K"] / float(total_cells), 4
            ),
            "wins_vs_byteplane": bp_fused_wins_vs_bp,
            "ties_vs_byteplane": bp_fused_ties_vs_bp,
            "win_rate_vs_byteplane": round(bp_fused_wins_vs_bp / float(total_cells), 4),
            "min_speedup_vs_byteplane": min(bp_fused_speedups_vs_bp),
            "median_speedup_vs_byteplane": _median(bp_fused_speedups_vs_bp),
            "max_speedup_vs_byteplane": max(bp_fused_speedups_vs_bp),
        },
        "sparse_csr_fused1k_summary": {
            "simulation_label": SIMULATION_LABEL,
            "total_cells": total_cells,
            "wins_vs_dense": wins_vs_dense["SparseCSR_Fused1K"],
            "win_rate_vs_dense": round(
                wins_vs_dense["SparseCSR_Fused1K"] / float(total_cells), 4
            ),
            "wins_vs_sparse_csr": csr_fused_wins_vs_csr,
            "ties_vs_sparse_csr": csr_fused_ties_vs_csr,
            "win_rate_vs_sparse_csr": round(csr_fused_wins_vs_csr / float(total_cells), 4),
            "min_speedup_vs_sparse_csr": min(csr_fused_speedups_vs_csr),
            "median_speedup_vs_sparse_csr": _median(csr_fused_speedups_vs_csr),
            "max_speedup_vs_sparse_csr": max(csr_fused_speedups_vs_csr),
        },
        "hybrid_fused1k_auto_summary": {
            "simulation_label": SIMULATION_LABEL,
            "total_cells": total_cells,
            "candidates": list(HYBRID_CANDIDATES),
            "non_regressing_vs_dense": hybrid_non_regressing_vs_dense,
            "non_regressing_rate_vs_dense": round(
                hybrid_non_regressing_vs_dense / float(total_cells), 4
            ),
            "strict_wins_vs_dense": hybrid_strict_wins_vs_dense,
            "strict_win_rate_vs_dense": round(
                hybrid_strict_wins_vs_dense / float(total_cells), 4
            ),
            "ties_with_dense": hybrid_ties_with_dense,
            "min_speedup_vs_dense": min(hybrid_speedups_vs_dense),
            "median_speedup_vs_dense": _median(hybrid_speedups_vs_dense),
            "max_speedup_vs_dense": max(hybrid_speedups_vs_dense),
            "selected_route_counts": hybrid_selected_counts,
            "orin_256_k128_low_bw_resolution": orin_edge_resolutions,
        },
        "nominal_crossover_points": crossover_points,
        "pareto_1024_summary": pareto_summary,
        "cells": sweep_rows,
    }


def run_fused_qkv_roofline_comparison(
    rows: int = 1024,
    cols: int = 1024,
    k_values: List[int] | None = None,
    assumptions: RouteWorkloadAssumptions = RouteWorkloadAssumptions(),
) -> List[Dict[str, Any]]:
    """
    H11b 3-Projection Fused QKV Shared-X Roofline Comparison (HYPOTHETICAL_GPU_SIMULATION).
    Compares 3x Separate GEMM (3x SparseCSR_Fused1K) vs 1-Kernel Fused QKV Shared-X
    across edge_orin_class, datacenter_a100_class, and datacenter_h100_class at
    1024x1024, K in [16, 64, 128].
    """
    if k_values is None:
        k_values = [16, 64, 128]
    results: List[Dict[str, Any]] = []

    for pname in ("edge_orin_class", "datacenter_a100_class", "datacenter_h100_class"):
        profile = HARDWARE_PROFILES[pname]
        for k in k_values:
            single_csr = simulate_route(
                profile, "SparseCSR_Fused1K", rows, cols, k,
                launch_mult=1.0, sparse_bw_efficiency=0.50, assumptions=assumptions,
            )
            single_dense = simulate_route(
                profile, "Dense", rows, cols, k,
                launch_mult=1.0, sparse_bw_efficiency=0.50, assumptions=assumptions,
            )

            separate_3x_us = 3.0 * single_csr["total_time_us"]
            dense_3x_us = 3.0 * single_dense["total_time_us"]

            # 1-Kernel Fused QKV Shared-X:
            #   - 1 kernel launch (saves 2 * launch_us)
            #   - X_tile loaded into SMEM ONCE per CTA -> exact 3.0x X traffic cut
            #   - 3x weight matrices (Wq, Wk, Wv), 3x outputs (Yq, Yk, Yv), 3x sparse MACs
            nnz = max(1.0, rows * cols * assumptions.sparse_density)
            a_bytes_single = nnz * 3.0 + (rows + 1) * 4.0
            x_bytes = float(cols * k)
            y_bytes_single = float(rows * k * 4)

            tiles_m = max(1, math.ceil(rows / 64))
            m_tiles_per_cta = select_fused_sparse_csr_m_tiles_per_cta(rows, k, profile.sm_count)
            grid_y_eff = max(1, math.ceil(tiles_m / m_tiles_per_cta))

            shared_x_total_bytes = x_bytes * float(grid_y_eff)
            separate_x_total_bytes = 3.0 * shared_x_total_bytes

            cold_bytes_fused = 3.0 * a_bytes_single + x_bytes + 3.0 * y_bytes_single
            replicated_x_bytes_fused = x_bytes * float(max(0, grid_y_eff - 1))
            total_bytes_fused = cold_bytes_fused + replicated_x_bytes_fused
            total_ops_fused = 3.0 * (2.0 * nnz * k)

            bw_eff = 0.55 * 0.85 + 0.45 * 0.50
            locality = 0.86
            reg_smem_factor = 0.84
            occ = _sm_wave_occupancy(grid_y_eff * 64, k, profile.sm_count, 64, 64, reg_smem_factor)
            peak_tops = profile.cuda_int8_tops * 0.82
            working_set_fused = 3.0 * a_bytes_single + x_bytes

            cold_l2_hit = _estimate_l2_hit_rate(working_set_fused, profile.l2_size_mb, locality)
            x_l2_hit = _estimate_l2_hit_rate(x_bytes, profile.l2_size_mb, 0.98)
            hbm_b = cold_bytes_fused * (1.0 - cold_l2_hit) + replicated_x_bytes_fused * (1.0 - x_l2_hit)
            l2_b = total_bytes_fused - hbm_b

            eff_hbm_bw_gbps = max(1e-6, profile.hbm_bw_gbps * bw_eff)
            eff_l2_bw_gbps = max(1e-6, profile.l2_bw_gbps * bw_eff)
            mem_time_us = (hbm_b / (eff_hbm_bw_gbps * 1e3)) + (l2_b / (eff_l2_bw_gbps * 1e3))
            compute_time_us = total_ops_fused / (max(1e-6, peak_tops * occ) * 1e6)
            fused_qkv_us = profile.launch_us + max(mem_time_us, compute_time_us)

            results.append({
                "simulation_label": SIMULATION_LABEL,
                "profile": pname,
                "shape": f"{rows}x{cols}",
                "k": k,
                "m_tiles_per_cta": m_tiles_per_cta,
                "separate_3x_gemm_us": round(separate_3x_us, 4),
                "fused_qkv_shared_x_us": round(fused_qkv_us, 4),
                "dense_3x_gemm_us": round(dense_3x_us, 4),
                "speedup_fused_qkv_vs_3x_separate": round(separate_3x_us / fused_qkv_us, 3),
                "speedup_fused_qkv_vs_3x_dense": round(dense_3x_us / fused_qkv_us, 3),
                "shared_x_bytes": int(round(shared_x_total_bytes)),
                "separate_x_bytes": int(round(separate_x_total_bytes)),
                "x_traffic_reduction_ratio": round(separate_x_total_bytes / shared_x_total_bytes, 3),
                "launch_overhead_saved_us": round(2.0 * profile.launch_us, 2),
            })

    return results


def run_transformer_block_roofline(
    shapes: List[Tuple[int, int]] | None = None,
    k_values: List[int] | None = None,
    assumptions: RouteWorkloadAssumptions = RouteWorkloadAssumptions(),
) -> List[Dict[str, Any]]:
    """
    H12b Section 7: Full 7-GEMM Transformer Decoder Block Roofline (HYPOTHETICAL_GPU_SIMULATION).
    Models a complete 7-projection Transformer decoder block:
      1. QKV Fused Shared-X (3 projections, 1 launch, SparseCSR_Fused1K + int8_t epilogue)
      2. O_proj (1 projection, 1 launch, BytePlane_Fused1K + int8_t epilogue)
      3. Gate/Up Fused Shared-X (2 projections, 1 launch, ExactLowRank_Fused1K_Persistent + int8_t epilogue)
      4. Down_proj (1 projection, 1 launch, SparseCSR_Fused1K consuming int8_t intermediate)
    Total: 4 fused kernel launches vs 7x Dense INT8 Tensor Core GEMM launches across
    edge_orin_class, datacenter_a100_class, and datacenter_h100_class at
    1024x1024 and 4096x4096, K in [1, 16, 64, 128].

    ALL NUMBERS ARE HYPOTHETICAL_GPU_SIMULATION ANALYTICAL ESTIMATES (NOT physical GPU measurements).
    """
    if shapes is None:
        shapes = [(1024, 1024), (4096, 4096)]
    if k_values is None:
        k_values = [1, 16, 64, 128]

    results: List[Dict[str, Any]] = []
    for pname in ("edge_orin_class", "datacenter_a100_class", "datacenter_h100_class"):
        profile = HARDWARE_PROFILES[pname]
        for rows, cols in shapes:
            for k in k_values:
                dense_single = simulate_route(
                    profile, "Dense", rows, cols, k,
                    launch_mult=1.0, sparse_bw_efficiency=0.50, assumptions=assumptions,
                )
                dense_7x_us = 7.0 * dense_single["total_time_us"]

                x_bytes = float(cols * k)
                y_i8_bytes = float(rows * k)  # Epilogue-fused int8_t activation writeback (1 B/elem)
                tiles_m = max(1, math.ceil(rows / 64))

                # 1) QKV Fused Shared-X (3 projections -> 1 launch, SparseCSR_Fused1K + int8_t epilogue)
                nnz = max(1.0, rows * cols * assumptions.sparse_density)
                csr_a_single = nnz * 3.0 + (rows + 1) * 4.0
                csr_mt = select_fused_sparse_csr_m_tiles_per_cta(rows, k, profile.sm_count)
                csr_gy = max(1, math.ceil(tiles_m / csr_mt))
                qkv_cold = 3.0 * csr_a_single + x_bytes + 3.0 * y_i8_bytes
                qkv_rep_x = x_bytes * float(max(0, csr_gy - 1))
                qkv_total_b = qkv_cold + qkv_rep_x
                qkv_ops = 3.0 * (2.0 * nnz * k)
                qkv_bw_eff = 0.55 * 0.85 + 0.45 * 0.50
                qkv_occ = _sm_wave_occupancy(csr_gy * 64, k, profile.sm_count, 64, 64, 0.84)
                qkv_peak = profile.cuda_int8_tops * 0.82
                qkv_cold_l2 = _estimate_l2_hit_rate(3.0 * csr_a_single + x_bytes, profile.l2_size_mb, 0.86)
                qkv_x_l2 = _estimate_l2_hit_rate(x_bytes, profile.l2_size_mb, 0.98)
                qkv_hbm = qkv_cold * (1.0 - qkv_cold_l2) + qkv_rep_x * (1.0 - qkv_x_l2)
                qkv_l2 = qkv_total_b - qkv_hbm
                qkv_mem_us = (
                    qkv_hbm / (max(1e-6, profile.hbm_bw_gbps * qkv_bw_eff) * 1e3)
                    + qkv_l2 / (max(1e-6, profile.l2_bw_gbps * qkv_bw_eff) * 1e3)
                )
                qkv_comp_us = qkv_ops / (max(1e-6, qkv_peak * qkv_occ) * 1e6)
                qkv_us = profile.launch_us + max(qkv_mem_us, qkv_comp_us)

                # 2) O_proj (1 projection -> 1 launch, BytePlane_Fused1K + int8_t epilogue)
                dense_a_bytes = float(rows * cols)
                dense_macs = float(rows * cols * k)
                bp_a_bytes = dense_a_bytes * assumptions.byteplane_dense_frac
                bp_mt = select_fused_byteplane_m_tiles_per_cta(rows, k, profile.sm_count)
                bp_gy = max(1, math.ceil(tiles_m / bp_mt))
                bp_cold = bp_a_bytes + x_bytes + y_i8_bytes
                bp_rep_x = x_bytes * float(max(0, bp_gy - 1))
                bp_total_b = bp_cold + bp_rep_x
                bp_low_ops = 2.0 * dense_macs * assumptions.byteplane_dense_frac
                bp_const_ops = (
                    float(bp_gy) * (cols * k * (1.0 - assumptions.byteplane_dense_frac))
                    + 2.0 * rows * k
                )
                bp_ops = bp_low_ops + bp_const_ops
                bp_bw_eff = 0.84
                bp_occ = _sm_wave_occupancy(bp_gy * 64, k, profile.sm_count, 64, 64, 0.86)
                bp_low_tops = profile.tensor_int8_tops * _tensor_core_k_efficiency(k) * 0.86
                bp_const_tops = profile.cuda_int8_tops * 0.90
                bp_peak = bp_ops / (bp_low_ops / bp_low_tops + max(bp_const_ops, 1.0) / bp_const_tops)
                bp_cold_l2 = _estimate_l2_hit_rate(bp_a_bytes + x_bytes, profile.l2_size_mb, 0.90)
                bp_x_l2 = _estimate_l2_hit_rate(x_bytes, profile.l2_size_mb, 0.98)
                bp_hbm = bp_cold * (1.0 - bp_cold_l2) + bp_rep_x * (1.0 - bp_x_l2)
                bp_l2 = bp_total_b - bp_hbm
                bp_mem_us = (
                    bp_hbm / (max(1e-6, profile.hbm_bw_gbps * bp_bw_eff) * 1e3)
                    + bp_l2 / (max(1e-6, profile.l2_bw_gbps * bp_bw_eff) * 1e3)
                )
                bp_comp_us = bp_ops / (max(1e-6, bp_peak * bp_occ) * 1e6)
                o_proj_us = profile.launch_us + max(bp_mem_us, bp_comp_us)

                # 3) Gate/Up Fused Shared-X (2 projections -> 1 launch, ExactLowRank_Fused1K_Persistent + int8_t epilogue)
                r = min(assumptions.lowrank_rank, rows, cols)
                nnz_res = max(0.0, rows * cols * assumptions.lowrank_residual_density)
                u_bytes = float(rows * r)
                v_bytes = float(r * cols)
                res_bytes = nnz_res * 3.0 + (rows + 1) * 4.0
                lr_a_single = u_bytes + v_bytes + res_bytes
                lr_mt = select_fused_lowrank_m_tiles_per_cta(rows, k, profile.sm_count)
                lr_gy = max(1, math.ceil(tiles_m / lr_mt))
                gu_cold = 2.0 * lr_a_single + x_bytes + 2.0 * y_i8_bytes
                gu_rep_vx = (2.0 * v_bytes + x_bytes) * float(max(0, lr_gy - 1))
                gu_total_b = gu_cold + gu_rep_vx
                gu_proj_ops = 2.0 * (2.0 * float(lr_gy * r * cols * k))
                gu_recon_ops = 2.0 * (2.0 * float(rows * r * k))
                gu_lr_ops = gu_proj_ops + gu_recon_ops
                gu_res_ops = 2.0 * (2.0 * nnz_res * k)
                gu_ops = gu_lr_ops + gu_res_ops
                gu_bw_eff = 0.72 * 0.85 + 0.15 * 0.50
                gu_occ = _sm_wave_occupancy(lr_gy * 64, k, profile.sm_count, 64, 64, 0.88)
                gu_lr_tops = (
                    profile.tensor_int8_tops * _tensor_core_k_efficiency(k) * 0.65
                    if k >= 8 else profile.cuda_int8_tops * 0.85
                )
                gu_res_tops = profile.cuda_int8_tops * 0.70
                gu_peak = gu_ops / (gu_lr_ops / gu_lr_tops + max(gu_res_ops, 1.0) / gu_res_tops)
                gu_cold_l2 = _estimate_l2_hit_rate(2.0 * lr_a_single + x_bytes, profile.l2_size_mb, 0.92)
                gu_vx_l2 = _estimate_l2_hit_rate(2.0 * v_bytes + x_bytes, profile.l2_size_mb, 0.98)
                gu_hbm = gu_cold * (1.0 - gu_cold_l2) + gu_rep_vx * (1.0 - gu_vx_l2)
                gu_l2 = gu_total_b - gu_hbm
                gu_mem_us = (
                    gu_hbm / (max(1e-6, profile.hbm_bw_gbps * gu_bw_eff) * 1e3)
                    + gu_l2 / (max(1e-6, profile.l2_bw_gbps * gu_bw_eff) * 1e3)
                )
                gu_comp_us = gu_ops / (max(1e-6, gu_peak * gu_occ) * 1e6)
                gate_up_us = profile.launch_us + max(gu_mem_us, gu_comp_us)

                # 4) Down_proj (1 projection -> 1 launch, SparseCSR_Fused1K consuming int8_t intermediate)
                down_rec = simulate_route(
                    profile, "SparseCSR_Fused1K", rows, cols, k,
                    launch_mult=1.0, sparse_bw_efficiency=0.50, assumptions=assumptions,
                )
                down_proj_us = down_rec["total_time_us"]

                fused_block_us = qkv_us + o_proj_us + gate_up_us + down_proj_us
                speedup_vs_7x_dense = round(dense_7x_us / fused_block_us, 3)

                # Intermediate activation writeback savings across the 6 epilogue-fused projections
                unfused_inter_i64_bytes = int(6 * rows * k * 8)
                fused_inter_i8_bytes = int(6 * rows * k * 1)

                results.append({
                    "simulation_label": SIMULATION_LABEL,
                    "profile": pname,
                    "shape": f"{rows}x{cols}",
                    "k": k,
                    "qkv_fused_us": round(qkv_us, 4),
                    "o_proj_us": round(o_proj_us, 4),
                    "gate_up_fused_us": round(gate_up_us, 4),
                    "down_proj_us": round(down_proj_us, 4),
                    "fused_7gemm_block_us": round(fused_block_us, 4),
                    "dense_7gemm_block_us": round(dense_7x_us, 4),
                    "speedup_vs_7x_dense": speedup_vs_7x_dense,
                    "fused_kernel_launches": 4,
                    "dense_kernel_launches": 7,
                    "launch_overhead_saved_us": round(3.0 * profile.launch_us, 2),
                    "unfused_intermediate_i64_bytes": unfused_inter_i64_bytes,
                    "fused_intermediate_i8_bytes": fused_inter_i8_bytes,
                    "epilogue_writeback_reduction_vs_i64": 8.0,
                })

    return results



def run_long_context_decode_roofline(
    seq_lengths: List[int] | None = None,
    d_model: int = 4096,
    k_values: List[int] | None = None,
    assumptions: RouteWorkloadAssumptions = RouteWorkloadAssumptions(),
) -> Dict[str, Any]:
    """
    H13b Section 8: Long-Context End-to-End LLM Decode Roofline (7-GEMM Weights +
    Flash-Compressed KV-Cache) across L in [1024, 4096, 16384, 32768], d_model = 4096,
    K = 1 (single-token autoregressive decode) and K = 16 (batched decode), on
    edge_orin_class, datacenter_a100_class, and datacenter_h100_class.

    Compares:
      - Dense 7-GEMM + Dense INT8 KV-Cache (2-pass unfused score matrix round-trip)
      - Fused Compressed 7-GEMM + Flash-Compressed KV-Cache (ExactLowRank r=16 +
        2% sparse residual for K, 90%-sparse CSR for V^T, zero score-matrix HBM
        writeback, 1-kernel fused CTA)

    ALL NUMBERS ARE HYPOTHETICAL_GPU_SIMULATION ANALYTICAL ESTIMATES (NOT physical GPU).
    """
    if seq_lengths is None:
        seq_lengths = [1024, 4096, 16384, 32768]
    if k_values is None:
        k_values = [1, 16]

    # Reuse Section 7 7-GEMM weight block latencies at 4096x4096 for exact consistency.
    block_rows = run_transformer_block_roofline(
        shapes=[(d_model, d_model)],
        k_values=k_values,
        assumptions=assumptions,
    )
    block_idx: Dict[Tuple[str, int], Dict[str, Any]] = {
        (r["profile"], r["k"]): r for r in block_rows
    }

    n_heads = 32
    d_head = d_model // n_heads
    kv_k_rank = 16
    kv_k_res_density = 0.02
    kv_v_density = 0.10  # 90%-sparse V^T

    rows_out: List[Dict[str, Any]] = []
    kv_wins = 0
    e2e_wins = 0
    kv_speedups: List[float] = []
    e2e_speedups: List[float] = []

    for pname in ("edge_orin_class", "datacenter_a100_class", "datacenter_h100_class"):
        profile = HARDWARE_PROFILES[pname]
        for seq_len in seq_lengths:
            for k in k_values:
                blk = block_idx[(pname, k)]
                dense_7gemm_us = float(blk["dense_7gemm_block_us"])
                fused_7gemm_us = float(blk["fused_7gemm_block_us"])

                # --------------------------------------------------------------
                # Baseline: Dense INT8 KV-Cache (2-pass: S = K*Q^T, O = V^T*P)
                # --------------------------------------------------------------
                dense_k_bytes = float(seq_len * d_model)
                dense_v_bytes = float(seq_len * d_model)
                q_bytes = float(d_model * k)
                # 2-pass score matrix HBM round-trip (write + read INT32 scores across n_heads)
                score_roundtrip_bytes = 2.0 * float(n_heads * seq_len * k * 4)
                out_bytes = float(d_model * k * 4)

                dense_kv_total_bytes = (
                    dense_k_bytes + dense_v_bytes + q_bytes + score_roundtrip_bytes + out_bytes
                )
                dense_kv_working_set = dense_k_bytes + dense_v_bytes + q_bytes + 0.5 * score_roundtrip_bytes
                dense_kv_l2_hit = _estimate_l2_hit_rate(dense_kv_working_set, profile.l2_size_mb, 0.85)
                dense_kv_hbm = dense_kv_total_bytes * (1.0 - dense_kv_l2_hit)
                dense_kv_l2 = dense_kv_total_bytes * dense_kv_l2_hit
                dense_kv_bw_eff = 0.85
                dense_kv_mem_us = (
                    dense_kv_hbm / (max(1e-6, profile.hbm_bw_gbps * dense_kv_bw_eff) * 1e3)
                    + dense_kv_l2 / (max(1e-6, profile.l2_bw_gbps * dense_kv_bw_eff) * 1e3)
                )
                dense_kv_ops = 2.0 * (2.0 * float(seq_len * d_model * k))
                dense_kv_occ = _sm_wave_occupancy(n_heads * 64, k, profile.sm_count, 64, 64, 0.90)
                dense_kv_peak = profile.tensor_int8_tops * _tensor_core_k_efficiency(k)
                dense_kv_comp_us = dense_kv_ops / (max(1e-6, dense_kv_peak * dense_kv_occ) * 1e6)
                # 2 kernel launches + 1 inter-kernel sync for 2-pass QK^T -> P*V
                dense_kv_us = (2.0 * profile.launch_us + profile.sync_us) + max(
                    dense_kv_mem_us, dense_kv_comp_us
                )

                # --------------------------------------------------------------
                # H13b: 1-Kernel Flash-Compressed KV-Cache
                #   - K: ExactLowRank r=16 + 2% sparse residual
                #   - V^T: 90%-sparse SparseCSR (10% density)
                #   - 0 global score-matrix HBM writeback (p_i8 stays in SMEM)
                #   - 1 kernel launch, 0 inter-kernel syncs
                # --------------------------------------------------------------
                uk_bytes = float(n_heads * seq_len * kv_k_rank)
                vk_bytes = float(n_heads * d_head * kv_k_rank)
                nnz_rk = float(seq_len * d_model) * kv_k_res_density
                rk_bytes = nnz_rk * 3.0 + float(n_heads * (seq_len + 1) * 4)
                k_comp_bytes = uk_bytes + vk_bytes + rk_bytes

                nnz_vt = float(seq_len * d_model) * kv_v_density
                vt_comp_bytes = nnz_vt * 3.0 + float(d_model * 4)

                fused_kv_total_bytes = k_comp_bytes + vt_comp_bytes + q_bytes + out_bytes
                fused_kv_working_set = k_comp_bytes + vt_comp_bytes + q_bytes
                fused_kv_l2_hit = _estimate_l2_hit_rate(fused_kv_working_set, profile.l2_size_mb, 0.90)
                fused_kv_hbm = fused_kv_total_bytes * (1.0 - fused_kv_l2_hit)
                fused_kv_l2 = fused_kv_total_bytes * fused_kv_l2_hit
                fused_kv_bw_eff = 0.72 * 0.85 + 0.15 * 0.50
                fused_kv_mem_us = (
                    fused_kv_hbm / (max(1e-6, profile.hbm_bw_gbps * fused_kv_bw_eff) * 1e3)
                    + fused_kv_l2 / (max(1e-6, profile.l2_bw_gbps * fused_kv_bw_eff) * 1e3)
                )

                lr_kv_ops = 2.0 * float(n_heads * kv_k_rank * (d_head + seq_len) * k)
                sp_kv_ops = 2.0 * (nnz_rk + nnz_vt) * float(k)
                fused_kv_ops = lr_kv_ops + sp_kv_ops
                fused_kv_occ = _sm_wave_occupancy(n_heads * 64, k, profile.sm_count, 64, 64, 0.86)
                lr_tops = (
                    profile.tensor_int8_tops * _tensor_core_k_efficiency(k) * 0.65
                    if k >= 8 else profile.cuda_int8_tops * 0.85
                )
                sp_tops = profile.cuda_int8_tops * 0.78
                fused_kv_peak = fused_kv_ops / (lr_kv_ops / lr_tops + max(sp_kv_ops, 1.0) / sp_tops)
                fused_kv_comp_us = fused_kv_ops / (max(1e-6, fused_kv_peak * fused_kv_occ) * 1e6)
                fused_kv_us = profile.launch_us + max(fused_kv_mem_us, fused_kv_comp_us)

                dense_e2e_us = dense_7gemm_us + dense_kv_us
                fused_e2e_us = fused_7gemm_us + fused_kv_us

                kv_sp = round(dense_kv_us / fused_kv_us, 3)
                e2e_sp = round(dense_e2e_us / fused_e2e_us, 3)
                kv_speedups.append(kv_sp)
                e2e_speedups.append(e2e_sp)
                if fused_kv_us < dense_kv_us:
                    kv_wins += 1
                if fused_e2e_us < dense_e2e_us:
                    e2e_wins += 1

                rows_out.append({
                    "simulation_label": SIMULATION_LABEL,
                    "profile": pname,
                    "seq_len": seq_len,
                    "d_model": d_model,
                    "k": k,
                    "dense_7gemm_us": round(dense_7gemm_us, 4),
                    "fused_7gemm_us": round(fused_7gemm_us, 4),
                    "dense_kv_us": round(dense_kv_us, 4),
                    "fused_kv_us": round(fused_kv_us, 4),
                    "dense_e2e_us": round(dense_e2e_us, 4),
                    "fused_e2e_us": round(fused_e2e_us, 4),
                    "kv_speedup": kv_sp,
                    "e2e_speedup": e2e_sp,
                    "avoided_score_roundtrip_bytes": int(round(score_roundtrip_bytes)),
                    "zero_score_hbm_writeback": True,
                })

    total_cells = len(rows_out)
    return {
        "simulation_label": SIMULATION_LABEL,
        "d_model": d_model,
        "seq_lengths": seq_lengths,
        "k_values": k_values,
        "total_cells": total_cells,
        "kv_wins": kv_wins,
        "e2e_wins": e2e_wins,
        "kv_min_speedup": min(kv_speedups),
        "kv_median_speedup": _median(kv_speedups),
        "kv_max_speedup": max(kv_speedups),
        "e2e_min_speedup": min(e2e_speedups),
        "e2e_median_speedup": _median(e2e_speedups),
        "e2e_max_speedup": max(e2e_speedups),
        "rows": rows_out,
    }

def format_markdown_summary(
    baseline: List[Dict[str, Any]],
    sensitivity: Dict[str, Any],
    qkv_comparison: List[Dict[str, Any]] | None = None,
    transformer_block: List[Dict[str, Any]] | None = None,
    long_context_decode: Dict[str, Any] | None = None,
) -> str:
    compressed_routes = [r for r in ROUTES if r != "Dense"]
    lines: List[str] = []
    lines.append(f"# [{SIMULATION_LABEL}] GPU Roofline & Sensitivity Evaluator (H7c / H8a / H9b / H10b / H11b / H12b / H13b)")
    lines.append("")
    lines.append(
        "> **Disclaimer (`HYPOTHETICAL_GPU_SIMULATION`)**: All latencies, "
        "speedups, and crossover points below are analytical roofline model "
        "estimates, NOT physical GPU hardware measurements."
    )
    lines.append("")
    lines.append("## 1. Baseline Speedup vs Dense INT8 Tensor Core GEMM (1024x1024, nominal launch=1.0x, sparse_bw=0.50)")
    lines.append("")
    lines.append(
        "| Profile | K | Dense (us) | SparseCSR | SparseCSR_Fused1K | ExactLowRank (2K) | Fused1K | Fused1K_Persistent | BytePlane | BytePlane_Fused1K | Direct | Dictionary | Winner |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")

    # Index baseline by (profile, rows, cols, k, route)
    idx: Dict[Tuple[str, int, int, int, str], Dict[str, Any]] = {
        (r["profile"], r["rows"], r["cols"], r["k"], r["route"]): r
        for r in baseline
    }
    for pname in HARDWARE_PROFILES:
        for k in DEFAULT_K_VALUES:
            d = idx[(pname, 1024, 1024, k, "Dense")]
            vals = {}
            best_r, best_sp = "Dense", 1.0
            for rt in compressed_routes:
                sp = idx[(pname, 1024, 1024, k, rt)]["speedup_vs_dense"]
                vals[rt] = sp
                if sp > best_sp:
                    best_sp = sp
                    best_r = rt
            lines.append(
                f"| {pname} | {k} | {d['total_time_us']:.2f} | "
                f"{vals['SparseCSR']:.2f}x | {vals['SparseCSR_Fused1K']:.2f}x | {vals['ExactLowRank']:.2f}x | "
                f"{vals['ExactLowRank_Fused1K']:.2f}x | {vals['ExactLowRank_Fused1K_Persistent']:.2f}x | "
                f"{vals['BytePlane']:.2f}x | {vals['BytePlane_Fused1K']:.2f}x | {vals['Direct']:.2f}x | "
                f"{vals['Dictionary']:.2f}x | {best_r} ({best_sp:.2f}x) |"
            )

    lines.append("")
    lines.append("## 2. Sensitivity Sweep Win Rates vs Dense Tensor Cores (324 total cells)")
    lines.append("")
    lines.append("| Route | Cells Beating Dense | Win Rate | 1024x1024 Orin Win K | 1024x1024 A100 Win K | 1024x1024 H100 Win K |")
    lines.append("|---|---:|---:|---|---|---|")

    pareto_idx = {
        (p["profile"], p["route"]): p for p in sensitivity["pareto_1024_summary"]
    }
    total_cells = sensitivity["total_sweep_cells"]
    for rt in compressed_routes:
        wins = sensitivity["win_counts_vs_dense"][rt]
        rate = sensitivity["win_rates_vs_dense"][rt] * 100.0
        orin_k = pareto_idx[("edge_orin_class", rt)]["nominal_winning_K"]
        a100_k = pareto_idx[("datacenter_a100_class", rt)]["nominal_winning_K"]
        h100_k = pareto_idx[("datacenter_h100_class", rt)]["nominal_winning_K"]
        lines.append(
            f"| {rt} | {wins}/{total_cells} | {rate:.1f}% | "
            f"{orin_k or 'none'} | {a100_k or 'none'} | {h100_k or 'none'} |"
        )

    lines.append("")
    lines.append("## 3. Launch & Sparse-BW Sensitivity Snapshot (1024x1024, K=1 vs K=128)")
    lines.append("")
    lines.append("| Profile | K | launch_mult | sparse_bw_eff | Dense (us) | SparseCSR | Direct | BytePlane | Best Route |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for cell in sensitivity["cells"]:
        if cell["shape"] == "1024x1024" and cell["k"] in (1, 128) and (
            (cell["launch_mult"] == 0.5 and cell["sparse_bw_efficiency"] == 0.75)
            or (cell["launch_mult"] == 2.0 and cell["sparse_bw_efficiency"] == 0.25)
        ):
            sps = cell["speedups_vs_dense"]
            lines.append(
                f"| {cell['profile']} | {cell['k']} | {cell['launch_mult']:.1f}x | "
                f"{cell['sparse_bw_efficiency']:.2f} | {cell['dense_us']:.2f} | "
                f"{sps['SparseCSR']:.2f}x | {sps['Direct']:.2f}x | "
                f"{sps['BytePlane']:.2f}x | {cell['best_route']} ({cell['best_speedup_vs_dense']:.2f}x) |"
            )

    f1k = sensitivity["fused1k_vs_2k_summary"]
    pers = sensitivity["fused1k_persistent_summary"]
    lr2k_wins = sensitivity["win_counts_vs_dense"]["ExactLowRank"]
    lr1k_wins = sensitivity["win_counts_vs_dense"]["ExactLowRank_Fused1K"]
    lrp_wins = sensitivity["win_counts_vs_dense"]["ExactLowRank_Fused1K_Persistent"]
    lr2k_rate = sensitivity["win_rates_vs_dense"]["ExactLowRank"] * 100.0
    lr1k_rate = sensitivity["win_rates_vs_dense"]["ExactLowRank_Fused1K"] * 100.0
    lrp_rate = sensitivity["win_rates_vs_dense"]["ExactLowRank_Fused1K_Persistent"] * 100.0

    lines.append("")
    lines.append(
        f"## 4. [{SIMULATION_LABEL}] ExactLowRank (2K) vs Fused1K (H8a) vs Fused1K_Persistent (H9b) Across All 324 Cells"
    )
    lines.append("")
    lines.append(
        f"- **Fused1K (H8a) vs 2-Kernel**: Fused1K beats 2K in "
        f"**{f1k['fused1k_wins_vs_2k']}/{f1k['total_cells']}** cells "
        f"({f1k['fused1k_win_rate_vs_2k'] * 100.0:.1f}%), speedup "
        f"**{f1k['min_speedup_vs_2k']:.2f}x – {f1k['max_speedup_vs_2k']:.2f}x** "
        f"(median **{f1k['median_speedup_vs_2k']:.2f}x**)."
    )
    lines.append(
        f"- **Fused1K_Persistent (H9b) vs Fused1K (H8a)**: Persistent beats Fused1K in "
        f"**{pers['wins_vs_fused1k']}/{pers['total_cells']}** cells "
        f"({pers['win_rate_vs_fused1k'] * 100.0:.1f}%, ties: {pers['ties_vs_fused1k']}), speedup "
        f"**{pers['min_speedup_vs_fused1k']:.2f}x – {pers['max_speedup_vs_fused1k']:.2f}x** "
        f"(median **{pers['median_speedup_vs_fused1k']:.2f}x**)."
    )
    lines.append(
        f"- **Fused1K_Persistent (H9b) vs 2-Kernel**: Persistent beats 2K in "
        f"**{pers['wins_vs_2k']}/{pers['total_cells']}** cells "
        f"({pers['win_rate_vs_2k'] * 100.0:.1f}%), speedup "
        f"**{pers['min_speedup_vs_2k']:.2f}x – {pers['max_speedup_vs_2k']:.2f}x** "
        f"(median **{pers['median_speedup_vs_2k']:.2f}x**)."
    )
    lines.append(
        f"- **Win rate vs Dense Tensor Cores (324 cells)**: "
        f"ExactLowRank (2K) = **{lr2k_wins}/{total_cells} ({lr2k_rate:.1f}%)** -> "
        f"Fused1K (H8a) = **{lr1k_wins}/{total_cells} ({lr1k_rate:.1f}%)** -> "
        f"Fused1K_Persistent (H9b) = **{lrp_wins}/{total_cells} ({lrp_rate:.1f}%)**."
    )
    lines.append("")
    lines.append(
        "| Profile | Shape | K | m_tiles | gy_eff | 2K (us) | Fused1K (us) | Persistent (us) | Pers / F1K | F1K vs Dense | Pers vs Dense |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cell in sensitivity["cells"]:
        if cell["launch_mult"] == 1.0 and cell["sparse_bw_efficiency"] == 0.50:
            sps = cell["speedups_vs_dense"]
            lines.append(
                f"| {cell['profile']} | {cell['shape']} | {cell['k']} | "
                f"{cell['persistent_m_tiles_per_cta']} | {cell['persistent_grid_y_eff']} | "
                f"{cell['exact_lowrank_2k_us']:.2f} | {cell['exact_lowrank_fused1k_us']:.2f} | "
                f"{cell['exact_lowrank_fused1k_persistent_us']:.2f} | "
                f"{cell['persistent_speedup_vs_fused1k']:.2f}x | "
                f"{sps['ExactLowRank_Fused1K']:.2f}x | {sps['ExactLowRank_Fused1K_Persistent']:.2f}x |"
            )


    bp_f1k = sensitivity["byteplane_fused1k_summary"]
    csr_f1k = sensitivity["sparse_csr_fused1k_summary"]
    hyb = sensitivity["hybrid_fused1k_auto_summary"]
    lines.append("")
    lines.append(
        f"## 5. [{SIMULATION_LABEL}] H10b/H11b BytePlane_Fused1K, SparseCSR_Fused1K & Unified 324-Cell Hybrid Auto-Dispatcher (Hybrid_Fused1K_Auto)"
    )
    lines.append("")
    lines.append(
        f"- **SparseCSR_Fused1K (H11b) vs Dense**: beats Dense in "
        f"**{csr_f1k['wins_vs_dense']}/{csr_f1k['total_cells']}** cells "
        f"({csr_f1k['win_rate_vs_dense'] * 100.0:.1f}%)."
    )
    lines.append(
        f"- **SparseCSR_Fused1K (H11b) vs SparseCSR**: beats baseline SparseCSR in "
        f"**{csr_f1k['wins_vs_sparse_csr']}/{csr_f1k['total_cells']}** cells "
        f"({csr_f1k['win_rate_vs_sparse_csr'] * 100.0:.1f}%, ties: {csr_f1k['ties_vs_sparse_csr']}), speedup "
        f"**{csr_f1k['min_speedup_vs_sparse_csr']:.2f}x – {csr_f1k['max_speedup_vs_sparse_csr']:.2f}x** "
        f"(median **{csr_f1k['median_speedup_vs_sparse_csr']:.2f}x**)."
    )
    lines.append("")
    lines.append(
        f"- **BytePlane_Fused1K vs Dense**: beats Dense in "
        f"**{bp_f1k['wins_vs_dense']}/{bp_f1k['total_cells']}** cells "
        f"({bp_f1k['win_rate_vs_dense'] * 100.0:.1f}%)."
    )
    lines.append(
        f"- **BytePlane_Fused1K vs BytePlane**: beats baseline BytePlane in "
        f"**{bp_f1k['wins_vs_byteplane']}/{bp_f1k['total_cells']}** cells "
        f"({bp_f1k['win_rate_vs_byteplane'] * 100.0:.1f}%, ties: {bp_f1k['ties_vs_byteplane']}), speedup "
        f"**{bp_f1k['min_speedup_vs_byteplane']:.2f}x – {bp_f1k['max_speedup_vs_byteplane']:.2f}x** "
        f"(median **{bp_f1k['median_speedup_vs_byteplane']:.2f}x**)."
    )
    lines.append(
        f"- **Hybrid_Fused1K_Auto vs Dense**: non-regressing in "
        f"**{hyb['non_regressing_vs_dense']}/{hyb['total_cells']}** cells "
        f"({hyb['non_regressing_rate_vs_dense'] * 100.0:.1f}%), strict wins in "
        f"**{hyb['strict_wins_vs_dense']}/{hyb['total_cells']}** cells "
        f"({hyb['strict_win_rate_vs_dense'] * 100.0:.1f}%, ties: {hyb['ties_with_dense']}), speedup "
        f"**{hyb['min_speedup_vs_dense']:.2f}x – {hyb['max_speedup_vs_dense']:.2f}x** "
        f"(median **{hyb['median_speedup_vs_dense']:.2f}x**)."
    )
    lines.append("")
    lines.append("| Hybrid Candidate Route | Selected Cells | Share |")
    lines.append("|---|---:|---:|")
    for cand in HYBRID_CANDIDATES:
        cnt = hyb["selected_route_counts"][cand]
        share = (cnt / float(hyb["total_cells"])) * 100.0
        lines.append(f"| {cand} | {cnt}/{hyb['total_cells']} | {share:.1f}% |")

    lines.append("")
    lines.append("### Edge-Case Resolution (`edge_orin_class`, 256x256, K=128, sparse_bw_eff=0.25)")
    lines.append("")
    lines.append("| launch_mult | Dense (us) | ExactLowRank_Fused1K_Persistent (us) | BytePlane_Fused1K (us) | Hybrid Selected | Hybrid (us) | Speedup vs Dense |")
    lines.append("|---:|---:|---:|---:|---|---:|---:|")
    for row in hyb["orin_256_k128_low_bw_resolution"]:
        lines.append(
            f"| {row['launch_mult']:.1f}x | {row['dense_us']:.2f} | "
            f"{row['exact_lowrank_fused1k_persistent_us']:.2f} | "
            f"{row['byteplane_fused1k_us']:.2f} | "
            f"{row['hybrid_selected_route']} | {row['hybrid_us']:.2f} | "
            f"{row['hybrid_speedup_vs_dense']:.2f}x |"
        )

    if qkv_comparison:
        lines.append("")
        lines.append(
            f"## 6. [{SIMULATION_LABEL}] H11b 3-Projection Fused QKV Shared-X Roofline Comparison (1024x1024, K in [16, 64, 128])"
        )
        lines.append("")
        lines.append(
            f"> **{SIMULATION_LABEL}**: Analytical roofline estimates only (NOT physical GPU hardware measurements). "
            "Compares 3x Separate SparseCSR_Fused1K GEMMs vs 1-Kernel Fused QKV Shared-X (loading X_tile into SMEM once "
            "for all 3 projections, cutting X global traffic by 3.0x and eliminating 2 kernel launches)."
        )
        lines.append("")
        lines.append(
            "| Profile | K | 3x Separate GEMM (us) | Fused QKV Shared-X (us) | Speedup vs 3x Separate | X Traffic Cut | Launch Saved (us) | 3x Dense (us) | Fused QKV vs 3x Dense |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in qkv_comparison:
            lines.append(
                f"| {row['profile']} | {row['k']} | {row['separate_3x_gemm_us']:.2f} | "
                f"{row['fused_qkv_shared_x_us']:.2f} | {row['speedup_fused_qkv_vs_3x_separate']:.2f}x | "
                f"{row['x_traffic_reduction_ratio']:.1f}x | {row['launch_overhead_saved_us']:.1f} | "
                f"{row['dense_3x_gemm_us']:.2f} | {row['speedup_fused_qkv_vs_3x_dense']:.2f}x |"
            )


    if transformer_block:
        lines.append("")
        lines.append(
            f"## 7. [{SIMULATION_LABEL}] H12b Full 7-GEMM Transformer Decoder Block Roofline (1024x1024 & 4096x4096, K in [1, 16, 64, 128])"
        )
        lines.append("")
        lines.append(
            f"> **{SIMULATION_LABEL}**: Analytical roofline estimates only (NOT physical GPU hardware measurements). "
            "Models a full 7-projection Transformer block (QKV fused shared-X [SparseCSR_Fused1K] + O_proj [BytePlane_Fused1K] "
            "+ Gate/Up fused shared-X [ExactLowRank_Fused1K_Persistent] + Down_proj [SparseCSR_Fused1K]) with epilogue-fused "
            "int8_t activation writeback (8.0x writeback cut vs int64_t, 4 launches vs 7) compared against 7x Dense INT8 Tensor Cores."
        )
        lines.append("")
        lines.append(
            "| Profile | Shape | K | QKV (us) | O_proj (us) | Gate/Up (us) | Down (us) | Fused 7-GEMM (us) | 7x Dense (us) | Speedup vs 7x Dense |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in transformer_block:
            lines.append(
                f"| {row['profile']} | {row['shape']} | {row['k']} | "
                f"{row['qkv_fused_us']:.2f} | {row['o_proj_us']:.2f} | "
                f"{row['gate_up_fused_us']:.2f} | {row['down_proj_us']:.2f} | "
                f"{row['fused_7gemm_block_us']:.2f} | {row['dense_7gemm_block_us']:.2f} | "
                f"{row['speedup_vs_7x_dense']:.2f}x |"
            )

    if long_context_decode:
        lines.append("")
        lines.append(
            f"## 8. [{SIMULATION_LABEL}] H13b Long-Context End-to-End LLM Decode Roofline (7-GEMM Weights + Flash-Compressed KV-Cache, d_model={long_context_decode['d_model']}, L=1K..32K, K in [1, 16])"
        )
        lines.append("")
        lines.append(
            f"> **{SIMULATION_LABEL}**: Analytical roofline estimates only (NOT physical GPU hardware measurements). "
            "Compares Dense 7-GEMM + Dense INT8 KV-Cache (2-pass score round-trip) vs Fused Compressed 7-GEMM + "
            "1-Kernel Flash-Compressed KV-Cache (ExactLowRank r=16 + 2% sparse residual for K, 90%-sparse CSR for V^T, "
            "0 global score-matrix HBM writeback)."
        )
        lines.append("")
        lines.append(
            f"- **Overall Win Count**: KV-only wins = **{long_context_decode['kv_wins']}/{long_context_decode['total_cells']}** "
            f"(speedup **{long_context_decode['kv_min_speedup']:.2f}x – {long_context_decode['kv_max_speedup']:.2f}x**, "
            f"median **{long_context_decode['kv_median_speedup']:.2f}x**); "
            f"End-to-End Layer wins = **{long_context_decode['e2e_wins']}/{long_context_decode['total_cells']}** "
            f"(speedup **{long_context_decode['e2e_min_speedup']:.2f}x – {long_context_decode['e2e_max_speedup']:.2f}x**, "
            f"median **{long_context_decode['e2e_median_speedup']:.2f}x**)."
        )
        lines.append("")
        lines.append(
            "| Profile | L | K | Dense KV (us) | Fused KV (us) | KV Speedup | Dense E2E (us) | Fused E2E (us) | E2E Speedup |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in long_context_decode["rows"]:
            lines.append(
                f"| {row['profile']} | {row['seq_len']} | {row['k']} | "
                f"{row['dense_kv_us']:.2f} | {row['fused_kv_us']:.2f} | "
                f"{row['kv_speedup']:.2f}x | "
                f"{row['dense_e2e_us']:.2f} | {row['fused_e2e_us']:.2f} | "
                f"{row['e2e_speedup']:.2f}x |"
            )

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=f"[{SIMULATION_LABEL}] Multi-Profile Hypothetical GPU Roofline & Sensitivity Evaluator"
    )
    parser.add_argument(
        "--json",
        type=str,
        default="",
        help="Optional output path to write full JSON simulation report",
    )
    args = parser.parse_args()

    baseline = run_baseline_grid()
    sensitivity = run_sensitivity_sweep()
    qkv_comparison = run_fused_qkv_roofline_comparison()
    transformer_block = run_transformer_block_roofline()
    long_context_decode = run_long_context_decode_roofline()

    report = {
        "simulation_label": SIMULATION_LABEL,
        "disclaimer": (
            "HYPOTHETICAL_GPU_SIMULATION: analytical roofline and sensitivity "
            "model estimates only; not physical GPU hardware measurements."
        ),
        "hardware_profiles": {k: asdict(v) for k, v in HARDWARE_PROFILES.items()},
        "workload_assumptions": asdict(RouteWorkloadAssumptions()),
        "matrix_sizes": [f"{r}x{c}" for r, c in MATRIX_SIZES],
        "baseline_k_values": DEFAULT_K_VALUES,
        "sweep_parameters": {
            "launch_multipliers": SWEEP_LAUNCH_MULTIPLIERS,
            "sparse_bw_efficiencies": SWEEP_SPARSE_BW_EFFS,
            "batch_k": SWEEP_K_VALUES,
        },
        "baseline_grid": baseline,
        "sensitivity_sweep": sensitivity,
        "fused_qkv_roofline_comparison": qkv_comparison,
        "transformer_block_roofline": transformer_block,
        "long_context_decode_roofline": long_context_decode,
    }

    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(format_markdown_summary(baseline, sensitivity, qkv_comparison, transformer_block, long_context_decode))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
