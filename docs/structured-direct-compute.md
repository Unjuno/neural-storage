# Exact Sparse & Integer Low-Rank Direct Compute (Phase B.3 / C / D.7)

## 1. Motivation & Bottleneck Analysis

Prior to this change, `neural-storage` (`main` @ `4183d82`) supported three compute routes in `PreparedDispatch` (`Direct`, `Dictionary`, `Dense`):

1. **Bit-affine coordinate direct compute (`Direct`)** accelerates only address-ramp and periodic bit-threshold pages.
2. **Exact row dictionary (`Dictionary`)** accelerates only matrices with repeated identical rows.
3. **Dense fallback (`Dense`)** materializes all $M \times N$ bytes and executes all $M N K$ MACs.

Two major real-world tensor and OS classes therefore collapsed completely to `Raw` + `Dense`:
- **Sparse matrices** (pruned INT8 neural network weights, sparse OS page/capability tables) with distinct per-row sparsity patterns.
- **Low-rank and low-rank + sparse-outlier matrices** (INT8 LoRA adapters, factorized projections $A = U V^T + R$, separable kernels) whose rows are distinct linear combinations of a small integer basis.

This milestone adds:
- **Flat POD Device/Storage ABI** (`include/nse/structured_abi.h`): zero-pointer, `static_assert`-checked 64-byte `StructuredBlobHeader` (with dual header/payload CRC-32), 32-byte `SparseCsrDescriptor`, and 48-byte `LowRankDescriptor`, matching `docs/gpu-native-os-contract.md` Section 3.
- **Exact Sparse CSR (`SparseCsrMatrix`)** and **Exact Integer Low-Rank + Sparse Residual (`ExactLowRankMatrix`)** (`include/nse/structured_compute.h`) supporting exact signed `INT8 × INT8 → INT64` batched GEMM ($Y = A X$, $K \ge 1$) directly on compressed storage without dense materialization.
- **Unified 5-Route Batch-Aware `StructuredDispatch`** (`Direct`, `Dictionary`, `SparseCSR`, `ExactLowRank`, `Dense`) with strict `max_working_bytes` budget enforcement.
- **Hypothetical GPU GEMM & Tensor-Core Analytical Simulator (`simulate_structured_gemm`)** with HBM bandwidth, matrix dimension, batch size, and kernel-fusion sensitivity sweeps.

---

## 2. Mathematical Model & Formal Guarantees

### Variable, Domain, Type, and Unit Table

| Symbol | Meaning | Domain / Type | Unit |
|---|---|---|---|
| $M, N, K$ | Matrix rows, cols, batch columns | `uint32_t`, $\ge 1$ | elements (dimensionless) |
| $A$ | Stored matrix | $[-128, 127]^{M \times N}$ (`int8_t`) | dimensionless |
| $X$ | Input batch matrix | $[-128, 127]^{N \times K}$ (`int8_t`) | dimensionless |
| $Y$ | Exact output matrix | $\mathbb{Z}^{M \times K}$ (`int64_t`) | dimensionless |
| $r$ | Integer factor rank | `uint32_t`, $1 \le r \le 8$ | rank |
| $D$ | Common integer denominator | `int64_t`, $1 \le D \le 2^{30}$ | dimensionless |
| $U, V$ | Integer factors | $U \in \mathbb{Z}^{M \times r}$ (`int8/16/32`), $V \in \mathbb{Z}^{N \times r}$ (`int8/16`) | dimensionless |
| $R$ | Exact sparse residual | $R_{i,j} = A_{i,j} - \frac{1}{D}(U V^T)_{i,j} \in [-32767, 32767]$ | dimensionless |
| $\text{nnz}, \text{nnz}_R$ | Nonzero counts of $A$ or $R$ | `uint32_t`, $\le MN$ | elements |
| $S_{\text{blob}}$ | Complete serialized size (header + payload + dual CRC-32) | `uint64_t` | bytes (`B`) |

### Theorem 1 (Exactness of Factored Direct GEMM)
Suppose $D \in \mathbb{Z}_{>0}$ divides $(U V^T)_{i,j} = \sum_{t=0}^{r-1} U_{i,t} V_{j,t}$ for every $(i, j) \in [0, M) \times [0, N)$. Define $\hat{A}_{i,j} := \frac{1}{D}(U V^T)_{i,j} \in \mathbb{Z}$ and $R_{i,j} := A_{i,j} - \hat{A}_{i,j} \in \mathbb{Z}$. Then for any $X \in [-128, 127]^{N \times K}$:
$$D \cdot (\hat{A} X)_{i,k} = \sum_{j=0}^{N-1} (U V^T)_{i,j} X_{j,k} = \sum_{t=0}^{r-1} U_{i,t} \underbrace{\left(\sum_{j=0}^{N-1} V_{j,t} X_{j,k}\right)}_{Z_{t,k}} = (U Z)_{i,k}$$
Therefore $(U Z)_{i,k}$ is an exact integer multiple of $D$, and
$$(A X)_{i,k} = \frac{(U Z)_{i,k}}{D} + (R X)_{i,k}$$
holds bit-for-bit over $\mathbb{Z}$ with zero rounding error. The latent projection $Z = V^T X \in \mathbb{Z}^{r \times K}$ is computed once and reused across all $M$ output rows.

### Theorem 2 (Provable `int64_t` Overflow Safety)
Let $U_{\max} = \max_{i,t} |U_{i,t}|$ and $V_{\max} = \max_{j,t} |V_{j,t}|$. Since $|X_{j,k}| \le 128$:
$$|Z_{t,k}| \le 128 N V_{\max}, \qquad |(U Z)_{i,k}| \le 128 r N U_{\max} V_{\max}$$
Both `ExactLowRankMatrix::try_encode` and `ExactLowRankMatrix::deserialize` verify in `__int128` that $128 r N U_{\max} V_{\max} \le 2^{62}$, proving signed 64-bit integer overflow is impossible for all valid INT8 inputs $X$.

### Deterministic Pure-C++17 Factorization
1. **Method A (Exact Integer Bareiss Skeleton / CUR)**: Complete pivoting discovers $r$ pivot rows $P$ and columns $Q$. Exact `__int128` Bareiss determinants compute $\det(A_{P,Q})$ and $\operatorname{adj}(A_{P,Q})$, reduced by $\gcd$ to yield minimal $D \ge 1$, $U = A_{:,Q}\operatorname{adj}(A_{P,Q})/g$, and $V^T = A_{P,:}$. Recovers exact rank-$r$ integer matrices (including non-unimodular cores $D > 1$) with $R = 0$.
2. **Method B (Deterministic RPCA + Masked Least-Squares + Exact Skeleton)**: For low-rank + sparse-outlier matrices ($A = U V^T + R_{\text{sparse}}$), alternating subspace projection + robust hard-thresholding followed by 3 passes of inlier-only masked least-squares recovers the exact integer low-rank component $L_{\text{clean}}$, applies Method A to $L_{\text{clean}}$, and computes the exact lossless residual $R = A - \frac{1}{D} U V^T$ against the original $A$.

---

## 3. Research Rigor: H / T / D / C / U Records

| ID | Element | Record |
|---|---|---|
| **H1 (Exactness & Integrity)** | **H** | For all tested shapes, sparsities, ranks (including non-unimodular $D>1$), sign-bit crossings ($R=-255$), and $K \in \{1..32\}$, `SparseCSR`, `ExactLowRank`, and `StructuredDispatch` produce bit-identical `int64_t` GEMM outputs and lossless byte reconstructions, and reject every truncated/bit-flipped/malformed blob. |
| | **T** | `nse_structured_compute_tests` (edge cases, non-unimodular skeleton, low-rank+outliers, budget tests, truncation/bit-flip fuzzing, 256 seeded randomized property tests) in Release, Debug, and Debug+ASan/UBSan (`-Wall -Wextra -Wpedantic`). |
| | **D** | **PASS**: 25/25 CTest suites PASS in Release; `nse_structured_compute_tests` PASS in Release, Debug, and Debug+ASan/UBSan with 0 warnings and 0 mismatches. |
| | **C** | Finite property coverage does not formally prove all arbitrary 32-bit shapes; inputs exceeding Theorem 2's $2^{62}$ bound are rejected and fall back to `Dense`. |
| | **U** | CPU x86_64 execution only; CUDA kernel parity is not yet compiled or measured on a physical GPU. |
| **H2 (Storage & CPU Compute on Held-Out Test)** | **H** | On held-out sparse ($\ge 90\%$) and low-rank ($r \le 6$, up to 3% outliers) $256 \times 256$ INT8 matrices, `StructuredDispatch` reduces complete CRC-verified storage by $\ge 3\times$ vs Raw (and beats `zstd -3` on low-rank tensors) and accelerates hot CPU GEMM ($K=16$) by $\ge 5\times$ vs Dense, while incurring $\le 5\%$ overhead on incompressible/dense negative controls. |
| | **T** | `tools/structured_eval.py` across 7 Train + 10 Held-Out Test datasets (distinct files and RNG seeds), compared against Raw, `zstd -3`, `lz4 -1`, `zlib` whole-file and 4 KiB CRC-framed, and `NSE v5 (pack-index)`. Raw data in `docs/structured-eval-results.json`. |
| | **D** | **PASS** on all target classes; **HONEST NEGATIVE** recorded on dense Gaussian NN weights, random bytes, source/docs, and byte-interleaved BF16. |
| | **C** | Cold `prepare()` takes 18–85 ms on CPU for $256 \times 256$ matrices, so `ExactLowRank` / `SparseCSR` only amortizes over repeated GEMM calls (break-even ~150–300 hot $K=16$ calls on CPU) or when pre-encoded offline at storage write time. |
| | **U** | Single-threaded CPU wall times (`Intel Xeon 6985P-C`, uncontrolled clocks, median of 5 runs); `zstd`/`lz4` are whole-file codecs without NSE's direct-compute or per-page random-access capability. |
| **H3 (Hypothetical GPU Crossover)** | **H** | Under the analytical GPU GEMM model (128 SMs, Tensor Core INT8 at $K \ge 8$, 3,000 ns kernel launch), multi-kernel unfused `ExactLowRank` is launch-bound at $256 \times 256$ (64 KiB) but surpasses `Dense` at $4096 \times 4096$ (16 MiB), while fused 1-kernel execution crosses over at $1024 \times 1024$ (1 MiB). |
| | **T** | Sensitivity sweep over $M=N \in \{256, 1024, 4096\}$, HBM bandwidth $\in \{250, 1000, 3000\}$ GB/s, $K \in \{1, 16, 64\}$ in `docs/structured-eval-results.json`. |
| | **D** | **PASS (Analytical Model Only)** — **UNCERTAIN** for physical hardware until CUDA kernels are compiled and profiled on a real GPU. |
| | **C** | Unmodeled register pressure, shared-memory bank conflicts, and irregular CSR load imbalance on real GPUs could shift the crossover point. |
| | **U** | Strictly hypothetical simulation (`is_hypothetical = true`); never to be cited as measured GPU speed. |

---

## 4. Measured Results (CPU Only — Held-Out Test Split)

All sizes include full headers and CRC-32 metadata (`zstd`/`lz4` are whole-file without direct compute; `z4K` is 4 KiB independently CRC-framed DEFLATE; `SpCSR` and `LowRk` are direct-compute-ready flat POD blobs).

| Held-Out Dataset | Raw (B) | `zstd -3` | `lz4 -1` | `z4K` | `NSE v5` | `SpCSR` | `LowRk` | Auto Route | MACs Red. ($K=16$) | Hot CPU ($K=16$) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `nn_lowrank_r2_test` | 65,536 | 13,737 | 20,865 | 40,038 | 59,849 | 184,005 | **1,088** | `exact_lowrank` | **64.0×** | **6.71×** |
| `nn_lowrank_r6_test` | 65,536 | 36,039 | 62,648 | 39,950 | 50,917 | 180,645 | **4,672** | `exact_lowrank` | **21.3×** | **13.37×** |
| `nn_lora_r4_out3_test` | 65,536 | 43,777 | 64,528 | 45,876 | 63,956 | 186,024 | **11,900** | `exact_lowrank` | **16.5×** | **11.21×** |
| `nn_pruned_98_test` | 65,536 | 3,800 | 6,826 | 4,983 | 4,078 | **4,977** | 6,780 | `sparse_csr` | **50.6×** | **43.01×** |
| `nn_pruned_90_test` | 65,536 | 14,596 | 22,810 | 16,428 | 14,822 | **20,292** | 29,396 | `sparse_csr` | **10.2×** | **9.22×** |
| `os_metadata_test` | 65,536 | 443 | 1,125 | 1,679 | 1,874 | **3,540** | — | `sparse_csr` | **80.3×** | **20.07×** |
| `bf16_structured_test` | 65,536 | 4,341 | 34,276 | 17,561 | 24,904 | 182,319 | 113,824 | `dictionary` | 1.3× | 1.05× |
| `docs_direct_compute_md` | 30,976 | 12,577 | 18,042 | 14,649 | 31,080 | 93,189 | — | `dense` | 1.0× | 0.99× |
| `nn_dense_gauss_test` | 65,536 | 56,764 | 65,555 | 57,662 | 65,668 | 194,901 | — | `dense` | 1.0× | 0.99× |
| `random_64k_test` | 65,536 | 65,550 | 65,555 | 65,680 | 65,668 | 197,004 | — | `dense` | 1.0× | 1.00× |

### Key Negative & Trade-Off Findings
- **Dense full-rank INT8 weights & random bytes**: Neither `SparseCSR` nor `ExactLowRank` shrinks storage or compute; `StructuredDispatch` falls back cleanly to `Dense` (`0.99×–1.00×`).
- **Source code & documentation**: General entropy codecs (`zstd`, 4 KiB DEFLATE) remain strictly superior for archival text storage; structured linear-algebra codecs do not apply.
- **Byte-interleaved BF16 tensors**: Treating 2-byte elements as raw interleaved bytes breaks low-rank structure across alternating exponent/mantissa columns (`dictionary` wins at `1.3×` MAC reduction). Byte-plane de-interleaving is identified as the next research step for FP16/BF16 tensors.

---

## 5. Hypothetical GPU Sensitivity Analysis ($K = 16$, Analytical Simulation Only)

| Matrix Size | HBM BW (GB/s) | Hyp. Dense (ns) | Hyp. Sparse 4% (ns) | Hyp. LowRank Unfused 3-Kern (ns) | Hyp. LowRank Fused 1-Kern (ns) | Fused LowRank vs Dense |
|---|---:|---:|---:|---:|---:|---:|
| $256 \times 256$ (64 KiB) | 1,000 | 3,105 | 3,049 | 9,117 (`0.34×`) | 3,117 | `1.00×` (launch-bound) |
| $1024 \times 1024$ (1 MiB) | 1,000 | 4,257 | 3,339 (`1.28×`) | 9,527 (`0.45×`) | 3,527 | **`1.21×`** |
| $4096 \times 4096$ (16 MiB) | 250 | 76,597 | 17,607 (`4.35×`) | 21,451 (`3.57×`) | 15,451 | **`4.96×`** |
| $4096 \times 4096$ (16 MiB) | 1,000 | 21,399 | 6,652 (`3.22×`) | 12,113 (`1.77×`) | 6,113 | **`3.50×`** |
| $4096 \times 4096$ (16 MiB) | 3,000 | 9,133 | 6,277 (`1.46×`) | 10,646 (`0.86×`) | 4,646 | **`1.97×`** |

This sensitivity sweep demonstrates that **kernel fusion** (or persistent megakernel execution inside `Unjuno/gpu-native-os`) is essential for sub-MiB matrices, whereas at $\ge 16$ MiB even unfused multi-kernel `ExactLowRank` beats `Dense` at 250–1,000 GB/s HBM bandwidth.
