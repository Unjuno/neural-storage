# Exact computation from a verified coordinate program

## 1. Scope and evidence boundary

This stage compiles an eligible coordinate predictor into a short exact integer program, validates the complete matrix once, and reuses the program for subsequent input vectors. The hot path does not reconstruct the bytes of eligible pages. It shares identical input-vector projection queries across page/row intersections and applies exact signed corrections for residual bytes.

The implementation is a CPU functional simulation and an algorithmic operation-count experiment. There is no new CUDA kernel, GPU execution, GPU throughput measurement, or device-memory residency claim in this stage. The existing wire formats remain unchanged. Unsupported coordinate models, raw pages, and entropy pages retain a reconstruction fallback. Compilation is conservative and makes no approximation.

The algorithm has a different integrity contract from the existing checked-every-call matvec: admission checks all page CRCs and owns an immutable copy. It does not claim to detect memory corruption that occurs after admission. Sections 6 and 8 define that boundary and its cost.

Implementation sources:

- [Exact bit-program compiler](../include/nse/bit_program.h).
- [Owned prepared runtime and operation counters](../include/nse/direct_compute.h).
- [Coordinate predictor, residual format, and checked decoder](../include/nse/coordinate.h).
- [Page-head compilation and cooperative reference decoder](../include/nse/tile_fast.h).
- [Signed-byte interpretation and checked packed matvec](../include/nse/compute.h).
- [Page-centric checked reference](../include/nse/page_compute.h).
- [Direct-compute experiment](../tools/direct_matvec.cpp), built as nse_direct_matvec.
- [Independent dense-oracle tests](../tests/test_direct_compute.cpp).

## 2. Definitions and implementation assumptions

All input bytes represent signed INT8 numbers by explicit two's-complement sign extension. The numerical scale is one and the zero point is zero. This is an integer matvec; it does not implement arbitrary quantization parameters, floating-point rounding, tensor-core accumulation, or an implicit model approximation.

The core uses C++17, 8-bit bytes, fixed-width integer types, 4,096-byte aligned logical pages, and eight coordinate heads with 25 INT16 weights each. The compiler is host/device annotated, but that annotation is not evidence of CUDA compilation or runtime parity. The 28-byte BitProgram layout is asserted in code and is an in-memory record, not a portable serialized format.

### Variable table

All mathematical values below have SI unit 1 unless a byte unit is explicitly shown. Indices and element counts are dimensionless; an INT8 matrix element occupies one byte. B denotes eight bits and is a storage unit, not an SI base unit.

| Symbol | 意味（日本語） | Unit | Definition | Domain / assumptions | Type |
|---|---|---|---|---|---|
| \(m\) | 行数 | 1 | Matrix row count | Positive UINT32 | Scalar integer |
| \(n\) | 列数 | 1 | Matrix column count / input-vector length | Positive UINT32 | Scalar integer |
| \(N\) | 論理要素数 | 1 | \(mn\); occupies \(N\) B | Product computed in UINT64 | Scalar integer |
| \(P\) | ページ数 | 1 | \(\lceil N/4096\rceil\) | Addressability checked before allocation | Scalar integer |
| \(V\) | 行・ページ交差の総数 | 1 | Number of nonempty intersections | \(V\ge m\) | Scalar integer |
| \(G\) | クエリ番号列の連長数 | 1 | Number of maximal equal-ID runs | \(1\le G\le V\) | Scalar integer |
| \(p\) | ページ番号 | 1 | Logical page index | \(0\le p<P\) | Scalar integer |
| \(r\) | 行番号 | 1 | Output row index | \(0\le r<m\) | Scalar integer |
| \(j\) | 列番号 | 1 | Input-vector index | \(0\le j<n\) | Scalar integer |
| \(t\) | ページ内位置 | 1 | Logical element offset within a page | \(0\le t<4096\); final page can be shorter | Scalar integer |
| \(A_{r,j}\) | 正しい行列要素 | 1 | Signed value of the admitted decoded byte | \([-128,127]\) | Matrix entry |
| \(x_j\) | 入力ベクトル要素 | 1 | Explicitly sign-extended input byte | \([-128,127]\) | Vector entry |
| \(y_r\) | 出力内積 | 1 | \(\sum_{j=0}^{n-1}A_{r,j}x_j\) | Accumulated in INT64 | Vector entry |
| \(b\) | 出力ビットのヘッド番号 | 1 | Head zero produces byte bit seven | \(0\le b<8\) | Scalar integer |
| \(d\) | モデル特徴番号 | 1 | Bias zero; address features one through 24 | \(0\le d<25\) | Scalar integer |
| \(k\) | ページ内アドレスビット番号 | 1 | Low address-bit position | \(0\le k<12\) | Scalar integer |
| \(w_{b,d}\) | モデル重み | 1 | Stored signed integer weight | INT16 | Matrix entry |
| \(\operatorname{bit}_k(v)\) | 整数の指定ビット | 1 | \((v\mathbin{\mathrm{div}}2^k)\bmod2\) | Nonnegative integer \(v\) | Scalar binary function |
| \(B_b\) | 高位アドレスを畳み込んだバイアス | 1 | Bias plus features 13 through 24, fixed within page \(p\) | Computed in INT32 | Scalar integer |
| \(R_b\) | 低位重みの絶対値和 | 1 | \(\sum_{k=0}^{11}\lvert w_{b,k+1}\rvert\) | Nonnegative INT32 | Scalar integer |
| \(R_{b,k}\) | 指定ビット以外の変動幅 | 1 | \(R_b-\lvert w_{b,k+1}\rvert\) | Nonnegative INT32 | Scalar integer |
| \(h_b(t)\) | ヘッドの予測ビット | 1 | One exactly when its integer score is strictly positive | \(\{0,1\}\) | Scalar binary function |
| \(a\) | プログラムの定数項 | 1 | Predicted signed byte at offset zero | \([-128,127]\) | Scalar integer |
| \(c_k\) | アドレスビット係数 | 1 | Combined signed contributions for low bit \(k\) | INT16; \(\sum_k\lvert c_k\rvert\le255\) | Vector entry |
| \(f_p(t)\) | 残差適用前の予測値 | 1 | \(a+\sum_k c_k\operatorname{bit}_k(t)\) | Exact signed INT8 value of the predictor | Scalar integer function |
| \(u\) | 予測された符号なしバイト | 1 | Coordinate predictor output before residual | \([0,255]\) | Scalar integer |
| \(v\) | 復元された符号なしバイト | 1 | Predicted byte XOR its residual byte | \([0,255]\) | Scalar integer |
| \(\delta_{p,t}\) | 符号付き値の残差補正 | 1 | \(\operatorname{signed}(v)-\operatorname{signed}(u)\); zero at unpatched positions | \([-255,255]\) | Scalar integer |
| \(\ell\) | 行・ページ交差の開始列 | 1 | Inclusive input-vector start | \(0\le\ell<n\) | Scalar integer |
| \(\upsilon\) | 行・ページ交差の終了列 | 1 | Exclusive input-vector end | \(\ell<\upsilon\le n\) | Scalar integer |
| \(L\) | 交差区間の長さ | 1 | \(\upsilon-\ell\) | At most 4,096 | Scalar integer |
| \(T\) | プログラムの周期 | 1 | One for constant programs; otherwise twice the highest active bit's place value | Power of two, \(1\le T\le4096\) | Scalar integer |
| \(\phi\) | 行頭の周期内位相 | 1 | \((rn)\bmod T\) | \(0\le\phi<T\) | Scalar integer |
| \(i\) | 入力累積和の境界番号 | 1 | Prefix boundary | \(0\le i\le n\) | Scalar integer |
| \(S_i\) | 入力の累積和 | 1 | \(\sum_{j=0}^{i-1}x_j\), with \(S_0=0\) | INT64 | Vector entry |
| \(q\) | 一意な入力射影クエリ | 1 | Program identity, phase, start, end tuple | Scoped to the current input vector | Tuple / identifier |
| \(Q_q\) | 残差前の区間内積 | 1 | Exact base-program dot product for query \(q\) | INT64 | Scalar integer |
| \(\mathcal I_{q,k}\) | ビットが一になる区間集合 | 1 | Disjoint maximal intervals inside \([\ell,\upsilon)\) where \(\operatorname{bit}_k(\phi+j)=1\) | Empty if none | Set of integer intervals |
| \(\alpha\) | 一区間の開始列 | 1 | Inclusive start of an interval in \(\mathcal I_{q,k}\) | \(\ell\le\alpha<\upsilon\) | Scalar integer |
| \(\beta\) | 一区間の終了列 | 1 | Exclusive end of an interval in \(\mathcal I_{q,k}\) | \(\alpha<\beta\le\upsilon\) | Scalar integer |
| \(u_c\) | 合成標準不確かさ | s for latency | Would combine timing uncertainty terms | Not estimated in this operation-count study | Scalar uncertainty |
| \(k_{\mathrm{cov}}\) | 不確かさの包含係数 | 1 | Would scale \(u_c\) for an uncertainty interval | Not assigned without a measurement model | Scalar |

## 3. Proof of exact coordinate compilation

### 3.1 Fold the constant high-address features

A page begins at element address \(4096p\). Addition of an offset from zero through 4,095 changes only the low 12 bits. Consequently, address bits 12 through 23 are constant within that page:

\[
B_b=w_{b,0}+\sum_{d=13}^{24}w_{b,d}
       \left(2\operatorname{bit}_{d-1}(4096p)-1\right).
\]

The remaining head is exactly

\[
h_b(t)=
\mathbf 1\!\left[
B_b+\sum_{k=0}^{11}w_{b,k+1}
       \left(2\operatorname{bit}_k(t)-1\right)>0
\right].
\]

Every combination of these 12 low bits occurs in a complete page. Thus each low feature can independently take either sign, and the minimum and maximum head scores are exactly \(B_b-R_b\) and \(B_b+R_b\), respectively.

The head is constant one if \(B_b-R_b>0\). It is constant zero if \(B_b+R_b\le0\). The inequalities are intentionally asymmetric: the original model assigns score zero to bit zero. Replacing either threshold with a different inequality would change valid model outputs.

### 3.2 Prove one-bit dependence instead of guessing it

For a candidate low bit \(k\), condition on that bit and bound all remaining features:

| Address bit \(k\) | Minimum score | Maximum score |
|---|---|---|
| Zero | \(B_b-w_{b,k+1}-R_{b,k}\) | \(B_b-w_{b,k+1}+R_{b,k}\) |
| One | \(B_b+w_{b,k+1}-R_{b,k}\) | \(B_b+w_{b,k+1}+R_{b,k}\) |

Each conditional interval must lie wholly above zero or wholly at or below zero. If both intervals satisfy that requirement, the output for each setting of bit \(k\) is fixed independently of every other address bit. Its only possible forms are constant zero, constant one, the bit itself, or its complement.

This includes a dense head with a sufficiently dominant weight; it is not limited to literally one stored nonzero weight. If even one nonconstant head cannot be classified this way, compilation fails and the page uses the fallback. Failure says nothing about whether a richer exact representation might exist.

The proof uses the entire 4,096-offset domain even for a shorter final page. That choice can reject a model that happens to be simple on its valid prefix, but cannot incorrectly accept a model there.

### 3.3 Combine the eight output heads in signed arithmetic

For an unsigned byte \(u\), explicit signed interpretation is

\[
\operatorname{signed}(u)
=-128\operatorname{bit}_7(u)
 +\sum_{k=0}^{6}2^k\operatorname{bit}_k(u).
\]

When the top bit is zero, this is the ordinary byte value. When the top bit is one, replacing its unsigned weight 128 with -128 subtracts exactly 256. These are the two branches of signed_byte in the reference implementation.

The eight head weights are therefore -128, 64, 32, 16, 8, 4, 2, 1. Multiply each classified head by its signed weight. A constant adds only to the constant term; a bit adds to its coefficient; an inverted bit adds its weight to the constant and subtracts its weight from that bit's coefficient. Add contributions sharing the same bit. This gives

\[
f_p(t)=a+\sum_{k=0}^{11}c_k\operatorname{bit}_k(t)
\]

with exactly the predictor's signed byte value at every page offset. At offset zero all low bits vanish, so \(a\) is a valid signed byte. The sum of coefficient magnitudes cannot exceed the sum of the eight absolute head weights, 255. Coefficient cancellation is allowed; the active mask records the final nonzero coefficients.

## 4. Exact input projections and their reuse

### 4.1 A row's phase includes carries

Matrix element \(A_{r,j}\) has absolute address \(rn+j\). Its page-local offset is that address modulo 4,096. Every active program bit is below 12, so its value is the same whether evaluated at the absolute address or its page-local offset.

The program repeats after \(T\) positions. Therefore its contribution at column \(j\) is obtained using phase \(\phi=(rn)\bmod T\), then evaluating the bits of \(\phi+j\). Addition is required: bitwise XOR of the phase and column would lose carries and be incorrect.

For example, take three columns, input values 1, 10, 100, and a program equal to address bit zero. Row zero uses the pattern 0, 1, 0 and produces 10. Row one begins at address three, uses 1, 0, 1, and produces 101. Reusing an unshifted projection would fail even this small case.

### 4.2 Prefix sums evaluate each selected bit exactly

Build the input prefix once for each new input vector:

\[
S_0=0,\qquad S_i=\sum_{j=0}^{i-1}x_j.
\]

The sum on any half-open interval is \(S_\beta-S_\alpha\), because the terms before its start cancel. For a row/page intersection, partition the positions where an active address bit is one into disjoint on-intervals. Then

\[
Q_q=a(S_\upsilon-S_\ell)+
\sum_{k:c_k\ne0}c_k
\sum_{[\alpha,\beta)\in\mathcal I_{q,k}}
(S_\beta-S_\alpha).
\]

This equation follows by substituting the compiled program into the dot product, distributing the finite sums, and retaining exactly the columns where the bit indicator equals one. The intervals are disjoint, so no input term is lost or counted twice within a bit projection.

This is not a constant-time query in general. Bit zero can have one on-interval per two input positions. The implementation counts each evaluated interval. Low-period queries with little reuse can offer little arithmetic benefit or be worse than a dense dot product.

### 4.3 The query key is sufficient

A query is keyed by program identity, normalized row phase, start column, and end column. Equal keys imply equal coefficients, bit patterns, and input-vector bounds. For a fixed current input, the prefix sums are also identical. Hence the formula above gives exactly the same base contribution, allowing that query to be evaluated once and referenced by every matching row/page intersection.

The execution plan can persist across calls, but query values cannot: every new input vector gets new prefix sums and query results. Residual corrections remain attached to their own pages and are applied separately. Equal prediction queries do not imply equal residuals.

### 4.4 Choose the smaller exact query index

Each nonempty row/page intersection has a query ID, or a fallback sentinel, in the fixed page-major traversal order. A flat index stores each ID in four bytes. The alternative stores each maximal run as a 16-byte record containing its exclusive ending segment index, query ID, and reserved field.

The runtime selects run encoding only when \(16G<4V\), counting every record byte; ties retain the flat index. Successive run ends are strictly increasing and the last end equals \(V\). The first run whose end exceeds the current segment therefore stores exactly that segment's original query ID. The traversal is monotone, so one forward cursor suffices. Skipped fallback segments advance the segment number; the next direct lookup advances the run cursor over them before reading its query.

This transformation only compresses the query-ID sequence. It neither merges different queries nor changes any matrix value. The discarded flat vector is released after selecting runs. Construction still temporarily holds both forms, so this does not eliminate preparation's peak-memory cost.

### 4.5 Omit collection when every row has one segment

Every positive-length row intersects at least one page. Thus \(V\ge m\). If \(V=m\), no row can have two intersections: that would force the total above \(m\), since all other rows still contribute at least one. Each page task then owns the complete output for each of its rows. It can write that result directly, without allocating partial scratch or running a collection pass.

Otherwise the existing exact index \(r+p\) is used for partial values. In increasing logical-address order, each next intersection advances the row index, the page index, or both. Their sum therefore strictly increases, proving that two intersections cannot collide. Its range is zero through \(m+P-2\), so \(m+P-1\) slots suffice. Simultaneous page and row boundaries create unused slots, not aliases. Collection reads each real intersection once.

The partials counter reports logical intersections in both cases. collect_reads is zero in the direct-output case and \(V\) when collection is required. These are CPU reference scheduling facts, not a claim about an implemented CUDA launch fusion.

## 5. XOR residuals become signed numerical corrections

XOR is not integer addition. After the admission decoder validates and reconstructs a byte, compute the difference between its actual signed value and its predicted signed value:

\[
\delta_{p,t}=\operatorname{signed}(v)-\operatorname{signed}(u).
\]

This guarantees \(A_{r,j}=f_p(t)+\delta_{p,t}\) at the corresponding address. Substituting into one row/page intersection gives

\[
\sum_{j=\ell}^{\upsilon-1}A_{r,j}x_j
=Q_q+
\sum_{j=\ell}^{\upsilon-1}
\delta_{p,(rn+j)\bmod4096}x_j.
\]

The second sum needs work only at nonzero corrections. The existing validated list and bitmap residual formats produce unique positions. Every logical element belongs to exactly one page and one row, so collecting all nonempty row/page intersections covers each matrix element exactly once.

For a concrete signed-boundary case, predicted byte 128 means -128. XOR residual 255 produces byte 127, meaning +127. The numerical correction is +255. With input value two, the predicted contribution -256 plus correction 510 gives the correct result 254. Treating residual 255 as signed -1 and adding it would be wrong.

### Integer bounds and dimension check

The largest possible head-score magnitude is \(25\cdot32768=819200\), safely inside INT32. Absolute input prefixes are bounded by

\[
|S_i|\le128n<2^{39}.
\]

For an intersection of length \(L\), each bit's on-intervals are disjoint. Its accumulated input sum therefore has magnitude at most \(128L\). Using the constant and coefficient bounds, the absolute sum of the base program's terms is at most

\[
(128+255)\,128L=49024L.
\]

There is at most one signed correction per position and each has magnitude at most 255. The absolute correction accumulation is at most \(32640L\). Across all disjoint intersections of a row, even the conservative bound before cancellation is

\[
|\,\text{intermediate row accumulation}\,|
\le81664n<2^{49}.
\]

The true completed dot product has the tighter bound \(16384n<2^{46}\), since each signed INT8 product has magnitude at most 16,384. INT64 therefore covers prefix, query, correction, and final-row arithmetic for every permitted UINT32 column count. Cast before multiplication and accumulation; a final cast cannot repair earlier overflow in a narrower type.

All numerical values and coefficients have unit 1; prefix subtraction, coefficient multiplication, residual correction, and the result consequently have the same numerical dimension. Element counts determine storage only after multiplication by bytes per element: an INT64 prefix occupies eight bytes per boundary. No operation count is being converted into seconds or bandwidth without a hardware model.

### ERROR CHECK

- Score zero remains bit zero in both constant and conditional tests.
- The sign-bit weight is negative; XOR residuals use signed differences.
- Phase is computed from the full row-start address and uses addition with carries.
- Query reuse requires identical program, phase, and bounds for the current input.
- Partial pages use conservative full-page classification.
- Worst-case intermediate arithmetic fits INT64, not merely the final answer.
- Unsupported heads use fallback; they are never approximated.

## 6. Admission, ownership, and fallback

PreparedMatvec preparation takes an owning copy of the source packed matrix, validates its layout, reconstructs every logical page, and checks every stored CRC. A CRC or structural failure aborts preparation; it must not be treated as an invitation to use a less checked fallback. No usable prepared result is published after failed admission.

Eligible coordinate pages are compiled and their signed corrections recorded. The execution plan and source snapshot are private and immutable after successful preparation. Mutating or destroying the caller's original PackedMatrix cannot change that snapshot. Input vectors remain per-call data and must satisfy the ordinary buffer-lifetime and no-concurrent-mutation contract.

Raw, entropy, and unsupported coordinate pages are reconstructed in the hot fallback. They can omit repeated CRC because the bytes they consume belong to the admitted immutable snapshot. This is a distinct trusted-snapshot interface; the older checked packed and page-centric paths continue to verify CRC on each use.

Immutability is a software ownership condition, not a hardware fault detector. The prepared interface does not detect a bit flip in the owned payload, model, compiled plan, or corrections after preparation. Importing an externally mutable device buffer under the same contract would require an actual ownership/freeze or generation mechanism. A caller requiring repeated corruption detection must keep the checked path or add an explicit revalidation/scrub policy.

CRC remains an accidental-corruption check. This optimization does not turn it into cryptographic authentication or establish an adversarial integrity guarantee.

## 7. Preparation cost, repeated work, and memory accounting

Admission performs exactly one checked reconstruction/CRC pass over every logical page. The verified_bytes counter is therefore \(N\), but it is not a count of all preparation work: admission also copies compressed data, compiles eligible pages, scans their compiled predictions to derive signed corrections, interns programs and queries, and builds intersection references. This is first-use cost and cannot be omitted when comparing a one-shot workload.

The per-input hot work includes:

1. Input-prefix construction.
2. Each distinct query's constant/bit interval sums and coefficient operations.
3. Residual correction products for eligible pages.
4. Fallback reconstruction and dot products for unsupported pages.
5. Output writes and, only when a row spans pages, partial accumulation and collection.

The checked page-centric reference reconstructs each page once per call. Direct pages remove that repeated reconstruction, but query evaluation, table lookups, corrections, and output work remain. A zero hot decoded-byte counter means only that direct pages did not reconstruct plaintext on that call; it does not erase admission or input processing.

| Account | Required contents |
|---|---|
| Owned compressed snapshot | Payload bytes; 24-byte packed page descriptors; 400-byte models and one-byte type entries |
| Resident compiled plan | 28 B per unique BitProgram; 16 B per PagePlan; 16 B per unique Query; the selected query index (4 B per intersection or 16 B per run, with flat form retained on ties); 4 B per signed Correction |
| Per-call input work | INT64 prefix, \(8(n+1)\) B when any direct program needs it; no prefix for all-zero direct programs or fallback-only plans; original input occupies \(n\) B |
| Per-call compute/output work | 8 B per unique query result; \(8(m+P-1)\) B for partial slots only when \(V>m\), including unused boundary holes; no partial array when \(V=m\); \(8m\) B for outputs |
| Fallback working storage | A page-sized plaintext tile and decoder state; no entire plaintext matrix |
| Admission peak | The caller's source may coexist with the owned copy, temporary page data, and compiler/interning structures |
| Runtime overhead | Vector capacities, allocator metadata, container nodes, object padding, and call-stack storage where present |

The reported resident_bytes includes the owned packed arrays and resident compiled-plan arrays. workspace_bytes includes query values, partial slots, and the prefix when needed. working_set_bytes adds those two accounts plus input and output arrays. dense_working_set_bytes is the logical dense matrix, input, and output array total for comparison; it is not an allocation performed by the prepared path.

These reports use vector lengths and native element sizes. They explicitly exclude spare vector capacity, allocator/container control structures, preparation's temporary maps and peak coexistence with the caller's source, call-stack storage including the plaintext tile, and physical GPU VRAM. They are neither process RSS nor a total device-memory guarantee. Execution-plan metadata can exceed the original compact storage; fewer reconstructed bytes alone does not prove a memory win.

### Work-counter interpretation

| Counter | What is counted |
|---|---|
| verified_bytes / verified_pages | Logical page data checked during admission; one pass, not total preparation operations |
| direct_pages / fallback_pages | Pages taking each admitted representation route |
| programs / queries / corrections | Resident unique programs, unique projection queries, and signed correction records |
| query_index_bytes / query_runs | Bytes of the selected flat/run index; stored run count, zero when the flat form is selected |
| prefix_elements | Input elements incorporated into the new prefix; zero when no prefix is needed |
| interval_sums | One for each evaluated nonzero constant interval and each active bit's nonempty on-interval |
| coefficient_macs | Each nonzero constant or bit coefficient application for a unique query, even if that input sum happens to be zero |
| correction_macs | Signed correction products; per page, never incorrectly shared across equal base queries |
| fallback_macs | Element products in reconstructed fallback segments |
| decoded_bytes | Full fallback page bytes reconstructed during the hot call |
| partials | Nonempty row/page intersections whose contributions are produced, including direct final-output writes |
| collect_reads | Partial contributions read by collection; zero when every row has one segment |
| dense_macs | The dense reference's logical product count, \(N\) |
| crc_bytes | Zero in the trusted hot interface, including fallback; CRC work belongs to admission |

The suffix macs denotes an algorithmic multiply-and-accumulate contribution. It does not assert one emitted machine instruction, an FMA operation, or a tensor-core instruction. Adding together MAC counters is insufficient to characterize total work: prefix construction, interval subtraction/addition, table references, and partial collection must be reported alongside them.

There is no global optimality claim. The compiler recognizes one exact representation family, query interning only merges equality under the chosen key, and the current fallback policy is not a measured hardware cost optimizer. A richer exact basis, a different partition, or direct dense computation can be better.

### Required conventional comparator

A 65,536-by-256 byte-ramp matrix repeats the same 256-element row. It is an identical-row fixture. A conventional exact row dictionary can already reduce its hot multiplication count from 16,777,216 to 256, followed by output reuse. It does not need a neural predictor to obtain that reduction.

For the pure ramp, the direct route evaluates eight coefficient contributions, but also incorporates 256 input elements into the prefix and evaluates 255 bit-on intervals for every new input vector, before producing the 65,536 output segments. Those 255 intervals include 128 for bit zero, 64 for bit one, down to one for bit seven. Comparing only eight against 16,777,216 would hide this work and the row dictionary's existing advantage.

Report the dictionary comparator, its preparation and memory costs, and its output correctness alongside the dense reference. Nonidentical rows, patched rows, changing phases, and fallback-heavy inputs are necessary counterexamples. None of these synthetic comparisons alone establishes algorithmic novelty or representative GPU superiority.

## 8. Falsifiable validation protocol

| Field | Requirement and decision |
|---|---|
| H: hypothesis | Under the stated integer and immutability assumptions, prepared outputs equal the dense signed-INT8/INT64 oracle for every admitted tested input. Direct pages reconstruct zero hot bytes. Repeated equal query keys are evaluated once per new input. Any arithmetic reduction is stated as an observed operation count for a named fixture. |
| T: minimum verification | Run the entire checked-in direct-compute suite, with all 4,096 offsets for every accepted compiler fixture, boundary-score and INT16-extreme cases, positive/negative inputs, multiple new inputs per prepared snapshot, unaligned row widths, page crossings, partial tails, mixed fallback codecs, list/bitmap corrections, CRC rejection, and mutation of the caller's original source. The minimum is the full deterministic case set; success never stops the suite early. Record its fixed seeds/counts with results. |
| D: PASS | Exact equality for every oracle comparison, expected rejection of every invalid admission case, caller-source mutation has no effect on the prepared result, compiler and memory-layout checks pass, and all reported counters match the exercised code path. |
| D: FAIL | Any output difference, accepted invalid page, incorrect query sharing, stale result reuse across changed inputs, or unexplained counter/byte-account discrepancy. A faster count cannot compensate for a correctness failure. |
| D: UNCERTAIN | Physical GPU behavior and performance, uncompiled CUDA compatibility, unmeasured preparation amortization, representative-workload superiority, and any claim of a global optimum remain uncertain. |
| C: competing explanations / failure modes | Highly irregular models trigger fallback; dense residuals add correction work; phase/bound diversity prevents query reuse; low address bits create many prefix intervals; short-lived matrices cannot amortize admission; metadata and allocation dominate small matrices. Repeated synthetic patterns can overstate practical benefit. |
| U: uncertainty | Source-level operation counts are deterministic for fixed code and fixture, but instrumentation errors remain testable risks. Mapping those counts to GPU latency has unquantified occupancy, register/shared-memory, caching, synchronization, launch, and memory-system effects. No timing \(u_c\) or coverage factor \(k_{\mathrm{cov}}\) is assigned, and no timing confidence interval is claimed. |

The relevant cross-disciplinary connection is precise: threshold-logic compilation supplies an exact representation, linear algebra permits input projection reuse, and systems ownership moves validation to an explicit admission boundary. These three mechanisms are useful together only when their preparation cost, hot work, and memory footprint fit the intended workload.
