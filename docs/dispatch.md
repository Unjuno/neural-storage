# Budgeted exact execution selection

## Implemented boundary

`PreparedDispatch::prepare` admits a packed signed-INT8 matrix and selects one
of three exact CPU execution representations: direct coordinate computation,
an exact whole-row dictionary, or a dense matrix. The object owns only its
selected representation after preparation. `matvec` returns INT64 results for
each new input vector, using scale 1 and zero-point 0 throughout.

Sources: [dispatcher](../include/nse/dispatch.h),
[tests](../tests/test_dispatch.cpp), and the
[direct-compute derivation](direct-compute.md).

This is a functional route selector with a declared work proxy. The scores are
not GPU instructions, cycles, elapsed time, energy, or calibrated bandwidth.
The selector finds a minimum among the three candidates under that proxy; it
does not establish a globally optimal representation or the fastest GPU route.

## Interface

```cpp
auto plan = nse::PreparedDispatch::prepare(packed, rows, cols,
    nse::DispatchOptions{max_working_bytes});
auto result = plan.matvec(input);
auto route = plan.route();
auto bytes = plan.working_bytes();
const auto& alternatives = plan.estimates();
```

The exact API uses `uint32_t` shapes, `uint8_t` wire bytes for signed INT8 values,
and `uint64_t` budgets/counters. The input vector must contain exactly the
declared number of columns. A malformed shape, model bank, descriptor or CRC
rejects preparation. If no candidate fits the budget, preparation throws
`std::length_error`. No usable object is returned on either failure.

Objects are move-only; execution on a moved-from object is rejected. Source
arrays may be destroyed or modified after successful preparation. Mutating the
source while preparation reads it is outside the ordinary C++ concurrency
contract. Concurrent const executions use independent per-call workspaces.

## Definitions

Information sizes use the byte unit B (eight bits), not an SI base unit. Counts
and work scores have SI unit 1. An INT8 element occupies one B; this does not
generalize to other element types.

| Symbol | 意味（日本語） | Unit | Definition | Domain / assumptions | Type |
|---|---|---|---|---|---|
| \(m\) | 行数 | 1 | Matrix rows | Positive UINT32 | Scalar integer |
| \(n\) | 列数 | 1 | Matrix columns / vector length | Positive UINT32 | Scalar integer |
| \(U\) | 異なる行の数 | 1 | Distinct rows by full byte equality | From 1 through \(m\) | Scalar integer |
| \(P\) | 入力累積和に取り込む要素数 | 1 | Direct `prefix_elements` | Nonnegative UINT64 | Scalar count |
| \(I\) | 区間和の取得回数 | 1 | Direct `interval_sums` | Nonnegative UINT64 | Scalar count |
| \(C\) | 係数の積和回数 | 1 | Direct `coefficient_macs` | Nonnegative UINT64 | Scalar count |
| \(E\) | 残差補正の積和回数 | 1 | Direct `correction_macs` | Nonnegative UINT64 | Scalar count |
| \(F\) | 通常復号後の積和回数 | 1 | Direct `fallback_macs` | Nonnegative UINT64 | Scalar count |
| \(D\) | 復号するオクテットの個数 | 1 | Numerical count in direct `decoded_bytes` | One proxy unit per decoded octet | Scalar count |
| \(V\) | 行とページの交差数 | 1 | Direct `partials` | At least \(m\) | Scalar count |
| \(K\) | 部分結果の読出し数 | 1 | Direct `collect_reads` | Zero or \(V\) in current implementation | Scalar count |
| \(W_{dir},W_{dict},W_{dense}\) | 各経路の代理仕事量 | 1 | Scores defined below | Checked UINT64 | Scalar scores |
| \(B_{prepared}\) | 直接計算の論理配列総量 | B | `PreparedMatvec::preparation().working_set_bytes` | Includes owned representation, input/output and workspace | Scalar size |
| \(M\) | 保持する比較結果の配列量 | B | Three times `sizeof(RouteEstimate)` B | 96 B on the tested 64-bit ABI | Scalar size |
| \(B_{dir},B_{dict},B_{dense}\) | 選択後の各経路の論理配列量 | B | Sizes defined below | Checked UINT64, capacity exclusions below | Scalar sizes |
| \(L\) | 論理作業配列の予算 | B | `max_working_bytes` | From 0 through UINT64_MAX | Scalar bound |

## Scores and memory accounting

The direct score is evaluated from an actual execution with a temporary zero
input. Its loop counts depend on the admitted plan and shape, not the input's
numerical values. New input vectors still rebuild all numerical summaries.

\[
W_{dir}=P+2I+C+E+F+D+V+K.
\]

The factor two charges an interval subtraction and its accumulation. A decoded
octet, coefficient contribution and output segment are each assigned one proxy
unit. This is an explicit policy, not a claim that heterogeneous operations
consume equal hardware time. Uncounted instruction details still exist.

The dictionary evaluates one ordinary dot product per distinct row and copies
the corresponding result to each output row. Dense computation evaluates all
elements and produces each output row:

\[
W_{dict}=Un+m,\qquad W_{dense}=mn+m.
\]

All three retained estimates are charged to every candidate. After preparation,
the logical arrays have the following sizes:

\[
B_{dir}=B_{prepared}+M.
\]

\[
B_{dict}=(Un+4m+8U+n+8m)\,\mathrm B+M.
\]

The dictionary terms are unique INT8 row values, UINT32 row IDs, INT64 current
query results, the INT8 input vector, and INT64 outputs, respectively.

\[
B_{dense}=(mn+n+8m)\,\mathrm B+M.
\]

**Dimensional check:** every parenthesized term is an element count multiplied
by its bytes per element; the resulting terms and metadata have unit B. Work
scores are dimensionless and are never added to byte sizes or interpreted as
seconds. Every sum and multiplication used for estimates checks UINT64 overflow.
Actual buffer addressability is separately validated by the underlying planners.

The budget is a bound on these logical arrays. It excludes spare vector
capacity, allocator/container control structures, C++ object control fields,
stack storage, and physical GPU VRAM. It also excludes preparation peak: a
private packed copy, the direct candidate, full plaintext, dictionary nodes,
temporary inputs/results, and the caller's source can coexist during admission.
A fitting selected route does not guarantee that admission fits the same bound.

## Selection and exactness

Selection considers the candidates whose byte sizes do not exceed the budget.
Among them, it minimizes work score, then byte size, then the stable order
Direct, Dictionary, Dense. Equality with the budget is allowed. If the set is
empty, selection fails. Enumerating all three and retaining the best tuple
gives the exact minimum for this finite proxy objective: replacing the retained
tuple whenever a smaller one is found preserves the minimum over the candidates
seen so far, and after the third candidate that set is complete.

Admission first constructs the checked private direct snapshot. A separate
checked reconstruction builds the dense candidate. Consequently, all stored
page CRCs and codec structures are checked before any route can be selected.
The extra reconstruction and the zero-input direct execution are preparation
work and must be counted in an end-to-end timing or amortization study.

For the dictionary, each complete reconstructed row is the key of an exact
byte-vector map. A row ID refers to the full equal byte sequence, not merely to
a checksum match. The dictionary dot product therefore multiplies exactly the
same signed elements by the same current input as the dense row. Copying that
result to all rows with the same ID preserves every output. Unique-row order
does not matter because each row retains its assigned ID.

The dense route is the reference finite signed-INT8 dot product. Its maximum
intermediate magnitude is bounded by the supported UINT32 column count and
fits INT64; multiplication casts to INT64 before accumulation. The direct
route's compiler, residual and partial-sum proofs are provided in the linked
derivation. Selecting between exact routes changes representation and work,
not the mathematical output.

Only the selected route is moved into the returned object. Local candidates,
temporary dictionary nodes and source copies are destroyed when preparation
returns. A dictionary plan retains only flattened unique row bytes and row
IDs; a dense plan retains only dense bytes; a direct plan retains only its
`PreparedMatvec`. The three estimate records remain for inspection.

All hot routes trust admitted immutable memory and do not repeat page CRC
checks. This does not detect a hardware memory error after admission. The
original checked-every-call interfaces remain available for a different
integrity contract.

### ERROR CHECK

- Unknown codecs or corrupt CRCs cannot be made acceptable by selecting dense.
- Full row equality is required; checksums never substitute for equality.
- New vectors recompute results for every selected route.
- Selected array accounting includes retained alternatives metadata.
- Budget equality passes; a budget smaller than every candidate fails.
- Work ties choose the smaller representation before the stable route order.
- Arithmetic count overflow throws instead of wrapping to a deceptively small score.
- No unselected candidate data is retained after preparation.

## Validation: H / T / D / C / U

| Item | Protocol |
|---|---|
| H | Every admitted execution equals an independent dense signed-INT8/INT64 oracle, and the selected route satisfies the stated budget and proxy policy. |
| T | Run the entire deterministic dispatch test: zero/sparse-zero direct cases, repeated rows, nonlinear fallback, guaranteed-distinct raw rows, mixed codecs, five boundary shapes, changed vectors, source destruction, moves, malformed inputs, all-page CRC flips, exact budget thresholds and overflow endpoints. No success-based early stopping. |
| D | PASS only if all output, route, budget, ownership and rejection checks pass. Any counterexample is FAIL. GPU timing/behavior remains UNCERTAIN. |
| C | The proxy can prefer a route that is slower on real hardware. Preparation may dominate, especially for short-lived matrices. Dense materialization may make admission exceed available host memory despite a small selected working set. |
| U | Integer comparisons and declared counts are exact for the tests. Hardware cost mapping is uncalibrated; no combined timing uncertainty or coverage factor is assigned. |

This joins exact linear algebra, lossless deduplication and resource admission.
Real GPU calibration may change the proxy policy; it must not weaken admission
validation, output equivalence, or the explicit meaning of the byte budget.
