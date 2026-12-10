# Running the storage-service simulator

`nse_store` is an executable single-thread CPU reference for persistent neural
storage. It uses the real storage-service API, fixed byte arena, versioned object
ownership, checked compressed images, route selection and POSIX snapshot journal.
It does not execute a GPU kernel or attach to a running GPU-native OS.

## Build and run the complete demonstration

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
./build/nse_store --demo
```

The demo creates its own temporary journal and checks actual results at each
stage. It covers creation/compression, cross-page reads and writes, an old compute
job pinned across an update, permission revocation after computation but before
publication, slot generation reuse, direct/dictionary/dense route selection,
priority scheduling, a smaller refitted representation, reopen/recovery, and
repair of an injected incomplete final record followed by another commit.

All demo matrix-vector results are compared with an independent signed-INT8/INT64
dense calculation. The demo uses 32-by-256 matrices, input-vector length 256, a
1 MiB arena, 64 KiB logical-object limit, 16 object slots and 8 access entries per
object. Random bytes use `std::mt19937` seed 82019. No timing result is reported.

The incomplete-record demonstration deliberately truncates a newly generated
last record in its private temporary journal. This is a reproducible storage-fault
simulation; it does not reproduce a physical power failure or establish behavior
for every filesystem/device failure. The demo removes only its own temporary
directory after completion.

## Initialize a journal explicitly

```sh
./build/nse_store init my-store.nsej
```

Initialization refuses an existing pathname, including an empty file or symlink.
It stages a valid journal in a private directory on the same filesystem, publishes
it with an exclusive hard link, and synchronizes the parent directory. All other
commands require an already initialized regular journal file. Mistyping a journal
name for `read`, `put`, `ls`, or another command does not intentionally create one.
Journal paths must remain stable while a command is running; all writers must
cooperate with the journal's exclusive advisory lock.

Normal CLI operations use the default service limits: a 64 MiB arena, a 64 MiB
logical-object limit, 1,024 object slots, and 64 access entries per object. The
arena includes complete encoded object images, including their metadata. A raw
64 MiB matrix therefore does not fit merely because its payload equals the arena
capacity. Copy-on-write updates also need room for the old and new versions until
old jobs release their pins.

## Command reference

| Command | Operation |
|---|---|
| `init JOURNAL` | Create a fresh empty journal exclusively |
| `put JOURNAL ASID ROWS COLS INPUT` | Admit raw byte input, fitting a bounded coordinate candidate and retaining it only when smaller |
| `import JOURNAL ASID ROWS COLS ARCHIVE` | Admit an existing `.nse` archive with the explicitly supplied shape |
| `ls JOURNAL ASID` | List objects accessible to this caller ASID |
| `read JOURNAL ASID HANDLE OFFSET LENGTH OUTPUT` | Decode and CRC-check the requested byte range into a new output file |
| `write JOURNAL ASID HANDLE OFFSET INPUT` | Publish a new version with a bounded byte-range replacement |
| `matvec JOURNAL ASID HANDLE VECTOR OUTPUT [BUDGET]` | Select an eligible execution route within the optional logical-array budget, compute and publish exact INT64 output |
| `grant JOURNAL ASID HANDLE TARGET RIGHTS` | Give another ASID the stated non-management rights, advancing its access epoch when replacing a prior grant |
| `revoke JOURNAL ASID HANDLE TARGET` | Revoke the target ASID's access |
| `erase JOURNAL ASID HANDLE` | Remove the current object and invalidate its handle generation |
| `optimize JOURNAL ASID HANDLE` | Refit a bounded coordinate candidate and publish it only when the complete packed arrays shrink |

Every integer argument is a strict decimal unsigned integer: negative signs,
fractions, trailing characters and out-of-range values reject. Rows and columns
must be positive UINT32 values. ASIDs and rights are UINT32. Handles, offsets,
lengths and budgets are UINT64. A zero read length and an empty write are allowed
within valid range bounds. The service rejects shape, permission and capacity
violations before successful publication.

### Numeric and file contracts

| Field / file | Meaning | Unit | Type / range | Condition |
|---|---|---|---|---|
| `ROWS`, `COLS` | Matrix shape, row-major | Element counts, dimensionless | Positive UINT32 | Product equals input/archive logical byte length |
| `INPUT` for put/write | Exact data bytes | Bytes | Eight-bit octets | Put must match the matrix shape; write must fit the selected range |
| `VECTOR` | Current input vector | Dimensionless numeric values; one byte per element | Two's-complement INT8, -128 through 127 | Exact length equals columns |
| Matvec `OUTPUT` | Exact result vector | Dimensionless numeric values; eight bytes per row | Little-endian signed INT64 | Scale 1, zero-point 0, no floating-point approximation |
| `OFFSET`, `LENGTH` | Logical byte interval | Bytes | UINT64 | Range must fit the admitted object |
| `BUDGET` | Selected execution route's logical arrays, input, output and workspace | Bytes | UINT64 | Preparation peaks and allocator/control overhead are excluded |
| `HANDLE` | Object slot plus generation | Dimensionless identifier | UINT64 | Must identify a currently live object |
| `ASID`, `TARGET` | Caller / recipient address-space identity | Dimensionless identifier | UINT32 | Supplied by the trusted simulation boundary |
| `RIGHTS` | Access mask | Dimensionless bit pattern | Read 1, write 2, compute 4 | Combine by bitwise OR; grant mask 1 through 7 |

**Unit check:** the current tensor element is one byte, so shape element count and
logical byte count coincide. An output row is eight bytes because accumulation is
INT64. Byte lengths cannot be reused as INT64 element counts. A byte is an
information unit, not an SI base unit.

All output files are opened with exclusive creation and refuse overwrite. A
failed output write removes the newly created incomplete output. Inputs must be
regular files and must remain unchanged during an operation. Read output contains
raw bytes. Matvec output contains explicit little-endian INT64 words; it is not a
native C++ memory dump or a textual number list.

## Example workflow

This optional Python snippet creates test input; the storage engine itself has no
Python dependency:

```sh
python3 - <<'PY'
from pathlib import Path
Path('matrix.bin').write_bytes(bytes(range(256)) * 32)
Path('vector.bin').write_bytes(bytes([1]) * 256)
Path('patch.bin').write_bytes(bytes([128, 127, 0, 255]))
PY

./build/nse_store init example.nsej
./build/nse_store put example.nsej 7 32 256 matrix.bin
./build/nse_store ls example.nsej 7
```

Use the `handle` printed by `put` in the following commands. The shell variable
below is deliberately a placeholder rather than an assumed fixed handle:

```sh
object_handle=HANDLE_PRINTED_BY_PUT
./build/nse_store matvec example.nsej 7 "$object_handle" vector.bin result.i64
./build/nse_store write example.nsej 7 "$object_handle" 4094 patch.bin
./build/nse_store read example.nsej 7 "$object_handle" 4090 16 segment.bin
./build/nse_store grant example.nsej 7 "$object_handle" 11 5
./build/nse_store matvec example.nsej 11 "$object_handle" vector.bin shared-result.i64
./build/nse_store revoke example.nsej 7 "$object_handle" 11
./build/nse_store optimize example.nsej 7 "$object_handle"
```

The mask 5 grants read and compute, without write or management permission.
An object handle stays stable across successful content updates. Content versions
change, and the CLI reacquires a current capability after opening the journal.
Erasing and recreating a slot changes its generation, so the old handle rejects.

This is an access-control state-machine simulation. A CLI user can supply an ASID
argument; that argument is not host authentication. In an OS integration the trusted
scheduler must supply the caller identity. The CLI does not provide a process
sandbox, authentication server or cryptographic bearer capabilities.

## Computation, cancellation and persistence boundaries

Each compute job has three synchronous CPU phases: prepare, compute, publish.
The service checks cancellation and revocation between phases. Results computed
before a revocation remain private until successful publication. A phase is not
preemptible, is not a GPU page kernel, and has no calibrated time bound.

The C++ scheduler provides four priorities and a default queue capacity of 32.
The CLI finishes one submitted operation synchronously; the demo exercises
multiple in-process jobs, priorities, pinning and revocation. Separate CLI
processes serialize through the exclusive journal lock. There is no persistent
daemon receiving concurrent external cancellation commands.

The journal records complete immutable service snapshots. A successful mutation
is acknowledged after its record is synchronized. Recovery verifies complete
records and repairs an incomplete final append under the documented journal
rules. Complete corruption rejects rather than silently selecting an older state.
A write/sync error can have an uncertain persistence outcome; reopen and recover
before continuing. See [journal protocol](journal.md) and
[image/arena ownership](storage-primitives.md).

The journal currently grows with complete snapshots; online checkpoint compaction
is outside this CLI's contract. Host metadata and candidate construction can use
more memory than the bounded compressed arena or selected hot-route array total.
The route selector minimizes its declared deterministic work proxy among fitting
candidates, not measured GPU latency. See [route selection](dispatch.md).

### H / T / D / C / U

| Item | Definition |
|---|---|
| H | The end-to-end simulator preserves exact bytes and INT64 results across version changes and clean/partial-record recovery; cancelled, revoked and stale work publishes no successful result. |
| T | Execute every `--demo` stage and the service/journal/arena/dispatch test suites. Verify command-level raw/import input, binary output, bounds, masks, overwrite refusal and missing-journal refusal. No early-success stop. |
| D | PASS requires all byte/state/output comparisons and expected rejections. Any incorrect publication, version mix, recovery mismatch or overwrite is FAIL. Unrun hardware/concurrency behavior is UNCERTAIN. |
| C | An apparent success could omit stale-version jobs, reuse a stale input summary, ignore permission epochs, hide metadata/old pinned allocations, or truncate a committed middle record instead of detecting corruption. |
| U | Tested integer/state outcomes are exact but finite. The injected truncated append is a model of one fault boundary. Physical GPU execution, live OS integration, device failure distributions and timing uncertainty are not established. |

### Opt-in adaptive journal writes

Prefix a mutating command with `--delta` (for example,
`nse_store --delta write JOURNAL ASID HANDLE OFFSET INPUT`) to allow a
smaller checked replacement-run journal record. The first commit is full,
and full fallback is automatic. The option applies to that invocation only;
new readers can reopen either record format without a flag. Do not reopen
a log containing v2 records with an older binary. See
[format and validation](adaptive-journal-delta.md).
