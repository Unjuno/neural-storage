# Storage service v0.2: executable CPU simulation contract

## 1. Completion boundary

This version connects storage-object creation, checked reads, copy-on-write
updates, bounded model optimization, deletion, access-right changes, exact matrix
computation, automatic execution-route selection, arena allocation and journal
recovery into one executable CPU service. These operations are implemented rather
than merely proposed in an architecture document.

The completion claim is **a functional storage-service simulation**. The service
is not running inside `gpu-native-os`; it has no GPU-resident allocator or
GPU-initiated file I/O. Its host scheduler advances synchronous CPU phases, not
preemptible GPU page kernels. Existing CUDA sources retain their separate device
validation boundary. No GPU time, speedup or physical power-cut result is inferred
from CPU functional tests.

The integration reference remains the OS source reviewed in
[the GPU-native OS contract](gpu-native-os-contract.md). The storage repository
provides the simulator and pointer-free interface records; the separate OS
repository is not changed by this implementation.

Primary implementation references:

- [Service API](../include/nse/storage.h) and [service implementation](../src/storage.cpp).
- [Fixed arena](../include/nse/storage_arena.h) and [portable object images](../include/nse/storage_image.h).
- [Execution selection](../include/nse/dispatch.h) and [selection protocol](dispatch.md).
- [Persistent snapshot journal](journal.md).
- [Direct-compute derivation](direct-compute.md).

## 2. Numeric, ownership and execution assumptions

The simulator requires C++17, 8-bit bytes and the fixed-width integer types used
by NSE. Persistent operation additionally uses the Linux/POSIX journal backend
with 64-bit file offsets. Each service instance is single-threaded: calls and job
steps must be serialized by the caller. The journal holds one exclusive advisory
writer lock for the service lifetime; cooperating writers must use the same lock.

Objects are contiguous row-major matrices. Dimensions are positive `uint32_t`
counts, with their product checked against the per-object logical-byte bound.
One matrix element is one signed INT8 two's-complement byte, scale 1 and zero-point
0. Matvec accumulation is exact INT64. No implicit floating-point, arbitrary
quantization, transpose, stride or tensor-core semantics are provided.

An imported object's model bank, page descriptors, sizes and page CRCs are checked
before its encoded image is admitted into the arena. Published versions are
immutable. Native directory/model metadata is retained in host control state; the
compressed payload has no second retained host-vector mirror. `PackedView` points
to the payload inside the fixed arena and to the separately admitted host metadata.
Materializing a `PackedMatrix` for compute preparation creates a temporary copy.

`read` decodes and verifies only the intersecting pages using a 4 KiB tile.
Prepared compute verifies its candidates before selection and then uses the
private immutable representation's integrity contract. Admission does not detect
later hardware faults in retained metadata or prepared arrays. CRC is an
accidental-corruption check, not cryptographic authentication.

## 3. Identity, rights and stale-reference rules

### Pointer-free interface records

`StorageCapability` contains four `uint64_t` fields followed by two `uint32_t`
fields; its native size is asserted to be 40 bytes.

| Field | Meaning | Validation |
|---|---|---|
| `session` | Identity of the current service instance | Must match the instance handling the request |
| `handle` | Object-table slot and its allocation generation | Slot must be live and its generation must match |
| `content_version` | Exact immutable object version | Must match for ordinary operations; already admitted jobs can pin an older version |
| `access_epoch` | Current grant generation for this caller | Must match the stored access entry |
| `asid` | Caller address-space identifier | Must equal the identity supplied by the trusted scheduler |
| `rights` | Requested subset of granted rights | Must be nonzero, granted, and include the operation's required right |

`StorageInfo` is a 56-byte native record containing handle, content version,
logical bytes, stored image bytes, arena offset, rows, columns, owner and a zero
reserved field. Neither record contains a host pointer. These are in-memory ABI
checks; the persistent format below is separately encoded little endian rather
than dumping either native record.

### Sessions are deliberately ephemeral

Session IDs come from a process-local nonwrapping counter. A reopen inside that
process obtains a new session; the counter is not a globally unique identity
across process restarts. **Capabilities must not be serialized or reused across
process lifetimes.** Durable object handles are stored in the journal, and clients
reacquire capabilities using `capability` or `list` after reopening the service.

The ASID argument is trusted scheduler context in this simulation. These records
are neither secret bearer tokens nor a process sandbox, and their numeric fields
do not authenticate an arbitrary external caller.

### Rights and versions

The rights bits are Read 1, Write 2, Compute 4 and Manage 8. The owner retains all
four. `grant` can give a non-owner a nonempty subset of Read/Write/Compute; Manage
is not delegated. Owner rights cannot be revoked through this API.

Every change to an existing grant increments its access epoch. Revocation keeps
a zero-rights tombstone so regranting to the same ASID cannot revive an older
capability. Tombstones count against the configured grant limit. Epoch exhaustion
rejects another change instead of wrapping. Changing another ASID's rights does
not invalidate the owner's capability.

Each create or content replacement consumes a new content version from the
service-wide nonwrapping sequence. Updates keep the object handle but make an
ordinary capability for the previous content version stale. The updater receives
a capability for the new version. Other clients reacquire theirs.

Deleting an object prevents new operations immediately after commit. Reusing its
slot advances the slot generation; a maximally numbered generation is retired
instead of wrapped. Handle generation, content version and access epoch therefore
serve different purposes and are never treated as interchangeable counters.

## 4. Mutation and arena lifetime

| Operation | Implemented behavior |
|---|---|
| `create` | Validate an existing packed matrix, encode its portable object image, allocate the image and publish a new handle/version |
| `create_bytes` | Compare raw pages with one coordinate candidate fitted on at most the first 4 KiB; retain the candidate only when its payload plus the complete 401-byte model/type bank is strictly smaller |
| `read` | Validate capability and range, then return exact bytes from intersecting checked pages |
| `write` | Re-encode changed pages against raw and every retained model; preserve untouched encoded page bytes; publish a new immutable version |
| `optimize` | Decode the object, refit the bounded raw/coordinate alternatives, and replace it only when packed-array bytes strictly decrease |
| `grant` / `revoke` | Update the target ASID's rights and epoch through the same commit boundary |
| `erase` | Remove the current object from the live table; retain old pinned storage until its owners release it |

The arena is a fixed backing byte vector with first-fit contiguous allocation.
Allocation extents have lifetime tokens and relative offsets. Allocated/free
chunks partition the backing bytes. Valid release needs no allocation and
coalesces neighboring free chunks. The arena is a CPU reference allocator, not a
device malloc implementation or a compactor; fragmentation can reject an extent
even when the total free byte count would be sufficient.

A content update allocates and validates its replacement before publishing it.
Both old and new images can coexist, so an update needs transient arena space for
the complete replacement. A queued compute job holds a shared owner for its
original version. That version's extent cannot be reused until the job completes,
cancels, fails or is destroyed. This is version pinning, not an unsafe raw-pointer
cache.

Although only changed pages are re-encoded by `write`, the operation copies the
whole encoded object into a new arena image and validates the new object. In
persistent mode, every mutation also appends a complete service snapshot. The
implementation therefore does not claim end-to-end write cost proportional only
to changed bytes.

### Atomic publication

Mutations first construct a candidate state. Existing versions are shared by
ownership; any new extent belongs to a candidate version. Validation, allocation
or serialization failure releases candidate-only ownership and leaves the
published state unchanged.

With a journal, the candidate snapshot is appended and synchronized before the
service switches its current state. Publication is a no-allocation state move.
The old state then releases unpinned versions; pinned jobs retain their own
references. Without a journal, that same final state move is the in-memory commit.

If journal writing or synchronization makes the outcome uncertain, the service
requires close/reopen recovery. It must not continue pretending that the old
in-memory state establishes which snapshot is on disk. A complete commit can
survive even when its acknowledgement did not return; the journal documents this
boundary. Pre-I/O argument rejection does not have that uncertain-write meaning.

## 5. Compute jobs and the phase scheduler

Submitting a job validates Compute access, checks the input length, copies the
input vector and pins the current content version. Later caller changes to the
input vector do not affect the submitted job.

Each `step()` performs at most one of three synchronous CPU phases:

1. **Prepare:** reconstruct and admit execution candidates; choose a fitting route.
2. **Compute:** execute the chosen exact route into private staged output.
3. **Publish:** move staged output into the completed result after another access check.

Authorization is checked before each phase. A newer content version alone does
not cancel an already admitted job: it computes its pinned version and reports
that version. Revocation/regrant epoch changes, deletion/slot reuse, explicit
cancellation, service closure or an uncertain journal state suppress future
publication. Output cannot be obtained from a queued, prepared, computed,
cancelled or failed job. Revocation does not recall results already published by
a completed job.

Terminal jobs release their version pin, prepared representation, input and staged
buffers. A completed job retains its published output. Pending jobs and computed
results are volatile and are not included in persistent service snapshots.

The scheduler has four strict priorities, zero highest, a configurable count
limit and round-robin order within a priority. It rejects duplicate queued jobs,
invalid priorities and capacity overflow. A tick advances one job phase and
requeues unfinished work. Lower priorities can starve under a continuous higher
priority load.

**A phase is not preemptible.** In particular, preparation can construct full
plaintext and multiple candidate representations, and compute runs a complete
matvec. Cancellation is observed between those phases. The scheduler does not
provide page-boundary preemption or a bound in microseconds.

## 6. Automatic computation selection and memory accounts

The dispatcher admits direct programs, exact whole-row dictionaries and dense
matrices. Different rows are merged only after full byte equality, never merely
because their CRCs match. All routes produce the same signed-INT8/INT64 result.

A candidate must fit the configured logical working-array budget. Among fitting
candidates, a deterministic source-level work proxy chooses the smallest estimate;
ties prefer fewer logical bytes and then a stable route order. Only the selected
representation survives preparation. The proxy counts specified operations and
is not calibrated GPU latency, energy or a universally optimal cost model. See
[dispatch.md](dispatch.md) for the complete counts and selection assumptions.

The following accounts must remain separate:

| Account | Includes | Excludes |
|---|---|---|
| Arena capacity | The fixed backing byte vector allocated when the service is created | Host maps, metadata and compute candidates |
| `arena_used_bytes` | Current encoded images plus still-pinned older images | Unused backing capacity; host metadata |
| `current_object_bytes` | Only currently published object-image lengths | Retired versions still pinned by jobs |
| Dispatcher working bytes | Selected representation, retained estimate records, input, output and required numerical workspace | Arena backing memory and temporary preparation candidates |
| Host control state / preparation peak | Native model/directory metadata, slot and grant maps, temporary images, full plaintext candidates and serialization buffers | Not constrained by the arena-byte limit |

The service does not provide a total process-RSS or physical-VRAM limit by adding
only arena-used bytes and a selected route estimate. Default limits reserve a
64 MiB arena, allow a 64 MiB logical object, 1,024 object slots and 64 access
entries per object. Supported configured maxima are 1 GiB for arena/logical-object
limits, 4,096 slots and 256 access entries. The logical-object limit applies to
each object, while arena capacity applies to all encoded images and pins together.

## 7. Portable persistent service snapshot

The service snapshot is an opaque journal payload containing explicit
little-endian scalars, sorted access entries and portable object images. It is
separate from both the `.nse` archive formats and native C++ layouts. Session IDs,
raw pointers, arena offsets, allocation tokens, pending jobs and prepared compute
caches are not persisted. Arena extents are rebuilt and objects revalidated during
recovery.

### Snapshot header: 24 bytes

| Offset | Width | Value |
|---:|---:|---|
| 0 | 8 B | ASCII `NSESIM02` |
| 8 | 4 B | Snapshot format version, 1 |
| 12 | 4 B | Number of serialized slots |
| 16 | 8 B | Next content-version number |

### Each slot: 40 fixed bytes, access entries, then image

| Relative offset | Width | Value |
|---:|---:|---|
| 0 | 4 B | Slot generation |
| 4 | 4 B | Live flag, zero or one |
| 8 | 4 B | Retired flag, zero or one |
| 12 | 4 B | Owner ASID; zero for a nonlive slot |
| 16 | 8 B | Current content version; zero for a nonlive slot |
| 24 | 4 B | Access-entry count |
| 28 | 4 B | Reserved, zero |
| 32 | 8 B | Object-image byte length |

Each following 16-byte access entry contains ASID (`uint32_t`), rights
(`uint32_t`) and epoch (`uint64_t`). Entries appear in strictly increasing ASID
order. An image immediately follows those entries. Nonlive slots have no access
entries or image. Live slots require the owner entry with all rights, a distinct
nonzero content version below the next-version counter, and a validated object
image. A final four-byte CRC covers all preceding snapshot bytes.

The serialized table ends at the last previously allocated slot, omitting only
the trailing never-allocated (generation zero) slots. Deleted and retired
generations are preserved. The existing reader accepts both full and shorter
slot tables and reconstructs the configured suffix as empty. Reopening with
fewer slots than recorded is rejected even if only a few objects are live.
An increased limit can supply additional empty slots.
Reducing logical, grant or arena limits can also reject an existing snapshot; such
rejection is not permission to discard it.

### Variables and units for exact size / handle reasoning

| Symbol | 意味（日本語） | Unit | Definition | Domain / assumption | Type |
|---|---|---|---|---|---|
| s | 永続化するスロット数 | 1 | Number recorded in the snapshot header | At most configured object limit | Scalar integer |
| g_i | スロットiのアクセス項目数 | 1 | Includes active entries and revoked tombstones | Zero for nonlive slots; bounded by configured grant limit | Scalar integer |
| B_i | スロットiのオブジェクトイメージ長 | B | Encoded object header, models, descriptors and payload | Zero for nonlive slots | Scalar byte count |
| L | サービススナップショット長 | B | 28 plus 40 per slot, 16 per access entry, and all image bytes | Subject to journal record bound | Scalar byte count |
| I | オブジェクトスロット番号 | 1 | Index in the service slot table | Unsigned 32-bit, additionally bounded by the configured table | Scalar integer |
| G | オブジェクト世代 | 1 | Allocation generation for a live slot | One through `UINT32_MAX`; no reuse after exhaustion | Scalar integer |
| h | 永続オブジェクトハンドル | 1 | High 32 bits are G; low 32 bits are I | Unsigned 64-bit identifier | Scalar integer |

The exact snapshot size is the 24-byte header plus four-byte final CRC, 40 bytes
for each slot, 16 bytes for every access entry and every object image. All terms
are byte counts after multiplying their dimensionless entry counts by bytes per
entry. The handle combines two identifiers, not storage addresses or timestamps.
One INT8 element occupies one byte, so logical element counts coincide with byte
counts for this operation; that does not generalize to wider OS data types.

### Recovery checks

The journal first validates complete record framing/checksums and recovers the
latest complete payload. The service then checks its own snapshot CRC, magic,
version, table bounds, flags, reserved fields, grant order/rights/epochs, owner
entry, unique live content versions and image lengths. Each object image verifies
its header/body checksums, shape, model types, descriptors and decoded page CRCs
before entering the rebuilt arena. A failure rejects the service opening; a partly
loaded candidate state releases its arena extents through normal ownership.

Recovery restores durable object generations, content versions and grants. Clients
must reacquire ephemeral capabilities, and pending computations must be resubmitted.
The journal's suffix-cut tests establish the specified CPU recovery model, not
arbitrary hardware write ordering or a device's power-failure guarantees.

## 8. H / T / D / C / U completion protocol

| Item | Required evidence |
|---|---|
| H | Under the stated integer, identity and serialized-call assumptions, admitted reads and compute results equal the byte/dense reference; mutations publish one immutable state; stale or revoked access cannot publish a new result; reopen restores the last complete valid snapshot. |
| T | Run the full service/arena/image/dispatcher/journal suites and the end-to-end CLI scenario. Include mixed codecs, crossing/tail writes, pinned-old-version jobs, regrant epochs, delete/reuse, owner/non-owner rights, cancellation after compute before publication, queue order/capacity, resource failure rollback, reopen, malformed images/snapshots and journal suffix cuts. Execute every checked-in deterministic case; an early failure is not a pass. |
| D | PASS requires exact bytes and INT64 outputs, correct version/epoch transitions, no premature extent reuse, no output before successful publication, rejected malformed state, budget-respecting selected arrays, recoverable complete commits and a successful integrated scenario. Any counterexample is FAIL. Missing GPU compilation, device execution or power-cut evidence remains UNCERTAIN for those separate claims. |
| C | Apparent gains may come from a favorable repeated-row fixture, omitted first-use work, uncounted host/preparation memory, or a changed integrity contract. A small final object does not remove full-image copy and full-snapshot journal writes. Strict priority is not a latency guarantee. |
| U | Integer/reference comparisons and state transitions are exact for tested cases. Finite cases do not enumerate every input or failure interleaving. The scheduler is serialized; GPU memory ordering and concurrency are unverified. No timing uncertainty interval or coverage factor is estimated. |

### ERROR CHECK

- Ordinary reads/writes require the current content version; admitted jobs pin
  their original version and recheck live handle and rights epochs before publication.
- Updates, access changes and deletion use the same journal-before-publication
  boundary.
- Native metadata views resolve payload pointers only inside a live owned extent.
- Terminal jobs release pins; delete/reuse cannot validate an old generation.
- Revoked ASID tombstones retain epochs so regranting does not resurrect old access.
- Session identity is process-local; persistent handles and ephemeral capabilities
  are not interchangeable.
- Arena, selected compute arrays, preparation peaks and durable log growth are
  separate costs.

This integrated reference connects three disciplines: compression determines the
stored representation, integer algebra determines exact computation, and operating
system lifetime/transaction rules determine which version may be observed. CPU
completion requires all three contracts to hold together.
