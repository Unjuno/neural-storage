# Neural storage contract for GPU-Native OS

## v0.2 implementation status

The CPU service now implements the functional ownership protocol through
`StorageService`, `ComputeJob`, `StorageScheduler`, a compressed byte arena,
portable object images and a recoverable journal. Read/create/update/delete,
rights epochs, pinned old content, cancellation before output publication,
automatic compute selection and reopen recovery are executable. See the
[implemented service contract](storage-service.md) and [CLI](storage-cli.md).

The original design discussion below still defines the **future device/OS
integration boundary**. The simulator advances synchronous prepare/compute/publish
phases; it does not implement page-kernel preemption, device acquire/release,
native GPU allocation or a live syscall inside the external OS repository.

## Status and scope

NSE is being developed as compressed storage that a GPU-native OS can use for
computation. The current milestone is a **CPU functional reference** for an owned,
validated compressed matrix and exact direct computation on supported coordinate
models. It is not a running storage subsystem inside GPU-Native OS. The adapter,
device ownership protocol, persistent page service, and scheduler integration
described below are proposals unless explicitly identified as current NSE behavior.

The OS sources inspected for this design are pinned to
[`Unjuno/gpu-native-os`, commit `cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05`](https://github.com/Unjuno/gpu-native-os/tree/cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05).
The root README describes v4.2, while that commit contains experiments through
v5.9. The source-level interfaces below, rather than README performance claims,
define the integration assumptions. No OS source is changed by this NSE milestone.

## 1. Observed interfaces and their limits

| Component | Fact from the inspected source | Consequence for NSE |
|---|---|---|
| v4.2 GNO-VM | A 4,096-byte page, 64 by 64 virtual-page entries, a separate ASID epoch, and a 64-entry software TLB | NSE's logical page size matches. Compressed payload extents still need their own descriptor table; a compressed offset is not an ordinary physical-page number. |
| v3.8 GNO-MM | A 64-bit handle contains a 32-bit generation and a 32-bit allocation-slot index. CPU capability operations check generation and free state. The declared allocation unit is 256 bytes, but the benchmark arena's actual payload is one `uint32_t` per slot. | The handle convention is useful. The source does not yet provide a general byte-addressable 1 MiB storage arena that NSE can directly adopt. |
| v3.7 GNO-SCHED | Four priority bands with eight slots each, an atomic next-tile cursor, and completed-tile accounting | A page operation is a natural bounded work item. The dependent row-collection phase needs explicit completion ordering. |
| v4.1 GNO-SELF | A fixed-stride array of 64-byte command strings; the CUDA source shown dispatches a limited set of commands in one thread | A new binary compute-job descriptor should be specified separately. Existing textual command storage is not an implemented NSE syscall ABI. |
| v3.0 GNO-VFS | Eight direct 256-byte blocks per regular file, for a maximum of 2,048 bytes per file in this ABI | A 4 KiB NSE page does not fit in one such file. Archive persistence requires a separate extent/object layer or a later VFS extension. |
| v5.9 GNO-HOIST | Sixteen ASIDs, 1,024 pages per address space, 512 `uint64_t` words per page, sparse/dense page modes, and generation-tagged IPC capabilities | Immutable NSE base pages plus separately versioned writes are a plausible fit. A `uint64_t` transaction workload is not automatically an INT8 tensor workload. |

Primary source references:

- [v4.2 VM declarations](https://github.com/Unjuno/gpu-native-os/blob/cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05/experiments/v42/kernel_abi_v42.h)
  and [CPU reference](https://github.com/Unjuno/gpu-native-os/blob/cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05/experiments/v42/runtime.py).
- [v3.8 allocation declarations](https://github.com/Unjuno/gpu-native-os/blob/cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05/experiments/v38/kernel_abi_v38.h)
  and [CPU arena and capability operations](https://github.com/Unjuno/gpu-native-os/blob/cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05/experiments/v38/runtime.py).
- [v3.7 tile scheduler](https://github.com/Unjuno/gpu-native-os/blob/cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05/experiments/v37/gno_v37_preemptive_megakernel.cu).
- [v4.1 command declarations](https://github.com/Unjuno/gpu-native-os/blob/cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05/experiments/v41/kernel_abi_v41.h)
  and [CUDA dispatcher](https://github.com/Unjuno/gpu-native-os/blob/cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05/experiments/v41/gno_v41_selfhost_megakernel.cu).
- [v3.0 VFS layout](https://github.com/Unjuno/gpu-native-os/blob/cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05/experiments/v30/kernel_abi.h).
- [v5.9 declarations](https://github.com/Unjuno/gpu-native-os/blob/cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05/experiments/v59/kernel_abi_v59.h)
  and [CPU implementation](https://github.com/Unjuno/gpu-native-os/blob/cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05/experiments/v59/v59_kernel.c).

### CPU and CUDA are separate validation boundaries

The inspected v4.2 interactive CPU translation function loads the ASID epoch for
each call. Its CUDA kernel loads an epoch once before processing its lookup loop.
The CUDA shared TLB also requires a defined concurrent publication protocol before
it can support general concurrent mapping changes. This review does not establish
live invalidation correctness on a device.

The v3.8 CPU capability API performs checks that are not present in the CUDA
benchmark's simple free helper. NSE must not infer that CPU handle-rejection tests
have validated a corresponding device lifetime protocol.

The v5.9 CPU implementation contains allocated pointers and a segmented linked
IPC ring. Its CUDA source contains a specialized IPC lookup kernel and supporting
primitives, rather than a complete port of that CPU runtime. A flat NSE adapter
therefore needs its own layout, ownership, and correctness checks.

These are source-level integration constraints; device correctness remains
unverified:

- [v4.2 CUDA VM source](https://github.com/Unjuno/gpu-native-os/blob/cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05/experiments/v42/gno_v42_vm_megakernel.cu).
- [v3.8 CUDA allocation source](https://github.com/Unjuno/gpu-native-os/blob/cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05/experiments/v38/gno_v38_mm_megakernel.cu).
- [v5.9 CUDA IPC source](https://github.com/Unjuno/gpu-native-os/blob/cce5f05dd5fdd3e9057ef35e858d5e5c47d8bb05/experiments/v59/gno_v59_hoist_megakernel.cu).

## 2. Current CPU admission and compute boundary

`PreparedMatvec` owns a private compressed snapshot. Admission validates the
layout and verifies every page's decoded CRC before the prepared object can be
used. The source `PackedMatrix` remains a separate object: later changes to it
must not alter the prepared snapshot. No pointer into caller-owned mutable model,
descriptor, or payload storage may survive admission.

Supported coordinate models can be compiled to exact bit-affine page programs.
Their matrix-vector products use summaries of the **current call's input vector**
and signed corrections for residual bytes. Unsupported coordinate models and
other codecs retain structural decoding of the admitted snapshot as a fallback.
The hot fallback shares the same admission-time CRC contract. Preparation is a cost that must
be counted separately from repeated use; it is not eliminated by direct compute.

Two distinct integrity contracts must remain visible:

| Path | Integrity boundary | Meaning |
|---|---|---|
| Existing checked decode/compute | The page is checked when decoded for consumption | This remains the reference behavior for externally supplied packed views. |
| Prepared snapshot compute | All pages are checked at admission; supported direct programs reuse the privately owned snapshot | Correctness assumes the admitted data and prepared metadata remain unchanged and the runtime memory is reliable during the prepared object's lifetime. |

A successful CRC at admission does not detect a later hardware memory error.
CRC is also not authentication. An OS implementation that needs continuing
integrity checking must add a documented revalidation/scrubbing policy and count
its cost. Neither an epoch number nor a cached success bit is a substitute for
validation after content changes.

The direct arithmetic path is exact within its stated integer model. Its speed
on a physical GPU is not established by the CPU implementation or by hypothetical
rates in the scheduling simulator.

## 3. Proposed flat object and tensor interfaces

This section specifies design requirements, not a finalized binary ABI.

Persistent/device-facing descriptors should contain fixed-width integer fields
for arena-relative offsets, byte lengths, logical page numbers, codec/model
indices, CRC values, and version/ownership information. Arena bases are supplied
separately for the execution environment. Descriptors must not embed host pointers,
`std::vector`, allocator state, or native C++ object representations.

The adapter needs explicit versioning, byte order, alignment, reserved-field rules,
and validated offset/length bounds before any descriptor is published. The
existing `.nse` wire format is little endian; it does not make arbitrary CPU and
CUDA struct layouts interchangeable. The current C++ prepared object is not an
implementation of this proposed C/device ABI.

### Identity and validity are separate

| Field or concept | Purpose | Change/reuse rule |
|---|---|---|
| Object slot and generation | Identify a live descriptor slot and reject a stale handle | Advance generation when a slot is reused. The initial adapter should retire a slot before generation wrap, rather than silently making old handles valid again. |
| Content version | Identify the exact model, payload, descriptors, and compiled program admitted together | Any change creates a new version and requires admission. A CRC cache is keyed to this immutable version. |
| Mapping/capability epoch | Identify current address-space mapping and access rights | Permission or mapping changes invalidate the relevant access authorization without pretending that the stored bytes changed. |
| Owner ASID and access rights | Define who may read, compute, publish, or retire an object | Capability validation precedes job admission. Sharing does not transfer ownership implicitly. |

Use a separate tensor view for rows, columns, element type, byte order, and any
stride. A storage byte range alone does not imply a matrix shape or numeric type.
The present matrix-vector operation is contiguous and row-major; an adapter must
reject unsupported strides instead of reinterpreting them.

### Units and numeric assumptions

| Quantity/type | Meaning and unit | Definition/range and assumption |
|---|---|---|
| Logical page length | Byte count, `B` | One full page is 4,096 B, or 4 KiB; a final page may be shorter. A byte is an 8-bit octet. `B` is an information unit, not an SI base unit. |
| Arena offset/extent | Bytes from a supplied arena base | Unsigned integer offset and length; validate both against the containing arena before resolving an address. |
| Matrix/input element | Dimensionless signed integer, INT8 | Values from -128 through 127; two's-complement byte interpretation, scale 1, zero-point 0. There is no approximate quantization in this operation. |
| Output accumulator | Dimensionless signed integer, INT64 | Exact integer products and sums within the supported shape bounds; no floating-point or tensor-core equivalence is assumed. |
| Shape | Dimensionless positive element counts | Rows and columns use the supported unsigned 32-bit shape domain, subject to addressability/allocation checks. |
| Handle/version/epoch | Dimensionless identifier | Fixed-width unsigned integer with an explicit wrap and retirement rule. These are not elapsed-time measurements. |
| Time, if later measured | Seconds, SI unit `s` | Reported microseconds must come from an identified measurement method or be labeled hypothetical simulation results. |

**Unit check:** storage offsets and extents refer to bytes, whereas row and column
indices refer to elements. INT8 makes one element occupy one byte in this operation;
that coincidence must not be generalized to the v5.9 OS's 8-byte `uint64_t` values.
A page containing 512 such words occupies the same 4,096 bytes but has a different
element count and numeric interpretation.

## 4. Proposed page-job lifecycle

1. **Admit:** validate all ranges, model types, page structure, and integrity into a
   new owned snapshot. Failed admission does not publish a usable object handle.
2. **Publish:** make a fully initialized descriptor visible under a defined
   publication protocol. Device acquire/release behavior remains to be implemented
   and verified; this document does not claim it exists in the current OS.
3. **Pin:** after checking capability and generation, retain the exact content
   version for the job. Its extents cannot be reclaimed while that job uses them.
4. **Execute page work:** use direct supported programs or the admitted fallback; produce
   private partial results and per-page completion status.
5. **Collect and commit:** publish final row results only when all required page work
   succeeds. Define whether access revocation aborts an in-flight job; the proposed
   initial adapter uses cancellation at page boundaries and suppresses publication
   after cancellation is observed.
6. **Retire:** block new jobs, let existing pins drain or cancel their work according
   to policy, then reclaim extents and advance the slot generation.

Page-boundary cancellation is cooperative, not instantaneous device preemption.
A bounded page size provides a bound on work-item size, not a calibrated bound on
GPU latency. Entropy decoding, contention, and scheduling delay must be included
before making a time guarantee.

Writes should create a new immutable version, initially through copy-on-write or a
separate page overlay. A transactional OS can publish the new version at commit;
uncommitted data must not change an already prepared object. Crash recovery,
durable publication, and device-initiated storage I/O remain separate milestones.
The current `.nse` archive API does not itself provide these guarantees.

## 5. Proposed adapter validation: H / T / D / C / U

This protocol applies to the **future adapter simulation**. It is not a report that
the following adapter tests have already run.

| Item | Protocol |
|---|---|
| **H: falsifiable hypothesis** | For an immutable admitted snapshot, the adapter produces exactly the checked dense-reference INT64 output. Stale generations, invalid extents, missing read/compute rights, failed admission, and cancelled jobs never publish successful output. Evaluate during one reproducible CPU simulator run with recorded source commit and seed. |
| **T: minimum verification** | Cover all supported codecs and residual forms, shape/page boundary crossings, negative INT8 values, malformed descriptors, CRC failures, snapshot isolation after source mutation, slot reuse, version replacement, rights revocation, pin-drain retirement, and cancellation before/after page completion. Add at least 256 seeded lifecycle traces with an independent simple state-machine oracle; record trace lengths and seeds. Stop at the first mismatch, retain its trace, and do not treat an early stop as a pass. |
| **D: decision** | PASS only if every required scenario and trace completes with zero numeric/state mismatches, zero premature reclamations, and zero invalid successful publications. Any counterexample is FAIL. Missing scenarios, incomplete runs, unavailable device checks, or an unspecified memory-order contract are UNCERTAIN for their respective claims. CPU PASS does not imply device PASS. |
| **C: competing explanation/failure mode** | A claimed gain may come only from moving CRC work to admission, reusing a stale vector summary, excluding metadata/scratch, or using a favorable structured fixture. Exercise fresh vectors, dense/general-model fallbacks, different shapes, and cold admission as well as repeated use. Count each phase separately. |
| **U: uncertainty** | Integer functional comparison is exact for tested inputs. Finite coverage is not a proof for every input or concurrent interleaving. Physical GPU scheduling, memory ordering, cache/occupancy behavior, device faults, and end-to-end performance are uncalibrated. A combined timing uncertainty `u_c` and coverage factor `k` are not estimated; no device confidence interval is available. |

The hardware/clock/batch fields for a future timing report must be explicit. The
CPU functional simulation has no GPU clock and does not establish a physical GPU
throughput or latency distribution. Exact operation and allocation counts may be
reported as algorithmic evidence with their input shapes and preparation scope.

## 6. Order of work

1. Validate exact direct arithmetic and fallbacks in the CPU storage reference.
2. Add the flat adapter simulator and version/capability/lifetime tests in NSE.
3. Connect page work and row completion to a model of the OS tile scheduler.
4. Specify write publication, overlay compaction, and recovery independently.
5. Validate an actual device implementation when GPU execution is selected.

This links three disciplines without treating them as interchangeable:
lossless compression controls representation size, integer linear algebra controls
result equivalence, and operating-system concurrency controls whether a result was
computed from a live authorized snapshot. An optimization must satisfy all three.
