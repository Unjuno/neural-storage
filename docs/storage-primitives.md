# Storage images and bounded arena

These primitives support the single-thread CPU storage-service simulator. They
implement a portable compressed-object image and an actual fixed-size byte arena.
They are not CUDA allocation kernels or a physical-GPU validation result.

## Packed image format, version 1

`encode_packed_image` first validates the canonical `PackedMatrix` layout and every
decoded page CRC. It then writes explicit little-endian integer fields. Native
structs, padding, host pointers and allocator state never enter the image.

The image begins with this fixed 64-byte header:

| Byte offset | Field | Width / type | Meaning and unit | Valid values / conditions |
|---|---|---|---|---|
| 0 | Magic | 8 bytes | Object-format identifier | ASCII `NSEIMG1` followed by a zero byte |
| 8 | Version | UINT32 | Format version, dimensionless | 1 |
| 12 | Header length | UINT32 | Bytes | 64 |
| 16 | Rows | UINT32 | Matrix element count, dimensionless | Positive |
| 20 | Columns | UINT32 | Matrix element count, dimensionless | Positive |
| 24 | Logical length | UINT64 | Bytes | Exactly rows times columns, computed in UINT64 |
| 32 | Page count | UINT64 | Count, dimensionless | Exactly enough 4,096-byte pages to cover logical length |
| 40 | Payload length | UINT64 | Bytes | At most logical length; zero is legal |
| 48 | Model count | UINT32 | Count, dimensionless | 0 through 8 |
| 52 | Reserved | UINT32 | Dimensionless | Zero |
| 56 | Body CRC | UINT32 | CRC-32 bit pattern | Covers every byte after the header |
| 60 | Header CRC | UINT32 | CRC-32 bit pattern | Covers header bytes 0 through 59 |

The body contains, in order:

1. Each model's one-byte type and 200 signed INT16 weights, for 401 bytes per model.
2. Each page's relative payload offset (UINT64), payload size (UINT32), selector
   (UINT32), decoded-page CRC (UINT32), and zero reserved field (UINT32), for 24 bytes.
3. The exact contiguous packed payload, without gaps or trailing data.

Signed weights use their 16-bit two's-complement encoding. Decoding explicitly
converts values above 32,767 by subtracting 65,536 before assigning INT16, avoiding
an implementation-defined unsigned-to-signed conversion. INT8 matrix semantics
remain scale 1, zero-point 0, with explicit signed-byte interpretation.

**Unit check:** row and column counts refer to elements. Each supported matrix
element is one byte, so their product is also the required logical byte count.
Header lengths, descriptor offsets and payload extents are measured in bytes.
`B` denotes an eight-bit byte and is not an SI base unit.

The decoder's configurable logical-data limit defaults to 64 MiB. It checks the
header, dimensions, limits, exact encoded length, outer CRCs, model types and every
descriptor before allocating arrays from those fields. Descriptor offsets must
form the canonical contiguous sequence; raw sizes, compressed sizes, selectors,
reserved fields and payload consumption must satisfy the existing codec rules.
After materialization, a 4 KiB tile is reused to verify every decoded page CRC.
An exception returns no partial admitted object. CRC is an accidental-corruption
check, not authentication.

The format is separate from `.nse` v1-v5. It preserves the existing packed page
payloads, model values and checksums but additionally records the tensor shape.
It does not itself provide transactions or durable commit; the journal/service
layer owns those responsibilities.

`PackedImage::payload_offset` records the exact payload start inside this image.
The service can keep native page/model/type metadata as host control-plane arrays,
release the decoded payload copy, and construct a `PackedView` whose payload points
into a pinned arena image. The serialized metadata remains in the image as well;
that native metadata mirror is a separate memory cost.

## Arena ownership and allocation

`StorageArena` allocates its complete byte backing vector at construction and
never resizes or moves it. Copy and move operations are disabled. An ordered chunk
map partitions those bytes into allocated and free extents.

Allocation chooses the first free chunk large enough for the requested bytes.
Zero-length allocations reject. Allocation can fail because total free capacity
is insufficient or because the free space is fragmented. Both leave existing
contents, ownership and used-byte accounting unchanged.

When a chosen chunk must split, the allocator inserts the remainder metadata
before publishing the allocation. If that insertion fails, the original free
chunk remains intact. After it succeeds, storing the allocation metadata and
copying the bytes cannot allocate or throw. A monotonic token may be consumed by
an unsuccessful allocation attempt; it is never reused.

An extent contains three UINT64 fields: allocation token, arena-relative byte
offset and byte length. Every read, pointer lookup and release checks all three
against the live chunk. Tokens are unique across arena instances within the
process, so a foreign extent cannot accidentally match the same offset and length.
Exhausting the token space rejects further allocations instead of wrapping.
Tokens are lifetime identities, not authentication secrets or persistent IDs.

Release keeps the allocated chunk's existing metadata node, marks it free, and
merges neighboring free nodes. It performs no allocation. A valid exact extent
can therefore be released by its RAII owner without a normal allocation-failure
path. Invalid, stale, partial, foreign and duplicate releases reject before any
state mutation. A caller that corrupts its own private RAII handle violates this
ownership contract.

`read` returns an owned copy. `data` returns a read-only pointer valid only while
the arena and that exact allocation lifetime remain live. Subsequent allocation
does not invalidate it because the backing vector is fixed. Releasing its extent
invalidates it even if the old physical bytes have not yet been overwritten.
Pinning must therefore retain both the arena and the extent until the last use.
The pointer is not a capability that automatically rechecks lifetime after return.

`capacity` and `used_bytes` count backing-array bytes and live extent bytes.
They exclude chunk-map nodes, host control-plane metadata, source/return copies,
prepared execution plans and allocator overhead. Fragmentation is not counted as
live bytes. No process-RSS or GPU-VRAM claim follows from these counters.

## Validation and limits

`test_storage_primitives.cpp` contains:

- An independently constructed 89-byte golden image using Python's explicit
  little-endian `struct` fields and `zlib.crc32` as the fixture source.
- Mixed raw/entropy/coordinate pages, zero payload, partial pages, signed-weight
  extrema, canonical re-encoding and dense-oracle matvec comparisons.
- Every truncation and every single-byte bit flip of the golden image; malformed
  lengths/types/offsets/reserved fields with correctly resealed outer checksums;
  invalid residual structures and decoded-page CRC failures.
- An independent occupancy-array oracle for 2,048 allocation/release steps with
  seed 714203, checking every live payload after every step.
- Fragmentation, two-sided coalescing, fixed pointer addresses, source mutation,
  stale/double/foreign extents, and exhaustion cases.
- A pinned arena-backed payload view using separate native metadata, compared
  against the independent dense result for all supported page kinds.

### H / T / D / C / U

| Item | Criterion |
|---|---|
| H | Valid images preserve exact bytes, signed model values and shapes; live extents never overlap and match the independent first-fit oracle. |
| T | Execute the whole deterministic primitive suite, including every golden truncation/bit flip and all 2,048 seeded arena steps; no early success stop. |
| D | PASS requires every equality and rejection check to succeed. A mismatch, accepted invalid image, stale extent accepted, or overwritten live allocation is FAIL. Missing device/concurrency testing remains UNCERTAIN for those domains. |
| C | Incorrect endian/signed conversion, outer-checksum reliance without page validation, metadata arithmetic overflow, fragmentation hidden by total-free-byte counts, or early release of a borrowed pointer can break the mechanism. |
| U | Integer comparison is exact for tested inputs. Finite tests do not cover every heap-failure/interleaving. Arena calls are single-threaded; thread-safe allocation, CUDA execution and physical fault behavior remain unverified. Timing uncertainty and a coverage factor are not assigned because no timing estimate is made. |

**ERROR CHECK:** image field boundaries and checksums are independently exercised;
signed conversion stays within INT16; canonical offsets bound pointer formation;
allocation metadata is established before publication; valid release allocates
nothing; lifetime validation includes token, offset and length.
