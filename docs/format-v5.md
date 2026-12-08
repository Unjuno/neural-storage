# NSE v5: compact page directory

V5 retains the v4 page codecs and typed model records, and replaces the fixed 12-byte page directory with two independently encoded columns. All multibyte fixed-width integers are little endian. The file is a header, model bank, encoded directory, then page payloads in logical page order. It is an explicit byte format, never a dump of a C++ structure.

## Header

| Offset | Bytes | Meaning |
|---:|---:|---|
| 0 | 8 | Magic `4e 53 45 35 0d 0a 1a 0a` |
| 8 | 4 | Version, exactly 5 |
| 12 | 4 | Page size, exactly 4096 |
| 16 | 8 | Original byte length |
| 24 | 8 | Page count, exactly the ceiling of original length divided by 4096 |
| 32 | 4 | Model-bank byte length, at most 3240 |
| 36 | 4 | CRC-32 of the model bank |
| 40 | 4 | CRC-32 of the stored, encoded directory |
| 44 | 4 | CRC-32 of header bytes 0 through 43 |
| 48 | 8 | Encoded-directory byte length |
| 56 | 4 | Directory flags, 0 through 3 |
| 60 | 4 | CRC-32 of header bytes 0 through 59 |

CRC uses the same ISO-HDLC implementation as v1-v4. The extended CRC also covers the original header CRC. Check both CRCs before trusting the new fields. The model bank begins at offset 64 and uses the complete v4 typed-record format, including a type byte for every record. At most eight models are allowed. Empty banks are allowed. The reader supports v1-v5; older readers cannot read v5.

## Directory columns

The first column contains every page's payload length and model selector. The second contains every page's plaintext CRC. Each column must produce exactly the page count declared in the header. The first column's end is determined by reaching that count, not by a separate byte-length field.

| Flag bit | Clear | Set |
|---|---|---|
| 0 | One `payload_length:u16, selector:u8` per page | Runs: `count:ULEB128, payload_length:u16, selector:u8` |
| 1 | One `plaintext_crc:u32` per page | Runs: `count:ULEB128, plaintext_crc:u32` |

Other flag bits are invalid. Payload lengths must be at most 4096; selectors must be at most 8. After column decoding, the archive reader additionally checks each selector against the actual bank and each payload length against the actual logical page length and model type, exactly as for v4. All per-page CRC values are preserved; they are not inferred from the model or omitted for zero-residual pages.

Runs are positive, use the shortest unsigned LEB128 representation, and may not exceed the remaining page count. Adjacent runs in a column must have different values. The decoder rejects overflows, zero or overlong counts, truncated values, unknown flags, nonmaximal adjacent runs and trailing bytes. Each flagged RLE column must be strictly shorter than its literal equivalent. Literal columns are accepted even when RLE would be smaller; choosing the smallest representation is the writer's policy. The writer selects each column independently, retaining literal encoding on equal cost.

The total stored directory is bounded by seven bytes per page. An empty directory has zero length and flags zero. Payload offsets are reconstructed by prefix sums of decoded lengths. Several zero-residual pages may share an offset. Exact end-of-file is required after the last payload. Every requested page is decoded and checked against its retained plaintext CRC; `verify` checks all pages. CRC detects many accidental changes but is not cryptographic authentication.

## Resource and implementation bounds

This v5 prototype accepts at most 1,048,576 pages, corresponding to at most 4 GiB of logical input. The reader checks this limit before allocating page-sized metadata arrays; encoded directory length is checked against both the seven-byte-per-page bound and the remaining file length before allocation. This prevents an unbounded page-count expansion from a tiny RLE record. For larger input, `pack-index` retains the legacy `pack-memory` result instead of emitting v5. Legacy formats keep their existing bounds.

The CPU reader still expands the whole directory in host memory. This is disk metadata compression, not a hierarchical on-disk index or a constant-memory random-access implementation. Fixed-width serialization avoids compiler padding and host-endianness dependencies. C++17, eight-bit bytes, the existing integer model backend and immutable input during packing remain implementation assumptions. No ML library, floating-point backend or quantization zero-point is introduced. CUDA execution and GPU-resident indexing are not implemented by this change.

See [selection and correctness argument](index-compression.md), [v4 payload rules](format-v4.md), and the executable fixtures in `tests/test_directory.cpp` and `tests/test_index.cpp`.
