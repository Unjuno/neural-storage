# NSE v2: finite model bank

The v2 format retains the v1 page codec, 4096-byte independent pages, 48-byte header, 12-byte directory entries, little-endian fields and CRC-32 conventions. The updated ArchiveReader reads both versions. Existing v1 writers are unchanged; old v1-only readers cannot read v2.

Differences from v1:
- Magic: 4e 53 45 32 0d 0a 1a 0a; header version at offset 8 = 2.
- Header offset 32 contains total model bank bytes, 400*K, where K is 0..8.
- The model bank at offset 48 contains K consecutive v1-format weight arrays. Its CRC covers all bank bytes (zero for empty).
- Directory starts at 48+400*K. Entry offset 4 is a selector: 0 raw; 1..K neural rANS with that 1-based model. Other selectors are invalid. Decode maps a nonzero selector to codec mode 1. Raw and neural lengths and page CRC follow v1.
- Payloads follow the directory in page order; no trailing bytes. Zero input is emitted as a 48-byte header with no bank/directory/payload. A nonempty archive may also have a zero-model bank (all raw).

Total archive bytes = 48 + 400*K + 12*P + sum of payload sizes. Model bytes, bank selection metadata and directory are included. See format-v1.md for the common codec details. CRCs detect accidental corruption, not adversarial modification.

The single-writer, immutable-input and non-crash-durable restrictions of v1 still apply. The reader checks header/bank/directory CRCs, model bank size, selector bounds, payload bounds, page count and page CRC upon decode. The bank and directory must fit host memory. No GPU-native indexing, transaction support or authenticated storage is implied.
