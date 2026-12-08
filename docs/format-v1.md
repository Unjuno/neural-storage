# NSE v1 file format (experimental)

All fields are unsigned little-endian integers unless noted; byte offsets begin at zero. No native struct padding. Exactly one archive per file; no trailing bytes. Integer codec behavior in `include/nse/codec.h` is normative for v1. Do not change it incompatibly without a new format version.

## Fixed header: 48 bytes

| Offset | Bytes | Field |
|---:|---:|---|
| 0 | 8 | magic `4e 53 45 31 0d 0a 1a 0a` |
| 8 | 4 | version = 1 |
| 12 | 4 | page size = 4096 bytes |
| 16 | 8 | original size in bytes |
| 24 | 8 | page count = ceil(original size / 4096) |
| 32 | 4 | model bytes = 400 |
| 36 | 4 | model CRC-32 |
| 40 | 4 | directory CRC-32 |
| 44 | 4 | CRC-32 over header bytes 0–43 |

CRC is CRC-32/ISO-HDLC (reflected polynomial `0xedb88320`, initial/final XOR all ones). Empty directory CRC is zero. CRC does not authenticate data.

## Model: 400 bytes at offset 48

200 signed little-endian two's-complement int16 weights, row-major: eight bit positions MSB first, each with 25 features. The frozen model is required for neural pages. The probability numerator is the bias-centered weighted feature sum, clamped to 1–4095. Features: constant 1; 8 bits each from prior byte and second prior byte, rotated beginning at the predicted bit position; up to 7 previous bits from the current byte; same-position bit from third and fourth prior bytes. Present bits map to +1 for one and -1 for zero; unavailable context maps to 0. No cross-page context.

## Directory: 12 bytes per page, starting at offset 448

| Entry offset | Bytes | Field |
|---:|---:|---|
| 0 | 4 | stored payload length |
| 4 | 4 | mode: 0 raw, 1 neural rANS |
| 8 | 4 | CRC-32 of uncompressed page |

Payload begins after the directory. Payload offsets are prefix sums of stored lengths. Full pages contain 4096 uncompressed bytes, except the last page when the original length is not divisible by 4096. Raw payload length must equal page length. Neural payload must be at least four bytes and strictly smaller than page length. Empty inputs have no directory entries or payloads.

Neural payload starts with a four-byte little-endian rANS state, followed by renormalization bytes in decoding order. Frequency scale = 4096; lower renormalization bound = 2^23; byte radix = 256. Symbols are bits in forward byte order, MSB to LSB. Encode traverses bits in reverse and emits low state bytes backwards; decode reconstructs forward context from previous bytes/current prefix. Decoder checks state bounds, input exhaustion, final state and CRC.

Total bytes = 448 + 12 bytes per page + sum of payload lengths. Raw fallback bounds *payload* expansion; the full archive overhead remains. Format limits depend on representable file and directory sizes and available memory. The prototype uses an in-memory directory and must not be used on adversarial files without resource limits and fuzz testing.

## Safety / persistence

Prototype assumes one writer and stable source files. It refuses an existing output in ordinary single-writer use; check/open is not race-free. It removes incomplete output on ordinary exceptions but does not provide fsync durability, atomic publish, transactions, locking, or power-loss recovery. A crash can leave an incomplete file. Future versions need a journal or immutable object publish protocol, resource quotas and authenticated hashes where required.
