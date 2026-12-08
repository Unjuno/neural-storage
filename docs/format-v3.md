# NSE v3: variable-cost model records

V3 retains the v1 deterministic rANS page codec and v2 selectors, fixed 4096-byte pages, 48-byte header, and 12-byte directory entries. Header magic is 4e 53 45 33 0d 0a 1a 0a, version = 3. At offset 32 is the total variable model bank length in bytes (0..3232). The bank CRC covers this length; the following directory and payload layout is as v2. Readers parse consecutive records until exactly the declared length is consumed, rejecting more than 8 records. Selector 0 is raw; selector j from 1 to record count uses record j. V1 and v2 readers do not support v3.

## Model records

Each record starts with four bytes: encoding tag (u8), binary scale shift (u8), payload length (u16 little endian, <=400). The payload reconstructs precisely 200 signed int16 coefficients in row-major bit-head/feature order. Dense records store all coefficients in order; sparse records start with a 25-byte mask, bit i%8 in byte floor(i/8) for coefficient i, then only nonzero coefficients in increasing i. Absent weights are zero. Sparse stored zeros and any extra or missing bytes are rejected.

| Tag | Encoding | Scale shift | Complete record bytes |
|---|---|---|---|
| 0 | dense signed int16 LE | 0 | 404 |
| 1 | dense signed int8 | 0..8 | 204 |
| 2 | sparse signed int16 LE | 0 | 29 + 2*nnz |
| 3 | sparse signed int8 | 0..8 | 29 + nnz |

Only records with payload <=400 are valid. Signed int8 values use two's complement and reconstruct weight = value * 2^shift, in int16 range. INT8 encoding requires exact representability of the frozen model. The record writer chooses shortest exact encoding; ties prefer lower tag, then lower shift. The architecture search may quantize weights *before* scoring and encoding data, never quantize a decoder model after encoding. Input bytes remain lossless.

All record bytes, including masks and length fields, count toward the cost. V3 reader expands every model to the existing 400-byte in-memory Model; compact disk representation is not a claim of sparse inference or lower runtime VRAM. CRC, bounds, immutability, single-writer and non-crash-durable restrictions from v1/v2 remain. Model count inferred from the record boundaries; no separate model count overhead.
