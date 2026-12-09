# Cooperative tile reconstruction (M2e)

Preserve all v1-v5 formats and exact int8/int64 compute semantics. The shared CUDA tile loader now uses a parallel CRC-32 reduction for every valid page, sparse page-specialized coordinate heads and cooperative coordinate prediction (including pages with nonempty residuals). The causal rANS body and residual application remain serial. CPU page-centric execution uses the same predictor, residual parser and CRC tree. No GPU execution is claimed.

## CRC composition

| Symbol | Meaning | Unit | Domain/type |
|---|---|---|---|
| A,B | ordered byte strings | bytes | length sum at most 4096 |
| C(A) | finalized CRC-32/ISO-HDLC | dimensionless | unsigned 32-bit polynomial residue |
| L | length of B | B | integer 0..4096 |
| T | linear zero-bit update | dimensionless | GF(2) linear operator on 32-bit state |
| I | CRC initial state/all-ones xorout | dimensionless | 0xffffffff |
| R(B) | CRC internal state of B starting at zero | dimensionless | uint32 |

The internal update for B starting from state s is T^(8L)(s) XOR R(B), by linearity of the recurrence over GF(2). In this formula 8L is the number of bit updates (8 bits/B times L bytes). Thus C(B)=T^(8L)(I) XOR R(B) XOR I. The internal state after A is C(A) XOR I. Substituting it as the initial state for B and finalizing gives C(A||B)=T^(8L)(C(A)) XOR T^(8L)(I) XOR R(B) XOR I = T^(8L)(C(A)) XOR C(B). This is exact, including empty CRC=0. The reflected GF(2) product implements T powers; factors start at x^8 and are successively squared for powers of two bytes. No floating-point math. Chunk lengths and order are preserved, including tail and empty chunks. Pairwise induction through seven stages reconstructs the original page CRC.

128 lanes compute 32-byte chunk CRCs in parallel, then reduce adjacent pairs in seven barrier-separated stages. For a full page, serial bit recurrence has 32768 updates. Each lane has 256 initial bit updates, and the longest tree dependency has seven 32-iteration polynomial products, or 224 product-loop iterations. The resulting 480 loop iterations on that dependency path vs 32768 serial bit updates is a structural count, NOT a cycle count or speedup; total work can increase, product steps differ, and barriers/occupancy matter. Tail lengths may need multiple products for a combine. Adds 512 B CRC shared scratch, and 8*44=352 B page-head scratch per CTA (864 B requested shared arrays, excluding alignment). Dense matvec unaffected. Existing checked public decoders still validate the original CRC; internal body/residual functions must never be consumed without validation.

## Page-specific prediction

4096-aligned pages have constant upper address bits (features 13..24); fold their contribution and the original bias into each head's page bias. Retain only nonzero weights for the 12 varying low bits. For any page offset, the high features equal the page-base features and the low features equal that offset's bits. The folded sum therefore equals the original integer affine sum, with unchanged >0 threshold and bit ordering. Both original and folded sums fit int32 even at int16 extrema (absolute sum <=25*32768). No model approximation, quantization change or loss of data. The trainer's one-feature-per-head model needs at most eight low-feature additions per byte instead of scanning 200 weight entries per byte; arbitrary dense models need up to 96 low-feature additions. Page initialization and output-bit assembly still cost work. Cooperative CUDA prediction precedes the checked residual application. Original residual byte encoding remains unchanged.

## Simulation

The previous reference/improved profiles remain intact. Add cooperative: same 128 abstract slots, bandwidth 1000 B/ns, MAC 32/ns, 100 ns tile, 200 ns row and 3000 ns launch; raw/entropy/coordinate-zero/coordinate-patch rates 32/0.04/16/4 B/ns, CRC 6.4 B/ns. These rates are illustrative, uncalibrated and NOT inferred from the structural loop count. Entropy is not assumed accelerated. All traffic, array and scheduling assumptions from simulation.md and page-shared-compute.md remain; added shared scratch and occupancy effects are not modeled. Report all cases, including slower-than-dense cases.

    ./build/nse_sim_matvec --demo --profile cooperative

H: equivalent CRC and coordinate predictions for exact inputs; hypothetical latency improvement from faster CRC/prediction. T: all 4097 CRC lengths, 1000 seeded concatenation cases, known answer, 200 complete pages (819200 coordinate byte predictions) over varied signed models and addresses, mixed codec and malformed payload parity, existing page-centric exact integer tests and simulator profiles. D: exact parity and all CPU tests required; CUDA remains uncompiled/unexecuted until hardware access; simulated timing is not acceptance of real speedup. C: serial causal/patch paths, CRC total work/barriers, shared scratch, instruction mix, cache and occupancy can dominate. U: zero numerical tolerance for exact outputs; no calibrated timing uncertainty or confidence interval. No GPU clock assumption or measurements.
