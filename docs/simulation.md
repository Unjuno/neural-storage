# GPU matvec simulation (M2c, no GPU required)

This is a CPU-hosted discrete CTA list scheduler plus a parameterized traffic/time model. It is not CUDA emulation, cycle-accurate GPU simulation, PTX/SASS execution, or a substitute for hardware validation. The source models the existing one-row-per-CTA fused path: every row/page intersection incurs a full page reconstruction and CRC, including zero-residual pages. Expanded path reconstructs each page once, then computes dense matvec. Dense path assumes verified plaintext. The existing kernels and v1-v5 file formats remain unchanged.

## Variables and assumptions

| Symbol | Meaning | Unit | Definition/domain/type |
|---|---|---|---|
| m,n | matrix dimensions | count | positive integer scalars |
| P | page count | count | ceil(m*n/4096) |
| q_i | compressed bytes for page i | B | 0..logical page length |
| l_i | logical page length | B | 1..4096 |
| v_i | row intersections for page i | count | floor((end_i-1)/n)-floor(start_i/n)+1 |
| B_k | effective decode rate for codec k | B/ns | positive real, hypothetical per slot |
| B_c | effective CRC rate | B/ns | positive real, hypothetical per slot |
| B_h | effective global transfer rate | B/ns | positive real, hypothetical device aggregate |
| R | effective dot-product rate | MAC/ns | positive real per slot |
| S | effective concurrent CTA slots | count | positive integer, not SM count |
| t_tile,t_row,t_launch | effective tile/row/launch overhead | ns | nonnegative real |
| W | modeled explicit global bytes | B | integer; not measured HBM transactions |
| T_s | list schedule makespan | ns | nonnegative real |

One tile service time is l_i/B_k + l_i/B_c + t_tile. A row's dot cost is n/R + t_row; fused row adds service time for every intersecting page. Unpack jobs are individual pages. Greedy list scheduling assigns each job to the earliest free of S identical abstract slots. It ignores actual grid-stride affinity, warp divergence, occupancy, instruction dependencies and cache/coalescing. All times are ns (bytes divided by bytes/ns; MAC count divided by MAC/ns). Global traffic charges q_i + 24 descriptor bytes + 401 model/type bytes if nonraw, per visit; vector bytes once per MAC, output/status once per row, and dense writes/page statuses for unpack. It assumes no inter-CTA cache reuse and only one model fetch per tile, NOT actual HBM traffic or an upper/lower bound on hardware. It omits shared/local traffic, repeated weight loads, transaction granularity, runtime sync/readback, cold storage I/O and allocation overhead.

Each phase reports two scenario estimates: launch + max(T_s, W/B_h) for idealized overlap, and launch + T_s + W/B_h for additive costs. Expanded time adds its two phase estimates. These are alternative model assumptions, not hardware confidence intervals. Explicit allocation sizes come from plan_matvec; budget flags are independent of simulated latency. No actual GPU clocks, rates or measurements are implied.

## Reproduce

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --parallel
    ctest --test-dir build --output-on-failure
    ./build/nse_sim_matvec --demo --profile reference
    ./build/nse_sim_matvec --demo --profile improved
    ./build/nse_sim_matvec matrix.nse 16 4096 --budget 8192 --crc-rate 0.5

All profiles are hypothetical. Reference: 128 slots, 1000 B/ns aggregate transfer, raw/entropy/zero-coordinate/patch decode 32/0.04/2/0.10 B/ns per slot, CRC 0.10 B/ns, 32 MAC/ns, 100 ns tile overhead, 200 ns row reduction overhead, 3000 ns kernel launch. Improved changes entropy/zero-coordinate/patch to 2/32/8 B/ns and CRC to 32 B/ns. It represents a possible optimized decoder, not implemented or measured. Every parameter can be overridden with CLI options. Demo uses 16 MiB logical matrices, 4096x4096 and 65536x256, raw, hypothetical 4:1 entropy payload, zero residual coordinate and 128-byte coordinate residual per page. One model for nonraw. These are synthetic metadata scenarios, not compression measurements or claimed valid payloads. Actual archive mode reads existing packed metadata and validates the layout without decoding plaintext; prior CPU tests establish codec correctness separately. Simulations are bounded to 1,048,576 rows/pages each. Report all scenarios, not just favorable ones.

H: compressed resident execution may reduce modeled bytes and improve modeled latency if effective decoder/CRC rates are sufficiently high and page reuse avoids redundant work. T: compare all four codec profiles, two shapes, reference and improved rates; 300 independent page-centric intersection-count tests, hand schedules and malformed inputs; test actual archive metadata separately as applicable. D: exact counts and byte plans must match independent arithmetic; performance predictions remain UNCERTAIN until calibrated with hardware. C: repeated decode, serial CRC, caching and actual CTA occupancy can reverse modeled outcomes. U: rate inputs are uncalibrated scenario parameters; no statistical measurement uncertainty or confidence interval is assigned. A favorable simulated result is a research hypothesis, not GPU validation.
