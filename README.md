# Mixed-format multiplication test vectors

These files give raw operands and the expected 32 result bits for a single multiplication. The main corpus contains **1,411,396 FP16 × FP32 → FP32 rows**. A separate pilot contains **2,050 FP16 × BF16 → FP32 rows**. Both use one rounding to binary32, round-to-nearest with ties to even, and gradual underflow. The sign of zero or infinity is the XOR of the operand signs. Any NaN input or zero times infinity produces the positive quiet NaN `0x7fc00000`.

From the release directory, verify the files and run the independent consumer with Python 3.10+ and its standard library.

```sh
shasum -a 256 -c MANIFEST.sha256
python3 check_vectors.py                # 25,000 sampled main rows and the whole pilot
python3 check_vectors.py --all          # every result in both corpora
```

### Coverage

| File in `vectors/` | Rows | Stored bytes | Input selection |
| --- | ---: | ---: | --- |
| `fp16_fp32_mul_to_fp32_v1_exhaustive.mem.gz` | 1,310,720 | 4,218,778 | Every one of the 65,536 FP16 bit patterns, each against the same 20 finite FP32 encodings, including both signed zeros |
| `fp16_fp32_mul_to_fp32_v1_adversarial.mem` | 676 | 15,548 | Distinct directed pairs, rounding boundaries and their neighbors, zeros, infinities and NaNs |
| `fp16_fp32_mul_to_fp32_v1_random.mem` | 100,000 | 2,300,000 | Seeded raw 16- and 32-bit words, seed 20260909 |
| `fp16_bf16_mul_to_fp32_v0.mem` | 2,050 | 34,850 | 50 directed cases followed by 2,000 seeded finite-input pairs, seed 20260910 |

The exhaustive file iterates FP16 in unsigned ascending order and repeats the 20 partners in the order listed under `structured_finite_fp32_partners` in the [verification record](verification/fp32-source-run.json). Exhaustiveness applies only to those 20 columns of the 2⁴⁸ possible pairs. Totals count rows across suites, which can share input pairs. The BF16 pilot samples a separate input space.

The contracts specify result bits only. Exception flags, traps, NaN payload propagation, other rounding modes and fused or accumulated operations are outside scope. Software comparisons provide no hardware conformance, IEEE certification, RTL simulation, FPGA execution, timing, area or power result. See the [FP32 contract](contracts/fp16_fp32_mul_to_fp32_v1.json) and the [BF16 contract](contracts/fp16_bf16_mul_to_fp32_v0.json).

### Reading a row

The three main files use lowercase ASCII hex with one space between fields and one LF after each row, including the last. Read `aaaa bbbbbbbb rrrrrrrr` as the FP16 input, the FP32 input and the expected FP32 result. Decompress the gzip member before parsing. All fields denote integers with the most significant hex digit first.

```text
3e00 3f800001 3fc00002
b800 00000001 80000000
```

- **A tie between normal results.** In the first row, FP16 `3e00` has exponent field 15 and fraction field 512, so its value is (1 + 512/1024) × 2⁰ = 1.5. FP32 `3f800001` is 1 + 2⁻²³. The exact product lies 1.5 FP32 spacings above 1.5, halfway between `3fc00001` and `3fc00002`. The latter has an even low significand bit and wins the tie.
- **A tie at zero.** FP16 `b800` has sign 1, exponent field 14 and zero fraction, giving −2⁻¹. FP32 `00000001` is the smallest positive subnormal, 2⁻¹⁴⁹. Their product, −2⁻¹⁵⁰, is halfway between zero and the smallest negative subnormal. The even choice has magnitude zero and retains the negative sign, giving `80000000`.

The BF16 pilot uses one packed 64-bit hex word per line, with no spaces. Read bits 63–48 as FP16, 47–32 as BF16 and 31–0 as FP32. Its first line, `3e003f813fc18000`, splits into `3e00`, `3f81` and `3fc18000`. BF16 `3f81` has exponent field 127 and fraction 1, giving 1 + 1/128. Multiplication by 1.5 gives exactly 1.51171875, encoded as `3fc18000`. Both text formats are independent of host byte order.

### Testing a multiplier

For software, parse the fields as unsigned hex integers. Pass the operand words to the implementation under test and compare the returned 32-bit word with the expected word. To adapt an FP32-only implementation, widen FP16 exactly and multiply once in FP32. BF16 widens to FP32 by shifting the 16-bit word left by 16. Enable gradual underflow and nearest-even rounding. When testing the contract's NaN policy, compare the raw output, including its sign and payload bits. Numerical equality would miss a zero-sign error and cannot check NaN encodings.

For an FPGA testbench, feed the decompressed main rows to a three-field hex scanner, such as SystemVerilog `$fscanf(fd, "%h %h %h", a, b, expected)`. Require three successful conversions for each row. The pilot can be loaded into a 64-bit array with `$readmemh` and sliced as above. Drive the two raw input ports. Sample after combinational settling, or queue the expected word per accepted input and compare at output-valid for a pipelined design. Use `!==` to catch unknown bits. Log the file, row, operands, expected and observed words on failure, and check the processed row count at EOF.

### How the results were verified

The FP32 generator checked every result three ways. The integer oracle multiplied exact significands and rounded once. The second route decoded through Python's binary formats, multiplied in binary64 and packed once to binary32. A finite product needs at most 11 + 24 = 35 significant bits, and its full exponent range fits binary64. Berkeley SoftFloat 3e independently widened FP16 to FP32 and performed nearest-even FP32 multiplication with canonical NaN output. All 1,411,396 rows agreed. The generator also checked 23 hand-expected cases and five native rounding probes. The BF16 generator compared an exact rational reference against the binary64 route and checked packed-word round trips for all 2,050 rows.

During packaging, the recorded row counts, byte counts, SHA-256 digests (stored and decompressed), FP32 result-class counts and complete 65,536 × 20 traversal were checked against the source files. Both generators then reproduced the shipped files byte-for-byte on macOS arm64. On x86-64 Linux (Python 3.11.12, zlib 1.2.13) the integer and binary64 routes regenerated all four files byte-for-byte as well, and the consumer found zero mismatches in every row. The saved run details are in the [local regeneration record](verification/local-regeneration.json).

The standalone [consumer](check_vectors.py) imports no generator or reference code. It represents the exact product on an integer grid with spacing 2⁻¹⁷³, searches ordered binary32 encodings for its neighbors and decides rounding by their midpoint. With seed 20261211 it sampled 25,000 distinct main-corpus row positions uniformly without replacement (23,189 exhaustive, 17 adversarial, 1,794 random). It found zero mismatches. A subsequent full pass found zero across all 1,411,396 main rows and all 2,050 pilot rows. A malformed row, wrong count or result mismatch gives a nonzero exit status.

### Licence

The vectors and contracts (`vectors/`, `contracts/`, `verification/`) are dedicated to the public domain under CC0-1.0; see [LICENSE-DATA](LICENSE-DATA). The generator, reference and consumer code is under the MIT licence; see [LICENSE](LICENSE). Berkeley SoftFloat 3e was used only as a checker. Its implementation and compiled library are not part of this package. It carries the Regents of the University of California's BSD-3-Clause terms, reproduced in the [upstream notice](checker-build/SoftFloat-COPYING.txt), and the optional build script compiles upstream files under those terms.

For regeneration commands and the checks run on a second platform, see [REPRODUCING.md](REPRODUCING.md).
