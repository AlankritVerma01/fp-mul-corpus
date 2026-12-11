# Reproducing the corpus

### Verification completed on macOS arm64

- Checked the 1,310,720 exhaustive, 676 adversarial and 100,000 random FP32 rows against the original verification record. Stored sizes, stored and uncompressed SHA-256 digests, and all result-class counts matched. The exhaustive file contained each declared pair in order.
- Matched the original FP32 contract, generator source, SoftFloat library and checker build-manifest hashes. The archived source-run JSON in this release uses package-relative vector paths. Its source hash identifies the original generator. The release manifest identifies the portable copy.
- Regenerated all main rows with the packaged generator, its binary64 reference and the original, hash-verified SoftFloat 3e library. All 1,411,396 results agreed. For BF16, verified the original fixture, contract, vector and reference-source digests. Regenerated the fixtures, reran the rational and native checks and re-exported all 2,050 rows. All four vector files, including the compressed bytes, matched their originals.
- Ran the independent integer consumer first on a reproducible 25,000-row main sample and the whole pilot, then on every packaged result. Both runs reported zero mismatches. In a throwaway copy, changing one low result bit made the consumer identify the file and row and exit with failure.
- Smoke-tested the included SoftFloat build recipe using the local upstream archive on this Mac. The compiled source hashes matched the original build manifest and the rebuilt wrapper passed the normal tie example. The full three-way regeneration above used the original library. SoftFloat was used for the main suite only.

### Reproducing on another machine

The original run and packaging run both used arm64 macOS. Use a clean copy of the release, Python 3.10+ and its standard library. For the three-way check, use Clang and a local copy of Berkeley SoftFloat 3e. The supplied wrapper selects nearest-even, widens with `f16_to_f32`, multiplies with `f32_mul` and canonicalizes NaNs. The build recipe uses the ARM-VFPv2-defaultNaN specialization and a little-endian platform header.

1. Verify the package with `sha256sum -c MANIFEST.sha256` (on macOS use `shasum -a 256 -c MANIFEST.sha256`). Place the upstream `SoftFloat-3e.zip` and its extracted `SoftFloat-3e/` directory in `checker-build/`. The original archive SHA-256 is `21130ce885d35c1fe73fc1e1bf2244178167e05c6747cad5f450cc991714c746`.
2. From the release root, run the following. Use `oracle.dylib` for macOS and `oracle.so` for Linux. Keep the build manifest beside the library. The FP32 command without `--softfloat-lib` runs the integer and binary64 routes only.

   ```sh
   (cd checker-build && python3 build.py)
   python3 generator/fp16_fp32_reference.py --softfloat-lib checker-build/oracle.so
   python3 generator/heterogeneous_reference.py
   python3 generator/export_hardware_vectors.py
   python3 check_vectors.py --vectors regenerated --all
   ```

3. Compare the regenerated streams against the shipped ones. Run this from the release root. A gzip compressor change can alter stored bytes while preserving every row. The uncompressed digests in the FP32 verification record identify the row streams. Preserve the archive's original gzip member for this version.

   ```python
   from pathlib import Path
   import gzip
   import hashlib

   for original in sorted(Path("vectors").iterdir()):
       rebuilt = Path("regenerated") / original.name
       old, new = original.read_bytes(), rebuilt.read_bytes()
       unpack = gzip.decompress if original.suffix == ".gz" else bytes
       if unpack(old) != unpack(new):
           raise SystemExit(f"Row stream differs: {original.name}")
       print(original.name, hashlib.sha256(unpack(new)).hexdigest(), "stored bytes match:", old == new)
   ```

### Second platform: x86-64 Linux

On Linux x86-64 (Python 3.11.12, zlib 1.2.13, little-endian), the package manifest verified, the consumer checked every row of both corpora with zero mismatches, and the integer and binary64 routes regenerated all four vector files with identical stored bytes. SoftFloat was not rebuilt on that machine, so the three-way check with SoftFloat has been run on arm64 macOS only.

The public generator copies use release-relative layouts. The BF16 pilot includes only the part of its rounding module needed for regeneration. Coverage and result-bit limits are in the [README](README.md).
