#!/usr/bin/env python3
"""Exact FP16 x FP32 -> FP32 result bits and reproducible verification.

The primary model uses integer significands and exponents only. Independent
checks use struct's binary16/binary32 decoding and binary64 product -> binary32,
and, when supplied, the isolated Berkeley SoftFloat 3e library. Flags excluded.
This does not execute GPU code, RTL, synthesis or formal verification.
"""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from datetime import datetime, timezone
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_NAN = 0x7FC00000
PARTNERS = [0x00000000, 0x80000000, 0x00000001, 0x80000001,
            0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000,
            0x33800000, 0xB3800000, 0x3F000000, 0x3F800000,
            0x3F800001, 0x3FFFFFFF, 0x40000000, 0x4B000001,
            0x7F000000, 0x7F7FFFFF, 0xFF7FFFFF, 0xBF800001]


def decode(bits: int, ebits: int, fbits: int) -> tuple[int, str, int, int]:
    """Return sign, category, nonnegative integer significand, power of two."""
    if type(bits) is not int or not 0 <= bits < 1 << (1 + ebits + fbits):
        raise ValueError("input must be an in-range integer bit pattern")
    sign = bits >> (ebits + fbits)
    exponent = (bits >> fbits) & ((1 << ebits) - 1)
    fraction = bits & ((1 << fbits) - 1)
    bias = (1 << (ebits - 1)) - 1
    if exponent == (1 << ebits) - 1:
        return sign, "nan" if fraction else "inf", 0, 0
    if exponent == 0:
        return sign, "finite" if fraction else "zero", fraction, 1 - bias - fbits
    return sign, "finite", (1 << fbits) | fraction, exponent - bias - fbits


def nearest_even_integer(significand: int, shift: int) -> int:
    """Round significand * 2**shift to a nonnegative integer exactly."""
    if shift >= 0:
        return significand << shift
    divisor = 1 << -shift
    quotient, remainder = divmod(significand, divisor)
    twice = remainder << 1
    return quotient + int(twice > divisor or (twice == divisor and quotient & 1))


def round_binary32(sign: int, significand: int, exponent: int) -> int:
    if significand == 0:
        return sign << 31
    leading_exponent = significand.bit_length() - 1 + exponent
    if leading_exponent < -126:
        rounded = nearest_even_integer(significand, exponent + 149)
        # 0x800000 is also the correctly encoded smallest normal value.
        return (sign << 31) | rounded
    quantum_exponent = leading_exponent - 23
    rounded = nearest_even_integer(significand, exponent - quantum_exponent)
    if rounded == 1 << 24:
        leading_exponent += 1
        rounded >>= 1
    if leading_exponent > 127:
        return (sign << 31) | 0x7F800000
    return (sign << 31) | ((leading_exponent + 127) << 23) | (rounded - (1 << 23))


def multiply_bits(a_bits: int, b_bits: int) -> int:
    sa, ca, ma, ea = decode(a_bits, 5, 10)
    sb, cb, mb, eb = decode(b_bits, 8, 23)
    if ca == "nan" or cb == "nan":
        return CANONICAL_NAN
    if (ca == "inf" and cb == "zero") or (cb == "inf" and ca == "zero"):
        return CANONICAL_NAN
    if ca == "inf" or cb == "inf":
        return ((sa ^ sb) << 31) | 0x7F800000
    return round_binary32(sa ^ sb, ma * mb, ea + eb)


def native_binary32(value: float) -> int:
    if math.isnan(value):
        return CANONICAL_NAN
    try:
        return struct.unpack(">I", struct.pack(">f", value))[0]
    except OverflowError:
        return 0xFF800000 if math.copysign(1.0, value) < 0 else 0x7F800000


def native_oracle(a_bits: int, b_bits: int) -> int:
    # Independent decoding and multiplication: neither integer model helper is used.
    a = struct.unpack(">e", a_bits.to_bytes(2, "big"))[0]
    b = struct.unpack(">f", b_bits.to_bytes(4, "big"))[0]
    return native_binary32(a * b)


def load_softfloat(path: Path):
    library = ctypes.CDLL(str(path.resolve()))
    function = library.fp16_fp32_softfloat
    function.argtypes = [ctypes.c_uint16, ctypes.c_uint32]
    function.restype = ctypes.c_uint32
    return function


def directed_cases() -> list[tuple[str, int, int, int]]:
    return [
        ("one", 0x3C00, 0x3F800000, 0x3F800000),
        ("negative_zero", 0x8000, 0x3F800000, 0x80000000),
        ("two_negative_zero", 0x8000, 0xBF800000, 0),
        ("normal_tie_up_to_even", 0x3E00, 0x3F800001, 0x3FC00002),
        ("normal_tie_down_to_even", 0x3E00, 0x3F800003, 0x3FC00004),
        ("half_min_subnormal_to_zero", 0x3800, 0x00000001, 0),
        ("negative_half_min_subnormal", 0xB800, 0x00000001, 0x80000000),
        ("above_half_min_subnormal", 0x3801, 0x00000001, 1),
        ("below_half_min_subnormal", 0x37FF, 0x00000001, 0),
        ("subnormal_tie_up_to_even", 0x3E00, 0x00000001, 2),
        ("subnormal_tie_down_to_even", 0x4100, 0x00000001, 2),
        ("subnormal_to_normal_tie", 0x3800, 0x00FFFFFF, 0x00800000),
        ("subnormal_boundary_even_lower", 0x3800, 0x00FFFFFD, 0x007FFFFE),
        ("largest_finite_exact", 0x4000, 0x7EFFFFFF, 0x7F7FFFFF),
        ("overflow", 0x4000, 0x7F000000, 0x7F800000),
        ("negative_overflow", 0xC000, 0x7F000000, 0xFF800000),
        ("tiny_exact_product_underflows", 0x0001, 0x00000001, 0),
        ("half_signaling_nan", 0x7C01, 0x3F800000, CANONICAL_NAN),
        ("float_signaling_nan", 0x3C00, 0x7F800001, CANONICAL_NAN),
        ("negative_nan_canonical", 0xFE01, 0xFFC00001, CANONICAL_NAN),
        ("zero_times_infinity", 0x0000, 0x7F800000, CANONICAL_NAN),
        ("infinity_times_zero", 0x7C00, 0x80000000, CANONICAL_NAN),
        ("signed_infinity", 0xFC00, 0xBF800000, 0x7F800000),
    ]


def adversarial_pairs():
    # Thresholds are exact Fractions. Ratios generate nearby representable B
    # partners; +/-2 neighbors provide both sides even when the ratio rounds.
    tiny = Fraction(1, 1 << 149)
    thresholds = [tiny / 2, tiny * Fraction(3, 2),
                  Fraction(1, 1 << 126) - tiny / 2,
                  1 + Fraction(1, 1 << 24),
                  2 - Fraction(1, 1 << 24),
                  Fraction((1 << 128) - (1 << 103))]
    for a in [0x0001, 0x03FF, 0x0400, 0x3555, 0x3800,
              0x3C01, 0x3E00, 0x3F09, 0x4000, 0x7BFF]:
        av = Fraction.from_float(struct.unpack(">e", a.to_bytes(2, "big"))[0])
        for threshold in thresholds:
            center = min(native_binary32(float(threshold / av)), 0x7F7FFFFF)
            for b in range(max(0, center - 2), min(0x7F7FFFFF, center + 2) + 1):
                yield a, b
                yield a | 0x8000, b
    special_a = [0, 0x8000, 1, 0x8001, 0x3C00, 0xBC00,
                 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7C01, 0xFC01, 0x7E00, 0xFE00]
    special_b = [0, 0x80000000, 1, 0x80000001, 0x3F800000, 0xBF800000,
                 0x7F800000, 0xFF800000, 0x7F800001, 0xFF800001, 0x7FC00000, 0xFFC00000]
    for a in special_a:
        for b in special_b:
            yield a, b


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output_class(bits: int) -> str:
    magnitude = bits & 0x7FFFFFFF
    if magnitude > 0x7F800000:
        return "canonical_nan"
    if magnitude == 0x7F800000:
        return "infinity"
    if magnitude == 0:
        return "negative_zero" if bits >> 31 else "positive_zero"
    return "subnormal" if magnitude < 0x00800000 else "normal"


def run(args) -> dict:
    started = time.monotonic()
    softfloat = load_softfloat(args.softfloat_lib) if args.softfloat_lib else None
    prefix = args.output_prefix.resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    expected_paths = [Path(str(prefix) + suffix) for suffix in
                      ("_exhaustive.mem.gz", "_adversarial.mem", "_random.mem", "_verification.json")]
    if not args.overwrite and any(p.exists() for p in expected_paths):
        raise SystemExit("Outputs exist; use a new --output-prefix to preserve prior evidence.")
    for label, a, b, expected in directed_cases():
        observed = multiply_bits(a, b)
        if observed != expected or native_oracle(a, b) != expected:
            raise AssertionError(f"directed check {label}: {observed:08x} != {expected:08x}")
        if softfloat and softfloat(a, b) != expected:
            raise AssertionError(f"SoftFloat directed mismatch: {label}")
    # Explicit native rounding probes, separate from the integer implementation.
    probes = [(1 + 2**-24, 0x3F800000), (1 + 3 * 2**-24, 0x3F800002),
              (2**-150, 0), (-2**-150, 0x80000000),
              (float((1 << 128) - (1 << 103)), 0x7F800000)]
    for value, expected in probes:
        if native_binary32(value) != expected:
            raise AssertionError("native binary32 conversion does not match required nearest-even probes")
    files = []
    total = 0
    def check_and_write(name, pairs, compressed=False):
        nonlocal total
        path = Path(str(prefix) + f"_{name}.mem" + (".gz" if compressed else ""))
        counts = Counter()
        digest = hashlib.sha256()
        count = 0
        raw = path.open("wb")
        stream = gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=9, mtime=0) if compressed else raw
        try:
            for a, b in pairs:
                expected = multiply_bits(a, b)
                native = native_oracle(a, b)
                if expected != native:
                    raise AssertionError(f"native mismatch {a:04x} {b:08x}: {expected:08x} != {native:08x}")
                if softfloat:
                    other = softfloat(a, b)
                    if expected != other:
                        raise AssertionError(f"SoftFloat mismatch {a:04x} {b:08x}: {expected:08x} != {other:08x}")
                row = f"{a:04x} {b:08x} {expected:08x}\n".encode("ascii")
                stream.write(row)
                digest.update(row)
                counts[output_class(expected)] += 1
                count += 1
        finally:
            stream.close()
            if compressed:
                raw.close()
        total += count
        item = {"path": path.name,
                "rows": count, "sha256": sha(path), "uncompressed_sha256": digest.hexdigest(),
                "bytes": path.stat().st_size, "output_classes": dict(sorted(counts.items()))}
        files.append(item)
        print(json.dumps({"suite": name, "rows": count, "mismatches": 0}), flush=True)
    check_and_write("exhaustive", ((a, b) for a in range(65536) for b in PARTNERS), True)
    directed = [(a, b) for _, a, b, _ in directed_cases()]
    check_and_write("adversarial", sorted(set(directed + list(adversarial_pairs()))))
    rng = random.Random(args.seed)
    check_and_write("random", ((rng.getrandbits(16), rng.getrandbits(32)) for _ in range(args.random_count)))
    contract = ROOT / "contracts/fp16_fp32_mul_to_fp32_v1.json"
    result = {
        "contract_id": "fp16_fp32_mul_to_fp32_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS", "total_vector_rows": total, "mismatches": 0,
        "checks_per_row": ["integer reference", "native exact binary64 product rounded to binary32"] +
                          (["Berkeley SoftFloat 3e f16_to_f32 then f32_mul; canonical NaN"] if softfloat else []),
        "directed_hand_expected_cases": len(directed_cases()),
        "native_rounding_probes": len(probes),
        "exhaustive_half_encodings": 65536,
        "structured_finite_fp32_partners": [f"0x{b:08x}" for b in PARTNERS],
        "random_seed": args.seed, "random_rows": args.random_count,
        "files": files, "contract_sha256": sha(contract),
        "reference_source_sha256": sha(Path(__file__)),
        "python": sys.version, "platform": platform.platform(),
        "elapsed_seconds": time.monotonic() - started,
        "softfloat_library_sha256": sha(args.softfloat_lib) if softfloat else None,
        "softfloat_build_manifest_sha256": sha(args.softfloat_lib.parent / "build-manifest.json") if softfloat else None,
        "coverage_limit": "all binary16 encodings for 20 finite binary32 partners, plus selected adversarial and random pairs; not exhaustive 2^48 pairs",
        "claim_limits": ["result bits only; flags excluded", "not IEEE certification", "no RTL or GPU tested", "no timing, area or power claim", "minimal SoftFloat oracle build, not full TestFloat qualification"]
    }
    Path(str(prefix) + "_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-prefix", type=Path, default=ROOT / "regenerated/fp16_fp32_mul_to_fp32_v1")
    parser.add_argument("--softfloat-lib", type=Path)
    parser.add_argument("--random-count", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace generated files; prefer a new prefix")
    args = parser.parse_args()
    if args.random_count < 0:
        parser.error("random-count must be nonnegative")
    result = run(args)
    print(json.dumps({"status": result["status"], "rows": result["total_vector_rows"],
                      "seconds": result["elapsed_seconds"], "mismatches": 0}))


if __name__ == "__main__":
    main()
