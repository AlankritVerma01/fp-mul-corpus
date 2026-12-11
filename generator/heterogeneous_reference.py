#!/usr/bin/env python3
"""Exact software reference for raw FP16 x raw BF16 -> rounded FP32 bits.

No GPU is used. The two inputs have different encodings despite both occupying
16 bits. Finite multiplication uses Fraction, then the existing exact binary
rounding model. NaN, infinity and signed zero are handled explicitly.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import struct

from rounding import FORMATS, floor_log2, pow2, quantize


CANONICAL_QNAN = 0x7FC00000


@dataclass(frozen=True)
class Decoded:
    kind: str
    sign: int
    value: Fraction | None


def decode(raw: int, exponent_bits: int, fraction_bits: int, bias: int) -> Decoded:
    if not 0 <= raw <= 0xFFFF:
        raise ValueError("Input must be an unsigned 16-bit bit pattern")
    sign = raw >> 15
    exponent_mask = (1 << exponent_bits) - 1
    exponent = (raw >> fraction_bits) & exponent_mask
    fraction = raw & ((1 << fraction_bits) - 1)
    if exponent == exponent_mask:
        return Decoded("nan" if fraction else "infinity", sign, None)
    if exponent == 0:
        if fraction == 0:
            return Decoded("zero", sign, Fraction(0))
        value = fraction * pow2(1 - bias - fraction_bits)
    else:
        value = ((1 << fraction_bits) + fraction) * pow2(exponent - bias - fraction_bits)
    return Decoded("finite", sign, -value if sign else value)


def rounded_fraction_to_f32_bits(value: Fraction, sign_of_zero: int) -> int:
    rounded = quantize(value, FORMATS["fp32"])
    sign = int(value < 0) if value else sign_of_zero
    if isinstance(rounded, float) and math.isinf(rounded):
        return (sign << 31) | 0x7F800000
    if rounded == 0:
        return sign << 31
    magnitude = abs(rounded)
    if magnitude < pow2(-126):
        mantissa = magnitude / pow2(-149)
        assert mantissa.denominator == 1
        return (sign << 31) | mantissa.numerator
    exponent = floor_log2(magnitude)
    fraction = (magnitude / pow2(exponent) - 1) * 2**23
    assert fraction.denominator == 1
    return (sign << 31) | ((exponent + 127) << 23) | fraction.numerator


def multiply_bits(raw_a_fp16: int, raw_b_bf16: int) -> int:
    a = decode(raw_a_fp16, 5, 10, 15)
    b = decode(raw_b_bf16, 8, 7, 127)
    sign = a.sign ^ b.sign
    if a.kind == "nan" or b.kind == "nan":
        return CANONICAL_QNAN
    if (a.kind == "zero" and b.kind == "infinity") or (a.kind == "infinity" and b.kind == "zero"):
        return CANONICAL_QNAN
    if a.kind == "infinity" or b.kind == "infinity":
        return (sign << 31) | 0x7F800000
    if a.kind == "zero" or b.kind == "zero":
        return sign << 31
    assert a.value is not None and b.value is not None
    return rounded_fraction_to_f32_bits(a.value * b.value, sign)


def independent_native_reference(raw_a_fp16: int, raw_b_bf16: int) -> int:
    """Independent decoder, multiply, and rounding route via native struct.

    FP16 has <=11 significand bits and BF16 <=8: each finite product has <=19
    significant bits. All product exponents fit binary64. Consequently this
    binary64 product is exact, and native binary32 packing provides an
    independent single rounding, including binary32 underflow.
    """
    a = struct.unpack(">e", struct.pack(">H", raw_a_fp16))[0]
    b = struct.unpack(">f", struct.pack(">I", raw_b_bf16 << 16))[0]
    product = a * b
    if math.isnan(product):
        return CANONICAL_QNAN  # Explicit fixture policy, not payload propagation.
    try:
        return struct.unpack(">I", struct.pack(">f", product))[0]
    except OverflowError:
        return 0xFF800000 if product < 0 else 0x7F800000


def edge_cases() -> list[tuple[int, int, str]]:
    return [
        (0x3E00, 0x3F81, "different_formats_example_1.5_times_1.0078125"),
        (0x3C00, 0x3F80, "one_times_one"),
        (0xBC00, 0x3F80, "negative_one_times_one"),
        (0xBC00, 0xBF80, "negative_one_times_negative_one"),
        (0x0000, 0x0000, "positive_zero_times_positive_zero"),
        (0x8000, 0x0000, "negative_zero_times_positive_zero"),
        (0x0000, 0x8000, "positive_zero_times_negative_zero"),
        (0x8000, 0x8000, "negative_zero_times_negative_zero"),
        (0x8000, 0x3F80, "negative_zero_times_one"),
        (0x0000, 0xBF80, "positive_zero_times_negative_one"),
        (0x8000, 0xBF80, "negative_zero_times_negative_one"),
        (0x7C00, 0x3F80, "positive_infinity_times_one"),
        (0xFC00, 0x3F80, "negative_infinity_times_one"),
        (0x7C00, 0xBF80, "positive_infinity_times_negative_one"),
        (0xFC00, 0xBF80, "negative_infinity_times_negative_one"),
        (0x3C00, 0x7F80, "one_times_bf16_infinity"),
        (0xBC00, 0xFF80, "negative_one_times_negative_bf16_infinity"),
        (0x7C00, 0xFF80, "infinity_times_negative_infinity"),
        (0x0000, 0x7F80, "invalid_zero_times_infinity"),
        (0x8000, 0xFF80, "invalid_negative_zero_times_negative_infinity"),
        (0x7C00, 0x0000, "invalid_infinity_times_zero"),
        (0xFC00, 0x8000, "invalid_negative_infinity_times_negative_zero"),
        (0x7E00, 0x3F80, "fp16_quiet_nan"),
        (0x7C01, 0x3F80, "fp16_signaling_nan_canonicalized"),
        (0xFE00, 0x3F80, "fp16_negative_nan_canonicalized"),
        (0x3C00, 0x7FC0, "bf16_quiet_nan"),
        (0x3C00, 0x7F81, "bf16_signaling_nan_canonicalized"),
        (0x3C00, 0xFFC0, "bf16_negative_nan_canonicalized"),
        (0x7E00, 0x7FC0, "both_nan"),
        (0x0001, 0x0001, "smallest_subnormals_underflow_to_zero"),
        (0x8001, 0x0001, "negative_product_underflow_to_negative_zero"),
        (0x0001, 0x0080, "half_min_fp32_subnormal_tie_to_zero"),
        (0x8001, 0x0080, "negative_half_min_fp32_subnormal_tie_to_negative_zero"),
        (0x0001, 0x0081, "just_above_half_min_fp32_subnormal_rounds_up"),
        (0x0001, 0x0140, "one_and_half_min_fp32_subnormal_tie_to_even_two"),
        (0x8001, 0x0140, "negative_subnormal_tie_to_even_two"),
        (0x0001, 0x0100, "exact_min_fp32_subnormal"),
        (0x0400, 0x0001, "fp16_min_normal_times_bf16_min_subnormal"),
        (0x03FF, 0x007F, "largest_input_subnormals_product"),
        (0x0001, 0x3F80, "fp16_subnormal_widens_exactly"),
        (0x3C00, 0x0001, "bf16_subnormal_widens_exactly"),
        (0x3C00, 0x0080, "exact_fp32_min_normal"),
        (0x3BFF, 0x0080, "just_below_fp32_min_normal"),
        (0x3C01, 0x0080, "just_above_fp32_min_normal"),
        (0x7BFF, 0x7F7F, "large_finite_inputs_overflow_to_infinity"),
        (0xFBFF, 0x7F7F, "large_finite_inputs_overflow_to_negative_infinity"),
        (0x3C00, 0x7F7F, "largest_bf16_is_finite_fp32"),
        (0x3C01, 0x7F7F, "large_finite_product_still_finite"),
        (0x3C08, 0x7F7F, "just_above_fp32_overflow_threshold"),
        (0x7BFF, 0x3F00, "fp16_max_times_half"),
    ]


def classify_result(bits: int) -> str:
    exponent, fraction = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    if exponent == 0xFF:
        return "nan" if fraction else "infinity"
    if exponent == 0:
        return "subnormal" if fraction else "zero"
    return "normal"


def make_cases(random_count: int = 2000, seed: int = 20260910) -> list[dict]:
    pairs = edge_cases()
    generator = random.Random(seed)
    for _ in range(random_count):
        while True:
            raw_a = generator.randrange(65536)
            if (raw_a >> 10) & 0x1F != 0x1F:
                break
        while True:
            raw_b = generator.randrange(65536)
            if (raw_b >> 7) & 0xFF != 0xFF:
                break
        expected = multiply_bits(raw_a, raw_b)
        pairs.append((raw_a, raw_b, f"random_finite_inputs_result_{classify_result(expected)}"))
    return [{"raw_a_fp16": a, "raw_b_bf16": b, "expected_fp32": multiply_bits(a,b), "kind": kind}
            for a,b,kind in pairs]


def self_checks(cases: list[dict]) -> dict:
    known = [
        (0x3E00, 0x3F81, 0x3FC18000),
        (0x3C00, 0x3F80, 0x3F800000),
        (0xBC00, 0x3F80, 0xBF800000),
        (0x8000, 0x3F80, 0x80000000),
        (0x8000, 0xBF80, 0x00000000),
        (0x7C00, 0xBF80, 0xFF800000),
        (0x7C00, 0x0000, CANONICAL_QNAN),
        (0x0001, 0x0080, 0x00000000),
        (0x8001, 0x0080, 0x80000000),
        (0x0001, 0x0081, 0x00000001),
        (0x0001, 0x0100, 0x00000001),
        (0x0001, 0x0140, 0x00000002),
        (0x8001, 0x0140, 0x80000002),
        (0x7BFF, 0x7F7F, 0x7F800000),
    ]
    for a,b,expected in known:
        observed = multiply_bits(a,b)
        assert observed == expected, (hex(a),hex(b),hex(observed),hex(expected))
    mismatches = []
    for index,row in enumerate(cases):
        native = independent_native_reference(row["raw_a_fp16"], row["raw_b_bf16"])
        if native != row["expected_fp32"]:
            mismatches.append({"index":index,"native":native,"exact":row["expected_fp32"]})
    assert not mismatches, mismatches[:5]
    return {"known_answer_checks": len(known), "independent_native_checks": len(cases),
            "independent_native_mismatches": len(mismatches), "passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "regenerated")
    args = parser.parse_args()
    cases = make_cases()
    checks = self_checks(cases)
    summary = {
        "label": "Exact software heterogeneous FP16 x BF16 to FP32 reference; no GPU execution",
        "operation": "Decode distinct 16-bit input formats, multiply exact rational values, round once to IEEE binary32",
        "rounding": "round to nearest, ties to even; gradual underflow; overflow to signed infinity",
        "special_value_policy": "Canonical positive quiet NaN 0x7fc00000 for any NaN operand or zero-times-infinity; otherwise sign XOR, including zero and infinity",
        "limitations": ["NaN payloads and exception flags are not propagated.",
                        "This is software reference behavior; native hardware may flush subnormals or follow different NaN policies.",
                        "Finite normal products need at most 19 significant bits, so FP32 represents them exactly; output rounding matters for underflow and overflow."],
        "example": {"fp16":1.5,"bf16":1.0078125,"fp32_product":1.51171875,
                    "raw_a_fp16":0x3E00,"raw_b_bf16":0x3F81,"expected_fp32":0x3FC18000},
        "random_seed":20260910,"random_finite_input_pairs":2000,"edge_cases":len(edge_cases()),
        "case_count":len(cases),"result_classes":dict(Counter(classify_result(row["expected_fp32"]) for row in cases)),
        "self_checks":checks,
        "independent_reference": "Native struct decodes half and BF16-as-high-16-bits-of-FP32; Python binary64 multiplication is exact for all finite FP16/BF16 products; struct packs once to FP32. NaN canonicalization matches the explicit fixture policy.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "heterogeneous_cases.json").write_text(json.dumps({"cases":cases},indent=2)+"\n")
    (args.output / "heterogeneous_reference.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
