#!/usr/bin/env python3
"""Validate and export the existing heterogeneous-multiply pilot for future RTL tests.

This script performs software checks only. It neither generates RTL nor invokes
a simulator, synthesis tool, FPGA, or GPU.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from heterogeneous_reference import classify_result, independent_native_reference, multiply_bits


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_ID = "fp16_bf16_mul_to_fp32_v0"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def relative_name(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def unsigned(value: object, width: int, description: str) -> int:
    if type(value) is not int or not 0 <= value < (1 << width):
        raise ValueError(f"{description} must be an unsigned {width}-bit integer")
    return value


def parse_vector_line(line: str) -> tuple[int, int, int]:
    if not re.fullmatch(r"[0-9a-f]{16}", line):
        raise ValueError("Each line must contain exactly 16 lowercase hexadecimal characters")
    # Parse a single integer and mask fields, independently of the export's
    # string concatenation. This defines bit positions, not byte endianness.
    packed = int(line, 16)
    return (packed >> 48) & 0xFFFF, (packed >> 32) & 0xFFFF, packed & 0xFFFFFFFF


def input_class(raw: int, exponent_bits: int, fraction_bits: int) -> str:
    exponent = (raw >> fraction_bits) & ((1 << exponent_bits) - 1)
    fraction = raw & ((1 << fraction_bits) - 1)
    if exponent == (1 << exponent_bits) - 1:
        return "nan" if fraction else "infinity"
    if exponent == 0:
        return "subnormal" if fraction else "zero"
    return "normal"


def export(fixtures_path: Path, contract_path: Path, output_directory: Path) -> dict:
    fixture_bytes = fixtures_path.read_bytes()
    fixture_document = json.loads(fixture_bytes)
    cases = fixture_document["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("Fixtures must contain a nonempty cases array")
    contract_bytes = contract_path.read_bytes()
    contract = json.loads(contract_bytes)
    if contract["contract_id"] != CONTRACT_ID:
        raise ValueError("Unexpected contract identifier")
    if contract["operation"] != "multiply" or contract["rounding_mode"] != "round_to_nearest_ties_to_even":
        raise ValueError("This exporter only supports the declared multiply/RNE contract")

    source_tuples = []
    for index, row in enumerate(cases):
        a = unsigned(row["raw_a_fp16"], 16, f"case {index} FP16 input")
        b = unsigned(row["raw_b_bf16"], 16, f"case {index} BF16 input")
        expected = unsigned(row["expected_fp32"], 32, f"case {index} FP32 result")
        # Freshly run both reference routes; do not trust a prior pass flag.
        exact = multiply_bits(a, b)
        native = independent_native_reference(a, b)
        if expected != exact or expected != native:
            raise ValueError(f"Case {index} disagrees: fixture={expected:08x}, exact={exact:08x}, independent={native:08x}")
        source_tuples.append((a, b, expected))

    output_directory.mkdir(parents=True, exist_ok=True)
    vector_path = output_directory / f"{CONTRACT_ID}.mem"
    vector_bytes = ("\n".join(f"{a:04x}{b:04x}{expected:08x}" for a,b,expected in source_tuples) + "\n").encode("ascii")
    vector_path.write_bytes(vector_bytes)

    # Independently read and parse the actual artifact, then recheck its values.
    reread = vector_path.read_bytes()
    if reread != vector_bytes or not reread.endswith(b"\n") or b"\r" in reread:
        raise ValueError("Written vector bytes or newline encoding differ")
    decoded = [parse_vector_line(line) for line in reread.decode("ascii").splitlines()]
    if decoded != source_tuples:
        raise ValueError("Independent integer parsing did not round-trip the source fixtures")
    for index, (a,b,expected) in enumerate(decoded):
        if multiply_bits(a,b) != expected:
            raise ValueError(f"Parsed vector {index} fails the exact reference")

    reference_path = ROOT / "generator" / "heterogeneous_reference.py"
    rounding_path = ROOT / "generator" / "rounding.py"
    manifest = {
        "contract_id": CONTRACT_ID,
        "purpose": "FP16 x BF16 to FP32 multiply test vectors.",
        "status": "Software fixture export and verification completed; no RTL, synthesis, FPGA, or GPU execution performed by this exporter.",
        "fixture_count": len(cases),
        "edge_case_count": sum(not row["kind"].startswith("random_") for row in cases),
        "random_case_count": sum(row["kind"].startswith("random_") for row in cases),
        "result_class_counts": dict(Counter(classify_result(row[2]) for row in source_tuples)),
        "fp16_input_class_counts": dict(Counter(input_class(row[0],5,10) for row in source_tuples)),
        "bf16_input_class_counts": dict(Counter(input_class(row[1],8,7) for row in source_tuples)),
        "negative_zero_result_count": sum(row[2] == 0x80000000 for row in source_tuples),
        "canonical_nan_result_count": sum(row[2] == 0x7FC00000 for row in source_tuples),
        "format": {
            "encoding": "ASCII lowercase hexadecimal",
            "characters_per_line_excluding_newline": 16,
            "newline": "LF, including the final line",
            "record_width_bits": 64,
            "field_order_left_to_right": ["FP16 A: 4 hex digits", "BF16 B: 4 hex digits", "expected FP32: 8 hex digits"],
            "packed_word_fields": {"63:48": "raw_a_fp16", "47:32": "raw_b_bf16", "31:0": "expected_fp32"},
            "byte_endianness": "Not specified or inferred: the text defines hexadecimal digits and integer bit fields, not byte serialization.",
            "line_order": "Same order as source cases array; first line is case index 0.",
        },
        "files": {
            "reference_fixtures": {"path":relative_name(fixtures_path),"sha256":sha256(fixture_bytes)},
            "contract": {"path":relative_name(contract_path),"sha256":sha256(contract_bytes)},
            "exported_vectors": {"path":relative_name(vector_path),"sha256":sha256(reread),"bytes":len(reread)},
            "exact_reference_source": {"path":relative_name(reference_path),"sha256":sha256(reference_path.read_bytes())},
            "rounding_model_source": {"path":relative_name(rounding_path),"sha256":sha256(rounding_path.read_bytes())},
        },
        "checks": {
            "fresh_exact_reference_checks": len(cases),
            "independent_native_reference_checks": len(cases),
            "independently_parsed_roundtrip_checks": len(decoded),
            "parsed_vector_exact_reference_checks": len(decoded),
            "mismatches": 0,
            "passed": True,
        },
        "coverage_limit": "A finite pilot corpus with edges and seeded random inputs; not exhaustive proof, IEEE compliance certification, timing verification, or hardware validation.",
    }
    (output_directory / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=ROOT / "regenerated" / "heterogeneous_cases.json")
    parser.add_argument("--contract", type=Path, default=ROOT / "contracts" / f"{CONTRACT_ID}.json")
    parser.add_argument("--output", type=Path, default=ROOT / "regenerated")
    args = parser.parse_args()
    manifest = export(args.fixtures,args.contract,args.output)
    print(json.dumps({"contract_id":manifest["contract_id"],"fixture_count":manifest["fixture_count"],
                      "checks":manifest["checks"],"exported_vectors":manifest["files"]["exported_vectors"]},indent=2))


if __name__ == "__main__":
    main()
