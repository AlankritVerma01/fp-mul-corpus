#!/usr/bin/env python3
"""Check the published rows using only Python integers and the standard library."""
import argparse
import gzip
from pathlib import Path
import random
import re
import sys

# Order defines the global FP32 row index used for sampling.
SUITES = [
    ("fp16_fp32_mul_to_fp32_v1_exhaustive.mem.gz", 1_310_720),
    ("fp16_fp32_mul_to_fp32_v1_adversarial.mem", 676),
    ("fp16_fp32_mul_to_fp32_v1_random.mem", 100_000),
]
PILOT = ("fp16_bf16_mul_to_fp32_v0.mem", 2_050)
FP32_ROW = re.compile(rb"([0-9a-f]{4}) ([0-9a-f]{8}) ([0-9a-f]{8})\n")
BF16_ROW = re.compile(rb"([0-9a-f]{4})([0-9a-f]{4})([0-9a-f]{8})\n")
INF = 0x7f800000
QNAN = 0x7fc00000


def units(magnitude, fraction_bits):
    """Magnitude in units of the format's smallest positive subnormal."""
    exponent = magnitude >> fraction_bits
    if exponent == 0:
        return magnitude
    hidden = 1 << fraction_bits
    return (hidden + (magnitude & (hidden - 1))) << (exponent - 1)


def expected_bits(half, single):
    """Find the nearest positive FP32 encoding by integer midpoint comparisons."""
    sign = ((half >> 15) ^ (single >> 31)) << 31
    a, b = half & 0x7fff, single & 0x7fffffff
    if a > 0x7c00 or b > INF:
        return QNAN
    if a == 0x7c00 or b == INF:
        return QNAN if a == 0 or b == 0 else sign | INF
    if a == 0 or b == 0:
        return sign

    # The exact product is an integer times 2**(-24 - 149).
    product = units(a, 10) * units(b, 23)
    # Positive FP32 encodings increase with value. At the last midpoint
    # use the virtual next finite value 2**128; rounding to it overflows.
    lower, upper = 0, INF
    while upper - lower > 1:
        middle = (lower + upper) // 2
        if units(middle, 23) << 24 <= product:
            lower = middle
        else:
            upper = middle
    twice_midpoint = (units(lower, 23) + units(upper, 23)) << 24
    twice_product = product << 1
    take_upper = twice_product > twice_midpoint or (
        twice_product == twice_midpoint and lower & 1
    )
    return sign | (upper if take_upper else lower)


def check_file(directory, suite, chosen, offset, *, bf16=False):
    name, expected_count = suite
    path = directory / name
    pattern = BF16_ROW if bf16 else FP32_ROW
    opener = gzip.open if path.suffix == ".gz" else open
    rows = checked = mismatches = 0
    with opener(path, "rb") as stream:
        for rows, line in enumerate(stream, 1):
            fields = pattern.fullmatch(line)
            if fields is None:
                raise ValueError(f"{name}:{rows}: malformed record")
            if chosen is not None and offset + rows - 1 not in chosen:
                continue
            a, b, expected = (int(value, 16) for value in fields.groups())
            # Widen BF16 exactly by appending 16 zero fraction bits.
            actual = expected_bits(a, b << 16 if bf16 else b)
            checked += 1
            if actual != expected:
                if mismatches < 5:
                    print(f"{name}:{rows}: {line.decode().strip()}  computed={actual:08x}",
                          file=sys.stderr)
                mismatches += 1
    if rows != expected_count:
        raise ValueError(f"{name}: read {rows} rows, expected {expected_count}")
    print(f"{name}: rows={rows} checked={checked} mismatches={mismatches}")
    return checked, mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", type=Path, default=Path(__file__).resolve().parent / "vectors")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sample", type=int, default=25_000, help="FP32 rows sampled without replacement")
    group.add_argument("--all", action="store_true", help="check every FP32 result")
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()
    total = sum(count for _, count in SUITES)
    if not 1 <= args.sample <= total:
        parser.error(f"--sample must be between 1 and {total}")
    chosen = None
    if not args.all:
        chosen = set(random.Random(args.seed).sample(range(total), args.sample))
        print(f"FP32 sample seed={args.seed}")
    offset = checked = mismatches = 0
    for suite in SUITES:
        count, errors = check_file(args.vectors, suite, chosen, offset)
        offset += suite[1]
        checked += count
        mismatches += errors
    print(f"FP16 x FP32: checked={checked} mismatches={mismatches}")
    _, pilot_errors = check_file(args.vectors, PILOT, None, 0, bf16=True)
    return int(bool(mismatches or pilot_errors))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, EOFError) as error:
        sys.exit(str(error))
