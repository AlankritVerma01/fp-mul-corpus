#!/usr/bin/env python3
"""Exact rational rounding used by the BF16 reference."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math


@dataclass(frozen=True)
class BinaryFormat:
    name: str
    precision: int  # Includes the implicit leading bit for normal values.
    min_exponent: int
    max_exponent: int
    max_fraction_index: int | None = None
    saturate: bool = False

    @property
    def min_normal(self) -> Fraction:
        return pow2(self.min_exponent)

    @property
    def min_subnormal(self) -> Fraction:
        return pow2(self.min_exponent - self.precision + 1)

    @property
    def max_finite(self) -> Fraction:
        index = self.max_fraction_index
        if index is None:
            index = 2 ** (self.precision - 1) - 1
        return (1 + Fraction(index, 2 ** (self.precision - 1))) * pow2(self.max_exponent)


FORMATS = {"fp32": BinaryFormat("fp32", 24, -126, 127)}


def pow2(exponent: int) -> Fraction:
    return Fraction(2**exponent) if exponent >= 0 else Fraction(1, 2 ** -exponent)


def floor_log2(value: Fraction) -> int:
    if value <= 0:
        raise ValueError("floor_log2 requires a positive rational")
    candidate = value.numerator.bit_length() - value.denominator.bit_length()
    return candidate - 1 if value < pow2(candidate) else candidate


def round_even(value: Fraction) -> int:
    """Round a nonnegative rational to nearest integer, ties to even."""
    if value < 0:
        raise ValueError("round_even requires a nonnegative rational")
    quotient, remainder = divmod(value.numerator, value.denominator)
    compare = 2 * remainder - value.denominator
    return quotient + int(compare > 0 or (compare == 0 and quotient % 2 == 1))


def quantize(value: Fraction | int | float | str, fmt: BinaryFormat) -> Fraction | float:
    """Round an exact value to the specified binary format."""
    value = Fraction(value)
    if value == 0:
        return Fraction(0)
    sign = -1 if value < 0 else 1
    magnitude = abs(value)
    exponent = max(floor_log2(magnitude), fmt.min_exponent)
    step = pow2(exponent - fmt.precision + 1)
    rounded = round_even(magnitude / step) * step
    if rounded > fmt.max_finite:
        return sign * fmt.max_finite if fmt.saturate else math.copysign(math.inf, sign)
    return sign * rounded

