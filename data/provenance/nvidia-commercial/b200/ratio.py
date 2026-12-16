"""Arithmetic for replaying multiplicative unit conversions."""


def scaled_ratio(value, factor, scale, divisor):
    return value * factor * scale / divisor
