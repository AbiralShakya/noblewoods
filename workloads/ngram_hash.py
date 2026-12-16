"""Instruction schedule for a hashed n-gram gather on signed INT32 lanes."""

from collections import Counter
from functools import lru_cache

_LIMB_BITS = (30, 30, 3)
_LIMB_MASK = (1 << _LIMB_BITS[0]) - 1
_SIGN = -(1 << 31)


def _multiply(issue, token, shifted_multiplier):
    # Qwen bounds each multiplier by INT64_MAX // vocab_size. Add the
    # compile-time shifted multiplier limbs selected by each token bit. The low
    # limbs have room for the carry in a signed addition and comparison.
    lo = mid = hi = 0
    for bit, (m0, m1, m2) in enumerate(shifted_multiplier):
        mask = issue("int_and", token, 1 << bit)
        selected = issue("int_compare", 0, mask)
        lo = issue("int_add", lo, issue("int_mul", selected, m0))
        carry = issue("int_compare", _LIMB_MASK, lo)
        lo = issue("int_and", lo, _LIMB_MASK)
        mid = issue("int_add", mid, issue("int_mul", selected, m1))
        mid = issue("int_add", mid, carry)
        carry = issue("int_compare", _LIMB_MASK, mid)
        mid = issue("int_and", mid, _LIMB_MASK)
        hi = issue("int_add", hi, issue("int_mul", selected, m2))
        hi = issue("int_add", hi, carry)
    return lo, mid, hi


def _xor(issue, a, b):
    overlap = issue("int_and", a, b)
    twice_overlap = issue("int_shift_left", overlap, 1)
    return issue("int_sub", issue("int_add", a, b), twice_overlap)


def _bucket(issue, mixed, modulus, offset):
    remainder = 0
    # Flip the sign bit of the trial dividend and the comparison constant
    # so the measured signed comparator orders them as unsigned integers.
    limit = modulus - 1 + _SIGN
    for limb, width in zip(reversed(mixed), reversed(_LIMB_BITS)):
        for bit in reversed(range(width)):
            masked = issue("int_and", limb, 1 << bit)
            incoming = issue("int_compare", 0, masked)
            doubled = issue("int_shift_left", remainder, 1)
            trial = issue("int_add", doubled, incoming)
            biased = issue("int_add", trial, _SIGN)
            reduce = issue("int_compare", limit, biased)
            remainder = issue("int_sub", trial, issue("int_mul", modulus, reduce))
    return issue("int_add", remainder, offset)


def _tokens_in_segment(issue, token_ids, eos):
    # The current and immediately preceding IDs always participate. An EOS
    # in the preceding tokens pads all older positions with EOS.
    tokens = list(token_ids[:2])
    alive = 1
    for previous, older in zip(token_ids[1:], token_ids[2:]):
        below = issue("int_compare", previous, eos)
        above = issue("int_compare", eos, previous)
        non_eos = issue("int_add", below, above)
        alive = issue("int_mul", alive, non_eos)
        delta = issue("int_sub", older, eos)
        tokens.append(issue("int_add", eos, issue("int_mul", alive, delta)))
    return tokens


@lru_cache(maxsize=64)
def hash_work(vocab_size, ngram_size, heads_per_ngram):
    """Return per-token instructions, an ordered lane path and shared 32-bit operand words."""
    if ngram_size < 2 or heads_per_ngram < 1:
        raise ValueError("n-gram hash requires an order of at least two and at least one head per order")
    if not 0 < vocab_size <= 1 << 31:
        raise ValueError("n-gram hash requires a vocabulary representable by nonnegative INT32 token IDs")
    token_bits = max(1, (vocab_size - 1).bit_length())

    def schedule(function, *args):
        opcodes = []

        def record(opcode, _a, _b):
            opcodes.append(opcode)
            return 0

        function(record, *args)
        return tuple(opcodes)

    padding = schedule(_tokens_in_segment, (0,) * ngram_size, 0)
    product = schedule(_multiply, 0, ((0, 0, 0),) * token_bits)
    mix = schedule(_xor, 0, 0)
    bucket = schedule(_bucket, (0, 0, 0), 2, 0)
    # Products run independently by position. Each subsequent n-gram reuses
    # the XOR prefix, with independent limbs and independent per-head buckets.
    dependency = padding + product + mix * (ngram_size - 1) + bucket
    counts = (Counter(padding) + Counter(product * ngram_size)
              + Counter(mix * (len(_LIMB_BITS) * (ngram_size - 1)))
              + Counter(bucket * ((ngram_size - 1) * heads_per_ngram)))
    # Pre-shifted multiplier limbs, modulus/biased threshold/offset per
    # head, EOS, sign bias, shift, carry/mask, zero and bit masks.
    words = (len(_LIMB_BITS) * token_bits * ngram_size
             + 3 * (ngram_size - 1) * heads_per_ngram + 5 + max(token_bits, max(_LIMB_BITS)))
    return counts, dependency, words
