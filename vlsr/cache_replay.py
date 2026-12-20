"""Exact replay of bounded affine line streams through modulo-indexed LRU sets."""
from functools import lru_cache

import numpy as np
from numba import njit


@njit
def _replay(instructions, lines, sets, ways, scan_count):
    seen = np.zeros((lines + 7) // 8, dtype=np.uint8)
    residents = np.full((sets, ways), -1, dtype=np.int64)
    remaining = np.empty(len(instructions), dtype=np.int64)
    indices = np.empty(len(instructions), dtype=np.int64)
    counts = np.zeros((scan_count, 3), dtype=np.int64)
    depth = 0
    pc = 0
    while pc < len(instructions):
        op, argument, target, units, constant, width = instructions[pc, :6]
        if op == 1:  # Enter a repeat.
            indices[depth] = 0
            remaining[depth] = argument
            depth += 1
        elif op == 2:  # Advance the surrounding repeat or leave it.
            level = depth - 1
            remaining[level] -= 1
            if remaining[level]:
                indices[level] += 1
                pc = target
                continue
            depth -= 1
        else:
            start = constant
            for axis in range(min(depth, instructions.shape[1] - 6)):
                start += instructions[pc, 6 + axis] * indices[axis]
            first = target + start // units
            stop = target + (start + width - 1) // units + 1
            counts[argument, 0] += stop - first
            for line in range(first, stop):
                cache_set = line % sets
                offset = line // 8
                mask = 1 << (line % 8)
                for position in range(ways):
                    if residents[cache_set, position] == line:
                        break
                else:
                    if seen[offset] & mask:
                        counts[argument, 2] += 1
                    else:
                        seen[offset] |= mask
                        counts[argument, 1] += 1
                # Position zero is MRU. A miss displaces the final way.
                for index in range(position, 0, -1):
                    residents[cache_set, index] = residents[cache_set, index - 1]
                residents[cache_set, 0] = line
        pc += 1
    return counts


@lru_cache()
def replay_modulo(instructions, lines, sets, ways, scan_count):
    width = max(6, max(map(len, instructions)))
    encoded = np.zeros((len(instructions), width), dtype=np.int64)
    for index, row in enumerate(instructions):
        encoded[index, :len(row)] = row
    return tuple(map(tuple, _replay(encoded, lines, sets, ways, scan_count)))
