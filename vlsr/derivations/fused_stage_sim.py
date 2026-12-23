"""A matrix product and the element work fused to it, moved word by word through one array and its local SRAM.

The question: may the array's partial sums and its streamed input use the local SRAM while the array multiplies, and what must wait?

The circuit (one of eight on ``nw45_vlsr``): 64 single-port macros, 32 of them active a clock, so 256 bytes a 500 MHz clock in either direction. The array takes one row of
the input each clock of its own (318.7 MHz), adds the partial sum it read for that row and writes the new one a pipeline later. A macro serves one access a clock, so reads and
writes share the 256 bytes; they do not need separate ports, only a turn. The vector lanes read a finished sum and write their result elsewhere.

``run`` steps the port clock. Every read a row needs must have arrived before the row enters; every sum must be written before a later pass over the same row reads it; a row
of element work starts only after its last sum is in the SRAM. Nothing is averaged. tests/test_fused_stages.py compares it with the engine's rule.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tile:
    rows: int                 # input rows (tokens) that meet each set of stationary weights
    folds: int                # passes over the rows, one per 64 of the product's depth
    sum_bytes: int            # partial-sum bytes of one row (columns x 4)
    input_bytes: int          # input bytes of one row streamed from the local SRAM (0: from the far memory)
    clocks_per_row: float = 1.0
    depth: int = 224          # array clocks from a row's entry to its sum (bf16 mesh: 224, INT8: 126)
    lane_clocks: float = 0.0  # array clocks of element work a finished row takes
    lane_bytes: int = 0       # local bytes the lanes read for it


def run(tile: Tile, tiles: int = 1, *, port_bytes: int = 256, port_ghz: float = 0.5, array_ghz: float = 0.3186743148502231) -> dict:
    """Port clocks until the last result, for ``tiles`` output tiles one after another: the array's part, the lanes' part, and the total."""
    ratio = port_ghz / array_ghz                       # port clocks in an array clock
    clock = 0.0
    matrix = lanes = 0.0
    for _ in range(tiles):
        begin = clock
        port = clock                                   # the port is free from here on
        entered = clock                                # when the last row entered the array
        written = [clock] * tile.rows                  # when each row's newest sum is in the SRAM
        pending = []                                   # sums on their way: (ready, row), oldest first
        for fold in range(tile.folds):
            for row in range(tile.rows):
                need = tile.input_bytes + (tile.sum_bytes if fold else 0)
                # Writes that are ready go first when the port is idle, or the pipeline would have to stop to hold them.
                while pending and pending[0][0] <= max(port, entered):
                    ready, at = pending.pop(0)
                    port = max(port, ready) + tile.sum_bytes / port_bytes
                    written[at] = port
                if fold and written[row] is None:      # this row's sum is still inside the array: wait for it
                    while written[row] is None:
                        ready, at = pending.pop(0)
                        port = max(port, ready) + tile.sum_bytes / port_bytes
                        written[at] = port
                start = max(port, written[row] if fold else clock)
                port = start + need / port_bytes
                entered = max(entered + tile.clocks_per_row * ratio, port)
                written[row] = None
                pending.append((entered + tile.depth * ratio, row))
        for ready, at in pending:
            port = max(port, ready) + tile.sum_bytes / port_bytes
            written[at] = port
        done = max(written)
        matrix += done - begin
        lane = port_free = done
        if tile.lane_clocks:                           # the lanes read finished rows, one after another
            for _row in range(tile.rows):
                port_free += tile.lane_bytes / port_bytes
                lane = max(lane + tile.lane_clocks * ratio, port_free)
        lanes += lane - done
        clock = lane
    return {"matrix": matrix, "lanes": lanes, "total": clock}


def alone(tile: Tile, *, port_bytes: int = 256, port_ghz: float = 0.5, array_ghz: float = 0.3186743148502231) -> dict:
    """Port clocks of the array and of its SRAM traffic if each had the other for nothing, and of the lanes."""
    ratio = port_ghz / array_ghz
    accesses = tile.folds * tile.input_bytes + (2 * tile.folds - 1) * tile.sum_bytes
    return {"array": tile.rows * tile.folds * tile.clocks_per_row * ratio, "sram": tile.rows * accesses / port_bytes,
            "lanes": tile.rows * max(tile.lane_clocks * ratio, tile.lane_bytes / port_bytes)}


if __name__ == "__main__":
    for name, tile in {"bf16, 1,024 rows, 384 folds, input streamed": Tile(1024, 384, 32 * 4, 64 * 2, lane_clocks=0.5, lane_bytes=128),
                       "bf16, 1,024 rows, 64 folds, input from HBM": Tile(1024, 64, 32 * 4, 0),
                       "INT8, 4,096 rows, 64 folds, input streamed": Tile(4096, 64, 64 * 4, 64, depth=126, lane_clocks=0.5, lane_bytes=256),
                       "INT8, 16 rows, 64 folds": Tile(16, 64, 64 * 4, 64, depth=126)}.items():
        got, parts = run(tile), alone(tile)
        print(f"{name}: {got['matrix']:,.0f} port clocks; array alone {parts['array']:,.0f}, SRAM alone {parts['sram']:,.0f}: "
              f"larger {got['matrix'] / max(parts['array'], parts['sram']):.3f}, sum {got['matrix'] / (parts['array'] + parts['sram']):.3f}; lanes {got['lanes']:,.0f}")
