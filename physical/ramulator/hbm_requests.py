"""The HBM requests of real steps, as the engine prices them: python hbm_requests.py OUT.json CHIP.yaml MODEL/config.json BATCH [BATCH ...]

Every distinct request group a decode step asks of the "hbm" level, read off ``vlsr.dram_timing`` while the step is priced: contiguous
allocations read or written from their start, or gathers of rows of one size. ``seconds`` is the closed form's time for one such group.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def requests(chip, model, batch, context=4096):
    import vlsr.dram_timing as dt
    from vlsr.chipspec import compile_chip, runner
    found, inner = {}, dt._dram_traffic_service

    def service(level, traffic, rated):
        traffic = tuple(traffic)
        if level.name == "hbm":
            for pattern, reads, writes, row, allocations, _, copies in dt.access_groups(level, traffic):
                sizes = tuple(sorted((float(a.read_bytes), float(a.write_bytes)) for a in allocations)) if pattern == "stream" \
                    else tuple(sorted(float(a) for a in allocations)) if pattern == "random" else ()
                key = (pattern, float(row or 0), sizes)
                if key not in found and pattern != "addressed":
                    rate = dt._group_bandwidth(level, pattern, row, allocations, read_fraction=reads / (reads + writes))
                    found[key] = {"pattern": pattern, "row_bytes": row, "allocations": sizes, "bytes": reads + writes,
                                  "share": rate["wire_fraction_of_rated"], "seconds": (reads + writes) / rate["effective_bytes_per_s"]}
        return inner(level, traffic, rated)
    dt._dram_traffic_service = service
    try:
        result = runner.evaluate(compile_chip(chip), model, batch, context, options={"estimate_range": False})
    finally:
        dt._dram_traffic_service = inner
    return result, sorted(found.values(), key=lambda g: -g["seconds"])


if __name__ == "__main__":
    import vlsr.asserted
    vlsr.asserted.sensitivities = lambda *a, **k: {}
    out, chip, model, *batches = sys.argv[1:]
    rows = {}
    for batch in batches:
        result, groups = requests(chip, model, int(batch))
        rows[batch] = groups
        print(batch, result["tokens_per_s"], len(groups))
        for g in groups[:14]:
            print("  ", g["pattern"], g["row_bytes"], f"{g['bytes']:.4g} B", f"share {g['share']:.3f}", f"{g['seconds'] * 1e6:.2f} us",
                  str(g["allocations"])[:110], len(g["allocations"]))
    Path(out).write_text(json.dumps(rows))
