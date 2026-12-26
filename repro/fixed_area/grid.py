"""Rank every split of the die by the block-time rule, before any is priced. Area is the engine's own, linear in the number of arrays and in SRAM."""
import itertools
import json
import math
import sys
from pathlib import Path

import predict
import study

VECTOR, MIB, CONTROLLER = 68.420987392 / 8, 24.504357504 / 2, 41.7395531520           # mm2: an eighth of the lanes, a MiB of SRAM, the HBM controllers


def main():
    store = Path(study.CACHE) / "array_area.json"
    held = json.loads(store.read_text()) if store.exists() else {}
    for rows, columns, load in itertools.product((32, 64, 128, 256), (32, 64, 128), (4, 8, 16, 32)):
        k = f"{rows}x{columns}|{load}"
        if k not in held:
            n = max(1, 16384 // (rows * columns))
            held[k] = study.area(study.design(rows=rows, columns=columns, arrays=n, load=load, shared=4))["mxu"] / n
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps(held))
    heads = [(m, "decode", b) for m in study.MODELS for b in (1, 16, 64)]
    base = {h: study.point((study.design(), *h)) for h in heads}
    found = []
    for (k, each), vector, local, ports in itertools.product(held.items(), (4, 6, 8, 10, 12, 14, 16, 20), (2, 4), (256, 512, 1024)):
        if ports > 256 * local:
            continue
        shape, load = k.split("|")
        rows, columns = map(int, shape.split("x"))
        arrays = math.floor((study.DIE - CONTROLLER - VECTOR * vector - MIB * (local + 2)) / each)
        if arrays < 1:
            continue
        d = dict(rows=rows, columns=columns, arrays=arrays, load=int(load), ports=ports, vector=vector, local=local, shared=2)
        gains = [base[h]["step_s"] / predict.step(base[h], d, *h[1:])[0] for h in heads]
        found.append((math.exp(sum(map(math.log, gains)) / len(gains)), gains, d))
    names = [f"{study.MODELS[m].split('-')[0].split(' ')[0]} {b}" for m, _, b in heads]
    for title, score in (("All nine points, geometric mean", lambda f: f[0]), *((n, lambda f, i=i: f[1][i]) for i, n in enumerate(names))):
        print("\n" + title)
        for f in sorted(found, key=score, reverse=True)[:int(sys.argv[1]) if len(sys.argv) > 1 else 3]:
            d = f[2]
            print(f"  {score(f):.3f}  {d['arrays']} of {d['rows']}x{d['columns']}, load {d['load']}, ports {8 * d['ports']}, local {d['local']}, lanes x{d['vector'] / 8}   " + " ".join(f"{g:.2f}" for g in f[1]))


if __name__ == "__main__":
    main()
