"""What docs/results/fixed_area.md rests on, kept as numbers: repro/fixed_area/points.json, from the priced points of run.py.

    python repro/fixed_area/run.py --set path --batch 16 --mapper accelforge       prices them (FIXED_AREA_CACHE says where they are kept)
    python repro/fixed_area/export.py                                              writes points.json: a simulation each, and the tables of the page that those points complete

A table is stored only when every point it needs has been priced. scripts/check_docs_against_bundles.py holds the page against this file through docs/number_sources.json."""
import json
from pathlib import Path

import predict
import report
import study

OUT = Path(__file__).with_name("points.json")
TABLES = ("areas", "steps", "steps_dense", "ledger", "limits", "sums", "breakeven", "wires", "rtl", "path", "energy", "verdicts", "stress")


def main():
    points = {}
    for name in {k: v for s in predict.SETS.values() for k, v in s.items()}:
        for model in study.MODELS:
            for phase, batch in study.POINTS:
                for mapper in report.MAPPERS:
                    r = report.get(name, model, phase, batch, mapper)
                    if r:
                        points[f"{name}|{model}|{phase}|{batch}|{mapper or 'accelforge'}"] = {
                            "tokens_per_s": report.speed(r), "step_ms": 1e3 * r["step_s"], "mj_per_token": 1e3 * r["energy_j"] / r["tokens"], "mapper": r["mapper"],
                            "ms_by_kind": report.ledger(r)}
    tables, blocks = {}, report.blocks()
    for name in TABLES:
        try:
            lines = "\n".join(blocks[name]()).splitlines()
        except (KeyError, TypeError, AttributeError):
            continue
        whole = name in ("areas", "wires", "rtl") or not any(cell.strip() in ("", "-", "- / -") or cell.strip().endswith("/ -") for line in lines[2:] for cell in line.strip("|").split("|"))
        wanted = {"steps": 6, "steps_dense": 6, "ledger": 4 + 4 + len(predict.OTHERS)}.get(name)
        if whole and (wanted is None or len(lines) == wanted + 2):
            tables[name] = lines
    OUT.write_text(json.dumps({"kind": "simulation, but for the table rtl (clocks of RTL) and the tables areas and wires (analytical estimates)", "points": points, "tables": tables}, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    print(len(points), "points; tables:", ", ".join(tables))


if __name__ == "__main__":
    main()
