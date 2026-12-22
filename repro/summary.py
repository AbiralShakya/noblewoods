import json, sys
from pathlib import Path
out, exp = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
rows = json.loads((out / "final_design.json").read_text())
fd = {f"b{r['batch']}": r for r in rows}
b3 = json.loads((out / "b300.json").read_text())
# The two contraction mappers give different numbers, so a run is only compared with its own mapper's entry.
mapper = next((r["contraction_mapper"] for r in rows if r.get("contraction_mapper")), None)
want = exp["final_design"]["by_contraction_mapper"].get(mapper) if isinstance(mapper, str) else None
L = ["# Reproduction", "", f"Contraction mapper of this run: {mapper or 'not recorded'}"
     + ("" if want else " (no recorded expectation for it)"), "",
     "| quantity | reproduced | recorded | diff |", "|---|---:|---:|---:|"]
def row(name, got, want):
    d = "" if got is None or want is None else f"{100 * (got / want - 1):+.3f} %"
    L.append(f"| {name} | {got:.4g} | {want:.4g} | {d} |" if got is not None else f"| {name} | failed | {want} | |")
for b in ("b1", "b16") if want else ():
    row(f"final design {b} tok/s ({mapper})", fd[b]["tokens_per_s"], want[b]["tokens_per_s"])
    row(f"final design {b} J/token ({mapper})", fd[b]["energy_j_per_token"], want[b]["energy_j_per_token"])
for r in rows:
    if r.get("error"):
        L.append(f"| final design b{r['batch']} | failed: {r['error']} | | |".replace("\n", " "))
row("B300 b1 tok/s (graph)", b3["b1"]["tokens_per_s"], exp["b300"]["b1_tokens_per_s"])
row("B300 b16 tok/s (graph)", b3["b16"]["tokens_per_s"], exp["b300"]["b16_tokens_per_s"])
row("B300 kernel geometric-mean error", b3["kernel_gmean_error"], exp["b300"]["kernel_gmean_error"])
row("B300 kernel median error", b3["kernel_median_error"], exp["b300"]["kernel_median_error"])
L += ["", f"Circuit library: {len(json.loads((out / 'circuits.json').read_text())['options'])} options in circuits.json."]
(out / "SUMMARY.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
