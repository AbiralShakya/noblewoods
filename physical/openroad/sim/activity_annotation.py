"""Check OpenSTA VCD coverage at the net drivers."""

from pathlib import Path


def output_pin_names(cells: Path) -> set:
    """Output pin names of the platform's cells, read from the generated models."""
    import re
    return set(re.findall(r"^\s*output\s+(\w+);", cells.read_text(), re.M))


def annotation_coverage(path: Path, out_pins: set) -> dict:
    """Parse `report_activity_annotation -report_unannotated`: count annotated pins and the
    unannotated ones that are cell outputs or top-level ports (inputs of a net take its driver's
    activity, so only drivers matter)."""
    lines = path.read_text().splitlines()
    vcd = int(next(l.split()[1] for l in lines if l.split()[:1] == ["vcd"]))
    un = [l.strip() for l in lines if l.startswith(" ") and l.strip()]
    outs = [p for p in un if "/" in p and p.rsplit("/", 1)[1] in out_pins]
    ports = [p for p in un if "/" not in p]
    return {"vcd_annotated_pins": vcd, "unannotated_pins": len(un),
            "unannotated_output_pins": len(outs) + len(ports), "examples": (outs + ports)[:5]}
