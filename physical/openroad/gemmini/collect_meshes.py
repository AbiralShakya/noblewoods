"""Package Gemmini RTL and detailed-route equivalence, timing and power records."""

import argparse
import hashlib
import json
from pathlib import Path

PINS = {"chipyard": "157dd69e49b9866be2bf8db390ee78bc38cd4438",
        "gemmini": "8c3f9923a44a2fe2c7930587be297d6d4f8c09ca"}
# Chipyard's build.sbt links Rocket Chip and Gemmini to generators/hardfloat.
HARDFLOAT = "0ecaef097ce2accbd16a61613699450ed5533f29"
ROCKET_CHIP = "ece7b9ad544b07df39cd13b6fd7236562a26355d"
IMAGE = "sha256:be5461e2aef206922b50193c3535e5812fd91677cacd758efebec71072d9e094"
IMAGE_SIF = "e922c41912c16bae849751a182a2374425547bda408823d7e6e02f23bac44b99"


def mesh(folder):
    fmt, raw_rows, raw_cols, raw_latency, *geometry = folder.name.split("-")
    rows, cols, tile_latency = int(raw_rows), int(raw_cols), int(raw_latency)
    tile_rows, tile_columns, output_delay, stages = map(int, geometry or (1, 1, 0, 0))
    timing = json.loads((folder / "timing.json").read_text())
    if ("OpenRCX SPEF" not in timing["parasitics"]
            or min(timing["certified_setup_slack_ns"], timing["certified_hold_slack_ns"]) < 0
            or (folder / "5_route_drc.rpt").stat().st_size
            or (folder / "timing.json.setup.txt").read_text().strip()):
        raise ValueError(f"{folder}: failed detailed-route signoff")
    rtl = json.loads((folder / "rtl-check.json").read_text())
    gates = json.loads((folder / "activity.json").read_text())
    for source in ("real", "random"):
        def signature(case):
            return (case["stimulus_sha256"], case["outputs_checked"], case["mismatches"])
        if not gates[source] or list(map(signature, rtl[source])) != list(map(signature, gates[source])):
            raise ValueError(f"{folder}: mismatched or missing gate and RTL stimuli ({source})")
        if any(case["mismatches"] or case["outputs_checked"] <= 0 for case in gates[source]):
            raise ValueError(f"{folder}: failed equivalence ({source})")
        if stages:
            for gate, reference in zip(gates[source], rtl[source], strict=True):
                proof = gate["stock_equivalence"]
                if (proof != reference["stock_equivalence"] or proof["outputs_checked"] <= 0
                        or proof["bubble_slots"] <= 0
                        or proof["stock_retired_sha256"] != proof["candidate_retired_sha256"]):
                    raise ValueError(f"{folder}: Rocket MAC did not match stock Gemmini ({source})")
    hashes = {}
    for line in (folder / "hashes.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        hashes[Path(name).name] = digest
    config = folder / "config.mk"
    flow = config.read_text() if config.is_file() else ""
    return {
        "rows": rows, "columns": cols, "format": fmt, "tile_latency": tile_latency,
        "tile_rows": tile_rows, "tile_columns": tile_columns, "dataflow": "weight_stationary",
        "output_delay": output_delay, "mac_pipeline_stages": stages,
        "max_simultaneous_matmuls": 2, "tree_reduction": False,
        "certified_period_ps": timing["certified_period_ps"],
        "setup_slack_ns": timing["certified_setup_slack_ns"],
        "hold_slack_ns": timing["certified_hold_slack_ns"], "route_violations": 0,
        "core_area_um2": timing["area_um2"]["core"], "cell_area_um2": timing["area_um2"]["std_cells"],
        "timing": timing, "activity": gates, "rtl_equivalence": rtl, "sha256": hashes,
        "hierarchical_synthesis": "SYNTH_HIERARCHICAL = 1" in flow,
        "sat_sharing_skipped": "-noshare" in flow,
    }


def geometry(row):
    return tuple(row[key] for key in ("format", "rows", "columns", "tile_latency", "tile_rows", "tile_columns",
                                      "output_delay", "mac_pipeline_stages"))


def stock_rtl_names(row, suffix):
    name = "-".join(str(value) for value in (*geometry(row)[:6], 0, 0))
    return f"{name}.{suffix}", f"{name}-off.{suffix}"


def extend_catalog(base, measured):
    """Preserve qualified points and their metadata when adding measured geometries."""
    for key in ("schema_version", "platform", "orfs_oci_digest", "orfs_sif_sha256"):
        if base[key] != measured[key]:
            raise ValueError(f"catalog extension requires identical {key}")
    if any(key in base["upstream"] and base["upstream"][key] != value for key, value in measured["upstream"].items()):
        raise ValueError("catalog extension requires the same pinned sources")
    rows = list(base["meshes"])
    for row in measured["meshes"]:
        appended = {**row, "configuration_sha256": measured["configuration_sha256"]}
        if row["mac_pipeline_stages"]:
            appended["stock_rtl_identity"] = {
                name: measured["stock_rtl_identity"][name] for name in stock_rtl_names(row, "v")
            }
            appended["stock_rtl_source_sha256"] = {
                name: measured["stock_rtl_source_sha256"][name] for name in stock_rtl_names(row, "sv")
            }
            appended["rocket_integration_sha256"] = measured["rocket_integration_sha256"]
        rows.append(appended)
    shapes = [geometry(row) for row in rows]
    if len(shapes) != len(set(shapes)):
        raise ValueError("catalog extension would replace an already-qualified geometry")
    return {**base, "meshes": rows, "upstream": {**base["upstream"], **measured["upstream"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--extend", type=Path, metavar="CATALOG", help="append qualified points to this catalog")
    parser.add_argument("--sensitivity", type=Path)
    parser.add_argument("--default-mac-stages", action="append", default=[], metavar="ROWS:STAGES")
    args = parser.parse_args()
    meshes = [mesh(folder) for folder in args.records]
    dimensions = [geometry(row) for row in meshes]
    if len(dimensions) != len(set(dimensions)):
        raise ValueError("duplicate Gemmini mesh characterization")
    for folder in {folder.parent for folder in args.records}:
        for name, pin in PINS.items():
            if (folder / f"{name}.txt").read_text().strip() != pin:
                raise ValueError(f"{folder}: unexpected {name} pin")
        hardfloat = folder / "hardfloat.txt"
        if hardfloat.exists() and hardfloat.read_text().strip() != HARDFLOAT:
            raise ValueError(f"{folder}: unexpected HardFloat pin")
        if (folder / "image-sha256.txt").read_text().split()[0] != IMAGE_SIF:
            raise ValueError(f"{folder}: unexpected ORFS image checksum")
    path = Path(__file__).with_name("CharacterizeMesh.scala")
    table = {"schema_version": 1, "platform": "nangate45", "upstream": {**PINS, "hardfloat": HARDFLOAT},
             "orfs_oci_digest": IMAGE,
             "orfs_sif_sha256": IMAGE_SIF,
             "configuration_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "source": "Gemmini weight-stationary Mesh, Nangate45 TypTyp detailed route and gate switching.",
             "meshes": meshes}
    pipelined = [row for row in meshes if row["mac_pipeline_stages"]]
    if pipelined:
        identity = {}
        source_hashes = {}
        for folder, row in zip(args.records, meshes, strict=True):
            if not row["mac_pipeline_stages"]:
                continue
            if (folder.parent / "rocket-chip.txt").read_text().strip() != ROCKET_CHIP:
                raise ValueError(f"{folder}: unexpected Rocket Chip pin")
            for filename, names, dest in (
                ("stock-rtl-identity.txt", stock_rtl_names(row, "v"), identity),
                ("stock-rtl-source-sha256.txt", stock_rtl_names(row, "sv"), source_hashes),
            ):
                values = (folder.parent / filename).read_text().splitlines()
                hashes = {name: digest for digest, name in (line.split() for line in values)}
                for name in names:
                    digest = hashes.get(name)
                    if digest is None or dest.get(name, digest) != digest:
                        raise ValueError(f"{folder}: missing or inconsistent {filename} digest for {name}")
                    dest[name] = digest
            stock, disabled = stock_rtl_names(row, "v")
            if identity[stock] != identity[disabled] or row["sha256"].get(stock) != identity[stock]:
                raise ValueError(f"{folder}: lowered stage-zero RTL differs from the stock simulation input")
        table["upstream"]["rocket-chip"] = ROCKET_CHIP
        table["stock_rtl_identity"] = identity
        table["stock_rtl_source_sha256"] = source_hashes
        table["rocket_integration_sha256"] = {name: hashlib.sha256(path.with_name(name).read_bytes()).hexdigest()
                                              for name in ("rocket-fma.patch", "RocketFloatMac.scala",
                                                           "CharacterizeRocketMesh.scala")}
    if args.extend:
        table = extend_catalog(json.loads(args.extend.read_text()), table)
    dimensions = [geometry(row) for row in table["meshes"]]
    defaults = dict(table.get("defaults", {}).get("mac_pipeline_stages_by_rows", {}))
    for item in args.default_mac_stages:
        rows, stages = (int(value) for value in item.split(":"))
        if not any(("bf16", rows, rows // 2, 0, 1, 1, delay, stages) in dimensions
                   for delay in (0, stages)):
            raise ValueError(f"no qualified default BF16 mesh for {item}")
        defaults[str(rows)] = stages
    if defaults:
        table["defaults"] = {"mac_pipeline_stages_by_rows": defaults}
    if args.sensitivity:
        sensitivity = json.loads(args.sensitivity.read_text())
        if any(row["geometry"]["matrix_rows"] not in {m["rows"] for m in table["meshes"]} for row in sensitivity):
            raise ValueError("sensitivity report contains an unqualified Gemmini row count")
        table["reference_sensitivity"] = sensitivity
    args.output.write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    main()
