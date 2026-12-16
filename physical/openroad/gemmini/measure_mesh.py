"""Check a Gemmini mesh and measure stationary-weight gate-level switching."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np

SIM = Path(__file__).resolve().parents[1] / "sim"
sys.path.insert(0, str(SIM))
from activity_annotation import annotation_coverage, output_pin_names
from make_stimulus import bf16_bits_from_f32, quantize, random_codes
from sa_model import column_reference, write_hex

WIDTH = {"int8": 8, "bf16": 16}


VERILATOR_MAX_JOBS = 8

def bench(rows, cols, tile_rows, tile_cols, width, fp, cycles, period, start, stop, depth=0, boundary=False, probe_rows=0):
    activation = "a"
    weights = "d"
    ports = [".clock(clk)", ".reset(reset)"]
    suffix = "_bits" if fp else ""
    partial_bits = cols * 32 if boundary else 0
    partial_declaration = f"reg [{partial_bits - 1}:0] partial = 0;" if boundary else ""
    partial_prefix = "partial, " if boundary else ""
    for row in range(rows):
        group, offset = divmod(row, tile_rows)
        ports.append(f".io_in_a_{group}_{offset}{suffix}({activation}[{row * width} +: {width}])")
    for col in range(cols):
        group, offset = divmod(col, tile_cols)
        port = f"{group}_{offset}"
        partial = f"partial[{col * 32} +: 32]" if boundary else f"{width}'b0"
        ports.extend((
            f".io_in_b_{port}{suffix}({partial})",
            f".io_in_d_{port}{suffix}({weights}[{col * width} +: {width}])",
            f".io_in_control_{port}_dataflow(1'b1)",
            f".io_in_control_{port}_propagate(propagate)",
            f".io_in_control_{port}_shift(5'b0)",
            f".io_in_id_{port}(ids[{col}])",
            f".io_in_last_{port}(last[{col}])",
            f".io_in_valid_{port}(valid[{col}])",
            f".io_out_b_{port}{suffix}(result[{col * 32} +: 32])",
            f".io_out_valid_{port}(retired_valid[{col}])",
            f".io_out_id_{port}(retired_id[{col}])",
            f".io_out_last_{port}(retired_last[{col}])",
        ))
        if boundary:
            ports.extend((f".io_out_c_{port}{suffix}(forwarded[{col * 32} +: 32])",
                          f".io_out_control_{port}_shift(control[{col * 7} +: 5])",
                          f".io_out_control_{port}_dataflow(control[{col * 7 + 5}])",
                          f".io_out_control_{port}_propagate(control[{col * 7 + 6}])"))
    boundary_wires = (f"wire [{cols * 32 - 1}:0] forwarded; wire [{cols * 7 - 1}:0] control;"
                      if boundary else "")
    boundary_fields = ", forwarded, control" if boundary else ""
    boundary_format = " %h %h" if boundary else ""
    probe = ""
    if probe_rows:
        signals = ", ".join(f"dut.block_0_0.io_out_a_{row}_0{suffix}"
                            for row in reversed(range(probe_rows)))
        probe = f"wire [{probe_rows * width - 1}:0] east = {{{signals}}};"
        boundary_fields += ", east"
        boundary_format += " %h"
    ports = ",\n        ".join(ports)
    return f"""
`timescale 1ps/1ps
module tb_mesh;
    reg clk = 0;
    reg reset = 1;
    reg propagate = 0;
    reg [{rows * width - 1}:0] a = 0;
    reg [{cols * width - 1}:0] d = 0;
    reg [{cols - 1}:0] valid = 0, ids = 0, last = 0;
    wire [{cols - 1}:0] retired_valid, retired_id, retired_last;
    wire [{cols * 32 - 1}:0] result;
    {boundary_wires}
    {probe}
    {partial_declaration}
    reg [{(rows + cols) * width + 3 * cols + partial_bits}:0] stim [0:{cycles - 1}];
    integer out, cycle;
    Mesh dut (
        {ports}
    );
    initial begin
        $readmemh("stim.hex", stim);
        out = $fopen("retired.hex", "w");
        #{period // 2} clk = 1;
        #{period - period // 2} clk = 0;
        reset = 0;
        for (cycle = 0; cycle < {cycles}; cycle = cycle + 1) begin
            {{{partial_prefix}last, ids, valid, propagate, d, a}} = stim[cycle];
            if (cycle == {start} && $test$plusargs("trace")) begin
                $dumpfile("switching.vcd");
                $dumpvars({depth}, dut);
            end
            #{period // 2} clk = 1;
            #1 $fwrite(out, "%h %h %h %h{boundary_format}\\n", result, retired_valid, retired_id, retired_last{boundary_fields});
            #{period - period // 2 - 1} clk = 0;
            if (cycle == {stop - 1} && $test$plusargs("trace")) $dumpoff;
        end
        $fclose(out);
        $finish;
    end
endmodule
"""


def partial_input(args, slot, column):
    """A small directed input sum on the assembled port, with neighboring columns fed different words."""
    if args.reference_netlist is None or (slot + column) % 4 == 0:
        return 0
    return (slot + column) % 4 if args.format == "int8" else 0x3F000000 + ((slot + column) % 4 << 22)


def stimulus(args, weights, tokens, width, drain, sparse=False, bank=1):
    def pack(items):
        return sum(word << (i * width) for i, word in enumerate(items))

    rows, cols = args.rows, args.columns
    hop = args.tile_latency + 1
    v_hop = hop + args.pe_latency
    payload_bits = (rows + cols) * width
    valid_all = ((1 << cols) - 1) << (payload_bits + 1)
    # Gemmini shifts d through the bank selected by propagate and computes on the other bank.
    # Load with the opposite selection to compute. The input and control traverse the same tile delays, so
    # the mesh accepts a new stationary weight row on every clock.
    for row in reversed(weights):
        yield valid_all | ((1 - bank) << payload_bits) | (pack(row) << (rows * width))
    select_weight = bank << payload_bits
    skew = [row // args.tile_rows * v_hop for row in range(rows)]
    for cycle in range(len(tokens) + drain):
        def token_at(slot):
            return tokens[slot] if 0 <= slot < len(tokens) else None

        issued = [token_at(cycle - delay) for delay in skew]
        activations = [token[row] if token is not None else 0 for row, token in enumerate(issued)]
        control = valid_all
        partial = 0
        if sparse:
            control = 0
            for col in range(cols):
                slot = cycle - col // args.tile_columns * hop
                if slot < 0 or token_at(slot) is not None:
                    control |= 1 << (payload_bits + 1 + col)
                    if slot >= 0:
                        control |= (slot % 2) << (payload_bits + 1 + cols + col)
                        control |= int(slot % 5 == 4) << (payload_bits + 1 + 2 * cols + col)
                        partial |= partial_input(args, slot, col) << (payload_bits + 1 + 3 * cols + 32 * col)
        yield partial | control | select_weight | pack(activations)


def operands(args, case, source, count):
    fmt, rows, cols = args.format, args.rows, args.columns
    if source == "random":
        rng = np.random.default_rng(1000 + case)
        return (random_codes(fmt, rng, (rows, cols)).tolist(), random_codes(fmt, rng, (count, rows)).tolist(),
                {"source": "uniform rounded operands (INT8: all codes)", "seed": 1000 + case})
    with np.load(args.operands) as captures:
        sites = sorted(key.removesuffix(".weight") for key in captures if key.endswith(".weight"))
        site = sites[case % len(sites)]
        weight, activation = captures[f"{site}.weight"], captures[f"{site}.input"]
    w, x = quantize(fmt, weight, bf16_bits_from_f32(weight), activation)
    rng = np.random.default_rng(case)
    k = int(rng.integers(w.shape[1] // rows)) * rows
    provenance = json.loads(args.operands.with_suffix(".json").read_text())
    provenance.pop("token_ids", None)
    if args.stationary == "activations":
        # Input-stationary use of the same mesh: a tile of token activations stays in the PEs and the
        # weight rows of successive output channels stream through it.
        if len(x) < cols or len(w) < count:
            raise ValueError(f"{site} capture needs {cols} tokens and {count} output channels")
        t = int(rng.integers(len(x) // cols)) * cols
        provenance.update(site=site, row_origin=k, token_origin=t, channels=count, stationary="activations")
        return x[t:t + cols, k:k + rows].T.tolist(), w[:count, k:k + rows].tolist(), provenance
    if len(activation) < count:
        raise ValueError(f"{site} capture needs at least {count} input tokens")
    n = int(rng.integers(w.shape[0] // cols)) * cols
    provenance.update(site=site, row_origin=k, column_origin=n, tokens=count)
    return w[n:n + cols, k:k + rows].T.tolist(), x[:count, k:k + rows].tolist(), provenance


def power_window(args, work, period, rows, cols, begin, end, lines, *, observe_power=True, reuse_build=None):
    work.mkdir(parents=True, exist_ok=True)
    fmt = args.format
    width = 8 if fmt == "int8" else 16
    (work / "bench.sv").write_text(bench(rows, cols, args.tile_rows, args.tile_columns, width, fmt == "bf16",
                                       len(lines), period, begin, end, args.dump_depth,
                                       bool(args.reference_netlist), args.probe_block_rows))
    stimulus_bits = (rows + cols) * width + 1 + 3 * cols
    if args.reference_netlist:
        stimulus_bits += 32 * cols
    write_hex(str(work / "stim.hex"), lines, stimulus_bits)
    sources = ["bench.sv", str(args.netlist.resolve()), *(str(extra.resolve()) for extra in args.extra_netlist)]
    if args.cells:
        sources.append(str(args.cells.resolve()))
    trace = bool(args.cells and observe_power and not args.no_power)
    scope = args.power_scope
    if args.simulator == "verilator":
        # Verilator 5.022 can abort with "attempted to destroy locked Thread Pool" at 32 build
        # jobs; the build job count does not affect the simulation.
        jobs = min(int(os.environ.get("NUM_CORES", "1")), VERILATOR_MAX_JOBS)
        cmd = ["verilator", "--binary", "--timing", "--top-module", "tb_mesh", "-Wno-fatal",
               "-j", str(jobs), "-o", "sim_mesh",
               "-MAKEFLAGS", "CXX=c++ LINK=c++ AR=ar PYTHON3=python3"]
        if trace:
            cmd += ["--trace", "--trace-underscore"]
            if args.dump_depth:
                cmd += ["--trace-depth", str(args.dump_depth + 1)]
        simulator = [(work / "obj_dir/sim_mesh").resolve()]
    else:
        cmd = ["iverilog", "-g2012", "-s", "tb_mesh", "-o", "sim.vvp"]
        if args.iverilog_lib:
            cmd += ["-B", str(args.iverilog_lib)]
        simulator = ["vvp", "-n", "sim.vvp"]
    compile_start = monotonic()
    if reuse_build is not None and args.simulator == "verilator":
        if (work / "bench.sv").read_bytes() != (reuse_build / "bench.sv").read_bytes():
            raise ValueError("cannot reuse a Verilator build for a different testbench")
        simulator = [(reuse_build / "obj_dir/sim_mesh").resolve()]
    else:
        subprocess.run(cmd + sources, cwd=work, check=True)
    simulate_start = monotonic()
    subprocess.run(simulator + (["+trace"] if trace else []), cwd=work, check=True)
    report = {"period_ps": period, "compile_wall_s": simulate_start - compile_start,
              "simulate_wall_s": monotonic() - simulate_start, "stimulus_sha256": hashlib.sha256((work / "stim.hex").read_bytes()).hexdigest()}
    if trace:
        annotate_start = monotonic()
        vcd = work / "switching.vcd"
        if args.simulator == "verilator":
            scope = verilator_window(vcd, scope, (begin + 1) * period, (end + 1) * period)
        power = (work / "power.json").resolve()
        env = {**os.environ, "NW_OUT": str(power), "NW_VCD": str(vcd.resolve()),
               "NW_SCOPE": scope, "NW_PERIOD": str(period / 1000), "NW_VECTOR_IO": "1",
               "NW_CLOCK_PORT": "clock"}
        script = SIM.parent / "scripts" / "nw_analyze.tcl"
        subprocess.run(["openroad", "-no_init", "-exit", str(script)], env=env, check=True)
        cov = annotation_coverage(power.with_suffix(".json.annot.txt"), output_pin_names(args.cells))
        expected = json.loads(power.read_text()).get("signal_drivers")
        cov["expected_signal_drivers"] = expected
        if not expected or not cov["vcd_annotated_pins"] or cov["unannotated_output_pins"] > 0.01 * expected:
            raise ValueError(f"insufficient annotation coverage: {cov}")
        p = json.loads(power.read_text())["power"]
        report.update(power_w=p, vcd_annotation=cov, window_cycles=end - begin,
                      dynamic_pj_per_cycle=(p["total"]["internal_w"] + p["total"]["switching_w"]) * period)
        vcd.unlink()
        report["annotate_wall_s"] = monotonic() - annotate_start
    return report


def verilator_window(path, scope, start, stop):
    """Cut the drain from a VCD and find the elaborated DUT scope."""
    with path.open("r+b") as trace:
        stack = []
        scopes = []
        for line in trace:
            words = line.split()
            if words and words[0] == b"$scope":
                stack.append(words[2].decode())
                candidate = "/".join(stack)
                if candidate in (scope, f"TOP/{scope}"):
                    scopes.append(candidate)
            elif words and words[0] == b"$upscope":
                stack.pop()
            elif words and words[0] == b"$enddefinitions":
                break
        if len(scopes) != 1:
            raise ValueError(f"{path}: expected one VCD scope for {scope}, found {scopes}")

        first = None
        while True:
            offset = trace.tell()
            line = trace.readline()
            if not line:
                raise ValueError(f"{path}: trace ended before time {stop} ps")
            if not line.startswith(b"#"):
                continue
            timestamp = int(line[1:])
            if first is None:
                first = timestamp
                if first != start:
                    raise ValueError(f"{path}: trace begins at {first} ps, expected {start} ps")
            if timestamp >= stop:
                trace.seek(offset)
                trace.write(f"#{stop}\n".encode())
                trace.truncate()
                return scopes[0]


def geometry(args):
    hop = args.tile_latency + 1
    v_hop = hop + args.pe_latency
    return hop, (args.rows // args.tile_rows) * v_hop + args.output_delay, args.columns // args.tile_columns


def checked_results(args, work, tokens, weights, *, sparse=False, result=None):
    rows, cols = args.rows, args.columns
    hop, vertical, _ = geometry(args)
    if result is None:
        result = read_retirements(work)
    retired = hashlib.sha256()
    for slot, vec in enumerate(tokens):
        for col in range(cols):
            tick = rows + vertical + (col // args.tile_columns) * hop + slot - 1
            word, valid, tag, last = result[tick][:4]
            if ((int(valid, 16) >> col) & 1) != (vec is not None):
                raise ValueError(f"{work}: wrong valid bit for slot {slot}, column {col}")
            if vec is None:
                continue
            if sparse and (((int(tag, 16) >> col) & 1) != slot % 2
                           or ((int(last, 16) >> col) & 1) != (slot % 5 == 4)):
                raise ValueError(f"{work}: misaligned result metadata for slot {slot}, column {col}")
            expected = column_reference(args.format, vec, [weights[row][col] for row in range(rows)],
                                        partial_input(args, slot, col))
            word = word.zfill(cols * 8)
            end = (cols - col) * 8
            got = word[end - 8:end].lower()
            if got != f"{expected:08x}":
                raise ValueError(f"{work}: slot {slot}, column {col}: {got} != {expected:08x}")
            retired.update(bytes.fromhex(got))
    if sparse:
        for col in range(cols):
            after = rows + vertical + (col // args.tile_columns) * hop + len(tokens) - 1
            if any(int(line[1], 16) & (1 << col) for line in result[after:]):
                raise ValueError(f"{work}: spurious retirement after the last slot in column {col}")
    return retired.hexdigest()


def check_stock(args, work, weights, tokens, width, period, reuse_case):
    baseline = copy(args)
    baseline.netlist, baseline.cells, baseline.extra_netlist = args.stock_netlist, None, []
    baseline.reference_netlist = None
    baseline.probe_block_rows = 0
    candidate = copy(args)
    candidate.reference_netlist = None
    candidate.probe_block_rows = 0
    baseline.tile_latency, baseline.output_delay, baseline.pe_latency = 0, 0, 0
    baseline.tile_rows, baseline.tile_columns = 1, 1
    slots = [item for index, token in enumerate(tokens)
             for item in ([token, None] if index % 3 == 1 else [token])]
    hashes = []
    for settings, label in ((baseline, "stock"), (candidate, "candidate")):
        hop, vertical, columns = geometry(settings)
        lines = list(stimulus(settings, weights, slots, width, vertical + columns * hop, sparse=True))
        path = work / label
        power_window(settings, path, period, args.rows, args.columns, 0, len(lines), lines,
                     observe_power=False, reuse_build=reuse_case / label if reuse_case else None)
        hashes.append(checked_results(settings, path, slots, weights, sparse=True))
    if hashes[0] != hashes[1]:
        raise ValueError(f"{work}: stock and candidate retired different BF16 streams")
    return {"stock_retired_sha256": hashes[0], "candidate_retired_sha256": hashes[1],
            "outputs_checked": len(tokens) * args.columns, "bubble_slots": len(slots) - len(tokens)}


def read_retirements(work):
    return [line.split() for line in (work / "retired.hex").read_text().splitlines()]


def compare_boundary(args, work):
    """Compare every bottom valid bit and all data/control words while a column is valid."""
    digests = []
    for label in ("stationary", "reference"):
        digest = hashlib.sha256()
        for tick, line in enumerate(read_retirements(work / label)):
            result, valid, tag, last, forwarded, control, *east = (int(word, 16) for word in line)
            # Ignore the activation pipeline's unspecified state before the first inputs can emerge.
            if east and tick >= args.probe_block_rows * (args.tile_latency + 1):
                width = WIDTH[args.format] * args.probe_block_rows
                digest.update(east[0].to_bytes((width + 7) // 8, "little"))
            digest.update(valid.to_bytes((args.columns + 7) // 8, "little"))
            for col in range(args.columns):
                if valid & (1 << col):
                    for word, width in ((result, 32), (tag, 1), (last, 1), (forwarded, 32), (control, 7)):
                        field = (word >> (col * width)) & ((1 << width) - 1)
                        digest.update(field.to_bytes((width + 7) // 8, "little"))
        digests.append(digest.hexdigest())
    if digests[0] != digests[1]:
        raise ValueError(f"{work}: routed and RTL bottom boundary streams differ")
    return digests[0]


def measure(args, case, source, reuse_case=None):
    fmt, rows, cols = args.format, args.rows, args.columns
    hop, vertical, columns = geometry(args)
    drain = vertical + columns * hop
    weights, tokens, provenance = operands(args, case, source, max(128, drain + 34))
    width = 8 if fmt == "int8" else 16
    sparse = args.no_power
    if sparse:
        tokens = [slot for i, token in enumerate(tokens) for slot in ([token, None] if i % 3 == 1 else [token])]
    lines = list(stimulus(args, weights, tokens, width, drain, sparse=sparse))
    first_batch = len(lines)
    second_weights = None
    if args.reference_netlist:
        # Exercise weight replacement in the same running mesh with both resident banks in use.
        second_weights = [row[1:] + row[:1] for row in reversed(weights)]
        lines.extend(stimulus(args, second_weights, tokens, width, drain, sparse=True, bank=0))
    period = args.period_ps
    begin = rows + drain - hop - 1
    end = rows + len(tokens)
    work = args.work / f"{source}-{case}"
    report = power_window(args, work / "stationary", period, rows, cols, begin, end, lines,
                          reuse_build=reuse_case / "stationary" if reuse_case else None)
    if second_weights is None:
        retired_hash = checked_results(args, work / "stationary", tokens, weights, sparse=sparse)
        batches = 1
    else:
        samples = read_retirements(work / "stationary")
        one = checked_results(args, work / "stationary", tokens, weights, sparse=True, result=samples[:first_batch])
        two = checked_results(args, work / "stationary", tokens, second_weights, sparse=True,
                              result=samples[first_batch:])
        retired_hash = hashlib.sha256(bytes.fromhex(one + two)).hexdigest()
        batches = 2
    report.update(outputs_checked=batches * sum(token is not None for token in tokens) * cols, mismatches=0,
                  stimulus=provenance, useful_macs_per_cycle=rows * cols, retired_sha256=retired_hash)
    if args.reference_netlist:
        reference = copy(args)
        reference.netlist, reference.cells, reference.extra_netlist = args.reference_netlist, None, []
        power_window(reference, work / "reference", period, rows, cols, begin, end, lines, observe_power=False,
                     reuse_build=reuse_case / "reference" if reuse_case else None)
        report["rtl_boundary_sha256"] = compare_boundary(args, work)
    if args.stock_netlist:
        report["stock_equivalence"] = check_stock(args, work, weights, [t for t in tokens if t is not None][:16],
                                                  width, period, reuse_case)
    if args.cells and not args.no_power:
        idle_words = list(stimulus(args, weights, [[0] * rows] * len(tokens), width, drain))
        reuse = {"reuse_build": (reuse_case or work) / "stationary"}
        idle = power_window(args, work / "idle", period, rows, cols, begin, end, idle_words, **reuse)
        shift_words = [sum(word << (width * i) for i, word in enumerate(row)) << (rows * width)
                       for row in reversed(weights)]
        shift_mask = ((1 << (width * cols)) - 1) << (rows * width)
        def with_shift(stream):
            return [word if cycle < rows else
                    (word & ~shift_mask) | shift_words[(cycle - rows) % rows]
                    for cycle, word in enumerate(stream)]
        shift = power_window(args, work / "weight-shift", period, rows, cols, begin, end, with_shift(idle_words), **reuse)
        mixed = power_window(args, work / "mixed", period, rows, cols, begin, end, with_shift(lines), **reuse)
        baseline = idle["dynamic_pj_per_cycle"]
        report.update(idle=idle, shift=shift, mixed=mixed,
                      dynamic_pj_per_mac=(report["dynamic_pj_per_cycle"] - baseline) / (rows * cols),
                      shift_pj_per_write=(shift["dynamic_pj_per_cycle"] - baseline) / (rows * cols),
                      mixed_additive_residual_pj_per_cycle=mixed["dynamic_pj_per_cycle"]
                      - report["dynamic_pj_per_cycle"] - shift["dynamic_pj_per_cycle"] + baseline)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("netlist", type=Path)
    parser.add_argument("format", choices=("int8", "bf16"))
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--tile-latency", type=int, default=0)
    parser.add_argument("--tile-rows", type=int, default=1)
    parser.add_argument("--tile-columns", type=int, default=1)
    parser.add_argument("--output-delay", type=int, default=0)
    parser.add_argument("--pe-latency", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--probe-block-rows", type=int, default=0)
    parser.add_argument("--reference-netlist", type=Path)
    parser.add_argument("--stock-netlist", type=Path)
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--period-ps", type=int, required=True)
    parser.add_argument("--iverilog-lib", type=Path)
    parser.add_argument("--simulator", choices=("iverilog", "verilator"), default="iverilog")
    parser.add_argument("--cells", type=Path)
    parser.add_argument("--operands", type=Path)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--extra-netlist", type=Path, action="append", default=[],
                        help="further Verilog compiled with the netlist, such as a block macro's netlist")
    parser.add_argument("--power-scope", default="tb_mesh/dut",
                        help="VCD scope of the routed design whose power is measured")
    parser.add_argument("--dump-depth", type=int, default=0, help="VCD hierarchy depth (0: all)")
    parser.add_argument("--no-power", action="store_true", help="check retired results only")
    parser.add_argument("--stationary", choices=("weights", "activations"), default="weights",
                        help="which real operand stays in the PEs (activations: input-stationary use)")
    args = parser.parse_args()
    if (min(args.rows, args.columns, args.tile_rows, args.tile_columns) < 1
            or args.rows % args.tile_rows or args.columns % args.tile_columns
            or min(args.tile_latency, args.output_delay) < 0):
        parser.error("tile dimensions must divide the physical mesh and delays must be nonnegative")
    if args.pe_latency and (args.format != "bf16" or (args.tile_rows, args.tile_columns) != (1, 1)
                            or not args.stock_netlist):
        parser.error("pipelined BF16 uses single-PE tiles and requires the stock netlist for equivalence")
    if min(args.cases, args.workers) < 1 or args.period_ps < 4 or args.dump_depth < 0:
        parser.error("cases and workers must be positive, period-ps at least 4, and dump-depth nonnegative")
    if not 0 <= args.probe_block_rows <= args.rows or (args.probe_block_rows and not args.reference_netlist):
        parser.error("probe-block-rows requires a reference netlist and a row count within the mesh")
    if args.reference_netlist and not args.no_power:
        parser.error("reference-netlist requires the detached no-power gate check")
    sources = ("real", "random") if args.operands else ("random",)
    result = {source: [] for source in sources}
    offsets = dict.fromkeys(sources, 0)
    reuse = None
    if args.simulator == "verilator":
        # Every case uses the same timed testbench and netlists. Simulations only replace stim.hex.
        source = sources[0]
        result[source].append(measure(args, 0, source))
        offsets[source] = 1
        reuse = args.work / f"{source}-0"
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        tasks = {source: [workers.submit(measure, args, case, source, reuse)
                          for case in range(offsets[source], args.cases)] for source in sources}
        for source, work in tasks.items():
            result[source].extend(task.result() for task in work)
    args.record.write_text(json.dumps(result, indent=2) + "\n")
