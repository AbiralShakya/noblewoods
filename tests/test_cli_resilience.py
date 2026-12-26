"""The command line under scripts and parallel agents: atomic stores, one JSON object on stdout with typed exit codes,
no files left behind, and `vlsr batch` with its warm workers, timeouts and signals."""
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
import yaml

from vlsr import cli, rack
from vlsr.cli import main

ROOT = Path(__file__).resolve().parents[1]
SMOL = str(ROOT / "data/models/smollm2_135m/config.json")
LLAMA70 = str(ROOT / "data/models/llama3_1_70b/config.json")
B200, A100 = "nvidia_b200", "nvidia_a100_sxm4_80gb"
FAST_CHIP = str(ROOT / "examples/chips/nw45_final_fast.yaml")
BF16 = dict.fromkeys(("weights", "activations", "kv_cache", "compute"), "bf16")
# 141 GB of weights on an 80 GB GPU: refused by the residency planner in under a second.
TOO_BIG = {"model": LLAMA70, "chip": A100, "context": 256, "precision": BF16}
ENV = {**os.environ, "PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1"}
posix = pytest.mark.skipif(os.name != "posix", reason="process groups and FIFOs")


@pytest.fixture(autouse=True)
def empty_directory(tmp_path, monkeypatch):
    """Every command starts in an empty directory, so that a stray file shows."""
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv("VLSR_NO_CACHE", raising=False)
    return work


@pytest.fixture
def ask(capsys):
    """Run a command with --json: its exit code and the object on stdout, which must be all of stdout."""
    def run(*argv):
        code = main([*argv, "--json"])
        answer = json.loads(capsys.readouterr().out)
        assert (answer["command"], answer["exit_code"]) == (argv[0], code)
        assert (answer["refusal_reason"] is None) == (code == 0)
        return code, answer
    return run


@pytest.fixture
def big_design(tmp_path):
    path = tmp_path / "big.yaml"
    path.write_text(yaml.safe_dump({"hardware": {"extends": A100}, "workload": {
        "model": LLAMA70, "phase": "decode", "batch": 1, "context": 256, "precision": BF16}}))
    return str(path)


@pytest.fixture
def one_chip(monkeypatch):
    """The simulator behind vlsr rack replaced by a fixed step; counts its runs."""
    runs = []

    def simulate(model, chip, point):
        runs.append(point)
        return {"chip": "toy", "feasible": True, "infeasible": None, "phase": point["phase"], "step_s": 1e-2,
                "tokens_per_step": point["batch"], "energy_j_per_step": 1.0, "static_w": 10.0, "power_w": 100.0,
                "activation_format": "bf16"}
    monkeypatch.setattr(rack, "_serving_baseline", simulate)
    return runs


# ---- stores --------------------------------------------------------------------------------------------------------
WRITER = textwrap.dedent("""
    import sys
    from pathlib import Path
    from vlsr import rack
    who, cache, model = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    rack._serving_baseline = lambda model, chip, point: {"step_s": point["context"], "padding": "x" * 20000}
    print("ready", flush=True)
    sys.stdin.readline()
    for turn in range(6):
        rack.chip_baseline(model, "toy", batch=1, context=who * 100 + turn, phase="decode", cache=cache)
""")


@posix
def test_sixteen_processes_share_one_store_without_losing_an_entry(tmp_path):
    cache = tmp_path / "shared" / "cache.json"
    writers = [subprocess.Popen([sys.executable, "-c", WRITER, str(who), str(cache), SMOL], env=ENV, text=True,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE) for who in range(1, 17)]
    for writer in writers:
        assert writer.stdout.readline() == "ready\n"
    for writer in writers:
        writer.stdin.write("go\n")
        writer.stdin.flush()
    reads = 0
    while any(writer.poll() is None for writer in writers):
        if cache.exists():
            json.loads(cache.read_text())       # never a part of a file
            reads += 1
    for writer in writers:
        writer.communicate()
    assert [writer.returncode for writer in writers] == [0] * 16 and reads
    steps = sorted(row["step_s"] for row in json.loads(cache.read_text()).values())
    assert steps == sorted(who * 100 + turn for who in range(1, 17) for turn in range(6))
    assert [path.name for path in cache.parent.iterdir()] == ["cache.json"]     # no temporary or lock file


def test_a_failed_write_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "store.json"
    path.write_text("old")

    def full(source, target):
        raise OSError("no space left")
    with monkeypatch.context() as failing:
        failing.setattr(rack.os, "replace", full)
        with pytest.raises(OSError, match="no space"):
            rack.write_atomic(path, "new")
    assert path.read_text() == "old" and sorted(os.listdir(tmp_path)) == ["cwd", "store.json"]


@posix
def test_atomic_writes_follow_links_and_reach_devices(tmp_path, capfd):
    target, link = tmp_path / "target.json", tmp_path / "link.json"
    link.symlink_to(target)
    for text in ("first", "second"):
        rack.write_atomic(link, text)
        assert link.is_symlink() and target.read_text() == text
    plain = tmp_path / "plain"
    plain.write_text("")
    assert target.stat().st_mode == plain.stat().st_mode        # the umask's permissions, not a private temp file's
    rack.write_atomic(Path("/dev/stdout"), "to the terminal")
    assert capfd.readouterr().out == "to the terminal"


ANCHOR_WRITER = textwrap.dedent("""
    import sys
    from pathlib import Path
    from vlsr import firstanswer
    from vlsr.chipspec import cache, runner
    who, anchor, model = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    runner.residency_fits = lambda *a: (False, who * 400000)
    print("ready", flush=True)
    sys.stdin.readline()
    for turn in range(40):
        cache.save(anchor, {"who": who * 400000, "ops": [{"op": who, "t": i} for i in range(4000)]})
        residency = cache.path("spec", model, "decode", 1, 256).with_name("residency_b1_n256.json")
        residency.unlink(missing_ok=True)
        try:
            firstanswer._fits_cached(None, model, 1, 256, "spec")
        except FileNotFoundError:       # another writer's unlink between the check and the read
            pass
""")


@posix
def test_anchor_cache_is_never_read_half_written(tmp_path):
    from vlsr.chipspec import cache

    base = tmp_path / "anchors"
    anchor = base / "spec" / "model" / "decode_b1_n256.json"
    residency = cache.path("spec", SMOL, "decode", 1, 256, base).with_name("residency_b1_n256.json")
    writers = [subprocess.Popen([sys.executable, "-c", ANCHOR_WRITER, str(who), str(anchor), SMOL], text=True,
                                env={**ENV, "VLSR_CACHE": str(base)}, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
               for who in range(1, 7)]
    for writer in writers:
        assert writer.stdout.readline() == "ready\n"
    for writer in writers:
        writer.stdin.write("go\n")
        writer.stdin.flush()
    reads = 0
    while any(writer.poll() is None for writer in writers):
        row = cache.load(anchor, with_ops=True)
        if row is not None:
            assert len(row["who"]) == 400000 and len(row["ops"]) == 4000      # a row is never without its ledger
            reads += 1
        try:
            assert len(json.loads(residency.read_text())["why"]) == 400000
        except FileNotFoundError:
            pass
    for writer in writers:
        writer.communicate()
    assert [writer.returncode for writer in writers] == [0] * 6 and reads
    assert sorted(path.name for path in anchor.parent.iterdir()) == ["decode_b1_n256.json", "decode_b1_n256.ops.json.gz"]
    assert [path.name for path in residency.parent.iterdir()] == [residency.name]


def test_a_failed_anchor_write_keeps_the_old_row(tmp_path, monkeypatch):
    from vlsr.chipspec import cache

    path = tmp_path / "anchors" / "row.json"
    row = {"step": 1, "ops": [{"op": "matmul"}]}
    cache.save(path, row)
    assert row == {"step": 1, "ops": [{"op": "matmul"}]} == cache.load(path, with_ops=True)
    assert cache.load(path) == {"step": 1}

    def full(source, target):
        raise OSError("no space left")
    with monkeypatch.context() as failing:
        failing.setattr(cache.os, "replace", full)
        with pytest.raises(OSError, match="no space"):
            cache.save(path, {"step": 2, "ops": []})
    assert cache.load(path, with_ops=True) == row
    assert sorted(os.listdir(path.parent)) == ["row.json", "row.ops.json.gz"]


@pytest.mark.parametrize("off", ["flag", "variable"])
def test_rack_no_cache_neither_reads_nor_writes(off, one_chip, tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cache.json"
    args = ["rack", SMOL, B200, "--gpus", "1", "--cache", str(cache)]
    if off == "variable":
        monkeypatch.setenv("VLSR_NO_CACHE", "1")
    without = [*args, *(["--no-cache"] if off == "flag" else [])]
    assert main(without) == 0 and not cache.exists()
    monkeypatch.setenv("VLSR_NO_CACHE", "0")        # zero is off, as unset
    assert main(args) == main(args) == 0 and len(one_chip) == 2
    stored = cache.read_bytes()
    if off == "variable":
        monkeypatch.setenv("VLSR_NO_CACHE", "1")
    assert main(without) == 0 and len(one_chip) == 3 and cache.read_bytes() == stored


# ---- --json --------------------------------------------------------------------------------------------------------
def test_rack_json(ask, one_chip, tmp_path, empty_directory):
    code, answer = ask("rack", SMOL, B200, "--gpus", "1,8")
    assert (code, answer["status"], [row["gpus"] for row in answer["rows"]]) == (0, "ok", [1, 8])
    assert not list(empty_directory.iterdir())
    out = tmp_path / "rows.json"
    code, answer = ask("rack", SMOL, B200, "--gpus", "1,8", "--json-out", str(out))
    assert json.loads(out.read_text()) == answer["rows"]
    code, answer = ask("rack", SMOL, B200, "--gpus", "9,10")        # one domain holds eight
    assert (code, answer["status"]) == (3, "infeasible") and "topology does not hold N" in answer["refusal_reason"]
    code, answer = ask("rack", SMOL, B200, "--gpus", "0")
    assert (code, answer["status"]) == (2, "error") and "positive integer" in answer["refusal_reason"]


def test_roofline_json_keeps_its_report_and_types_its_refusals(ask, empty_directory, monkeypatch):
    import vlsr.roofline as roofline
    report = {"schema_version": 1, "summary": {"step_time_s": 1.0, "energy_gap_j": float("nan")}}
    with monkeypatch.context() as stub:
        stub.setattr(roofline, "roofline_report", lambda *a, **k: print("library noise") or report)
        code, answer = ask("roofline", SMOL, B200)
    assert code == 0 and answer["summary"] == {"step_time_s": 1.0, "energy_gap_j": None}
    precision = ",".join(f"{key}={value}" for key, value in BF16.items())
    code, answer = ask("roofline", LLAMA70, A100, "--ctx", "256", "--precision", precision)
    assert (code, answer["status"], answer["error"]["type"]) == (3, "infeasible", "CapacityError")
    code, answer = ask("roofline", SMOL, "no_such_chip")
    assert (code, answer["status"]) == (2, "error") and "no_such_chip" in answer["refusal_reason"]
    assert not list(empty_directory.iterdir())


def test_run_json_writes_only_where_it_is_told(ask, tmp_path, empty_directory, capsys):
    from test_evaluate_helpers import tiny_decoder, without_gathers
    from vlsr.run import save_workload
    table, indexed = tmp_path / "tiny.json", tmp_path / "indexed.json"
    save_workload(without_gathers(tiny_decoder(layers=1)), table)
    save_workload(tiny_decoder(layers=1), indexed)
    args = ("run", "--hw", "nvidia_h100_sxm", "--model", str(table), "--mapper", "analytic")
    stated = ("--set", "memory.hbm.staging_buffer_bytes.l2=4KiB")
    code, answer = ask(*args, *stated)
    assert (code, answer["status"], answer["kind"]) == (0, "ok", "vlsr.run/1")
    assert answer["results"][0]["report"]["tokens_per_s"] > 0
    assert not list(empty_directory.iterdir())
    out = tmp_path / "out.json"
    assert ask(*args, *stated, "--json-out", str(out))[1]["results"] == json.loads(out.read_text())["results"]
    # An input the preset does not publish is priced at the slow end of its range, and the answer names it.
    code, answer = ask(*(str(indexed) if arg == str(table) else arg for arg in args))
    assert (code, answer["status"]) == (0, "ok")
    assert any("indexed_consumer_intake is not published: priced at" in line for line in answer["results"][0]["report"]["warnings"])
    # Without --json the default file is written as before.
    assert main([*args, *stated]) == 0 and "wrote results/run_" in capsys.readouterr().out
    assert len(list(empty_directory.glob("results/run_*.json"))) == 1


def test_run_json_reports_an_infeasible_scenario(ask):
    precision = ",".join(f"{key}={value}" for key, value in BF16.items())
    code, answer = ask("run", "--hw", A100, "--model", LLAMA70, "--phase", "decode", "--batch", "1", "--seq", "256",
                       "--precision", precision)
    assert (code, answer["status"]) == (3, "infeasible") and "fits in no memory level" in answer["refusal_reason"]
    assert answer["results"][0]["error"] == answer["refusal_reason"]


def test_design_json(ask, big_design, tmp_path, empty_directory, monkeypatch, capsys):
    import vlsr.design as design
    out = tmp_path / "out.json"
    code, answer = ask("design", big_design, "--json-out", str(out))
    assert (code, answer["status"]) == (3, "infeasible") and "fits in no memory level" in answer["refusal_reason"]
    assert main(["design", big_design]) == 2        # the text command keeps its exit code
    capsys.readouterr()
    rejected = {"kind": "inference", "results": {"feasible": False}, "constraints": {
        "infeasibility_reasons": ["power 900 W exceeds 700 W"]}, "option_overrides": {}}
    unverified = {"kind": "partial", "results": {"feasible": None}, "constraints": {}, "option_overrides": {}}
    for result, expected in ((rejected, (3, "infeasible", "power 900 W exceeds 700 W")),
                             (unverified, (0, "unverified", None))):
        with monkeypatch.context() as stub:
            stub.setattr(design, "evaluate_config", lambda *a, **k: result)
            code, answer = ask("design", big_design, "--json-out", str(out))
        assert (code, answer["status"], answer["refusal_reason"]) == expected
        assert json.loads(out.read_text())["results"] == answer["results"] == result["results"]
    assert ask("design", "--list")[1]["reference_systems"]
    assert isinstance(yaml.safe_load(ask("design", "--show", "fabric_direct_dram")[1]["yaml"]), dict)
    for argv in ((), ("missing.yaml",), ("--no-such-option",)):
        code, answer = ask("design", *argv)
        assert (code, answer["status"]) == (2, "error") and answer["error"]["message"] == answer["refusal_reason"]
    assert not list(empty_directory.iterdir())


def test_an_unexpected_failure_is_still_one_json_object(ask, big_design, monkeypatch):
    import vlsr.design as design
    monkeypatch.setattr(design, "evaluate_config", lambda *a, **k: 1 / 0)
    code, answer = ask("design", big_design)
    assert (code, answer["status"], answer["error"]["type"]) == (1, "error", "ZeroDivisionError")


def test_refused_command_lines_exit_2(capsys):
    for argv in (["run", "--hw", B200, "--model", SMOL, "--batch", "1"],
                 ["run", "--hw", B200, "--model", SMOL, "--phase", "decode", "--batch", "1", "--seq", "8",
                  "--pin", "nothing"]):
        with pytest.raises(SystemExit) as stop:
            main(argv)
        assert stop.value.code == 2 and str(stop.value) in capsys.readouterr().err


@pytest.mark.parametrize("order", ["last", "first"])
def test_first_answer_json_and_no_cache(order, monkeypatch, tmp_path, empty_directory, capsys):
    import vlsr.firstanswer as firstanswer
    from vlsr.chipspec import cache
    shared, seen = tmp_path / "anchors", []
    monkeypatch.setenv("VLSR_CACHE", str(shared))
    points = [{"batch": 1, "context": 8, "infeasible": None}, {"batch": 2, "context": 8, "infeasible": "does not fit"}]

    def run_cli(model, chip, batches, contexts, out, exact, anchors, no_run):
        seen.append(cache.root())
        print("a text card")
        Path(out).mkdir(parents=True)
        (Path(out) / "card.json").write_text(json.dumps({"chip": "toy", "points": points}))
        return 0
    monkeypatch.setattr(firstanswer, "run_cli", run_cli)

    def answer(*extra):
        flags = ["--json", *extra]
        code = main(["run", *flags, SMOL, FAST_CHIP] if order == "first" else ["run", SMOL, FAST_CHIP, *flags])
        return code, json.loads(capsys.readouterr().out)
    code, card = answer()
    assert (code, card["status"], card["points"], seen) == (0, "ok", points, [shared])
    assert answer("--no-cache")[0] == 0 and seen[1] != shared and not seen[1].exists()
    assert os.environ["VLSR_CACHE"] == str(shared)
    del points[0]
    assert (answer()[0], answer()[1]["refusal_reason"]) == (3, "does not fit")
    code, card = answer("--no-cache", "--no-run") if order == "last" else (2, {"refusal_reason": "--no-run"})
    assert code == 2 and "--no-run" in card["refusal_reason"]
    assert not list(empty_directory.iterdir())


# ---- vlsr batch ----------------------------------------------------------------------------------------------------
def start_batch(*args, **kwargs):
    return subprocess.Popen([sys.executable, "-m", "vlsr.cli", "batch", *args], env=ENV, text=True,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs)


def send(batch, *requests):
    for request in requests:
        batch.stdin.write((request if isinstance(request, str) else json.dumps(request)) + "\n")
    batch.stdin.flush()


def children(pid):
    rows = subprocess.run(["ps", "-axwwo", "pid=,ppid=,command="], capture_output=True, text=True, check=True).stdout
    return [int(row.split()[0]) for row in rows.splitlines()
            if row.split()[1] == str(pid) and "spawn_main" in row]


def gone(pids, within=10.0):
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        alive = []
        for pid in pids:
            try:
                os.kill(pid, 0)
                alive.append(pid)
            except ProcessLookupError:
                pass
        if not alive:
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def stuck(tmp_path):
    """A design that never finishes loading: a FIFO nobody writes to."""
    path = tmp_path / "stuck.yaml"
    os.mkfifo(path)
    return {"id": "stuck", "config": str(path)}


def test_batch_answers_every_line_and_types_each(tmp_path, big_design, empty_directory):
    requests = tmp_path / "requests.jsonl"
    requests.write_text("\n".join([json.dumps({"id": "point", **TOO_BIG}), "not json", "", "[1]",
                                   json.dumps({"id": {"n": 1}, "config": big_design}),
                                   json.dumps({"id": "typo", "config": big_design, "bogus": 1}),
                                   json.dumps({"model": SMOL})]))
    batch = start_batch("--input", str(requests), "--workers", "2")
    out, err = batch.communicate(timeout=120)
    answers = sorted(map(json.loads, out.splitlines()), key=lambda answer: answer["index"])
    assert [(a["index"], a["id"], a["status"], a["exit_code"]) for a in answers] == [
        (0, "point", "infeasible", 3), (1, None, "error", 2), (2, None, "error", 2), (3, {"n": 1}, "infeasible", 3),
        (4, "typo", "error", 2), (5, None, "error", 2)], err
    assert "bogus" in answers[4]["refusal_reason"] and "missing chip" in answers[5]["refusal_reason"]
    assert answers[0]["result"]["feasible"] is False and batch.returncode == 2
    assert not list(empty_directory.iterdir())


@posix
def test_batch_streams_from_a_warm_worker_and_stops_a_slow_one(stuck):
    batch = start_batch("--workers", "4", "--timeout", "10")     # a slow core needs a few seconds to answer the others
    send(batch, {"id": 1, **TOO_BIG})
    assert json.loads(batch.stdout.readline())["id"] == 1       # answered while the pipe is still open
    worker = children(batch.pid)
    send(batch, {"id": 2, **TOO_BIG})
    assert json.loads(batch.stdout.readline())["id"] == 2
    assert children(batch.pid) == worker and len(worker) == 1   # the same process, though four are allowed
    send(batch, stuck)
    late = json.loads(batch.stdout.readline())
    assert (late["id"], late["status"], late["exit_code"]) == ("stuck", "timeout", 1) and gone(worker)
    send(batch, {"id": 3, **TOO_BIG})
    assert json.loads(batch.stdout.readline())["id"] == 3
    out, err = batch.communicate(timeout=60)
    assert (out, batch.returncode) == ("", 2), err


@posix
def test_batch_reports_a_worker_that_dies_and_goes_on(stuck):
    batch = start_batch("--workers", "1")
    send(batch, stuck, {"id": "next", **TOO_BIG})
    while not (worker := children(batch.pid)) or os.getpgid(worker[0]) != worker[0]:
        time.sleep(0.05)
    time.sleep(1)
    os.kill(worker[0], signal.SIGKILL)
    out, err = batch.communicate(timeout=60)
    first, second = map(json.loads, out.splitlines())
    assert (first["id"], first["status"]) == ("stuck", "crashed") and "-9" in first["refusal_reason"], err
    assert (second["id"], second["status"], batch.returncode) == ("next", "infeasible", 2)


@posix
@pytest.mark.parametrize("name,code", [("SIGTERM", 143), ("SIGINT", 130), ("SIGKILL", -9)])
def test_a_signal_ends_batch_and_its_workers(name, code, stuck):
    batch = start_batch("--workers", "2")
    send(batch, stuck, {"id": "done", **TOO_BIG})
    assert json.loads(batch.stdout.readline())["id"] == "done"
    workers = children(batch.pid)       # one stuck, one idle, and the pipe is still open
    assert len(workers) == 2
    batch.send_signal(getattr(signal, name))
    assert batch.wait(timeout=20) == code
    assert gone(workers)
    batch.stdin.close()
    assert "Traceback" not in batch.stderr.read() and batch.stdout.read() == ""


@posix
def test_batch_stops_when_its_reader_goes_away(stuck):
    batch = start_batch("--workers", "2")
    send(batch, stuck, {"id": 1, **TOO_BIG})
    batch.stdout.readline()
    workers = children(batch.pid)
    batch.stdout.close()
    send(batch, "not json")
    assert batch.wait(timeout=20) == 1 and gone(workers)
    assert "Traceback" not in batch.stderr.read()


def test_batch_options(capsys):
    for argv in (["--timeout", "0"], ["--timeout", "nan"], ["--workers", "0"]):
        with pytest.raises(SystemExit) as stop:
            main(["batch", *argv])
        assert stop.value.code == 2
    assert main(["batch", "--input", "missing.jsonl"]) == 2 and "missing.jsonl" in capsys.readouterr().err


def test_refusals_tell_physics_from_input():
    from vlsr.mappers.base import CapacityError, EvaluationError
    assert cli._infeasible(CapacityError("too large"))
    assert cli._infeasible("CapacityError: too large") and cli._infeasible("power 900 W exceeds 700 W")
    assert cli._infeasible(ValueError("roofline: x is infeasible at this point: power 900 W exceeds 700 W"))
    assert not cli._infeasible("ValueError: unknown field") and not cli._infeasible(EvaluationError("unknown field"))
    assert not cli._infeasible(ValueError("roofline: x is infeasible at this point: ValueError: unknown field"))
