"""The command line as people and agents meet it: help, refusals that name the fix, strict JSON on stdout, exit codes,
and no files left behind. Refusals are checked in this process; streams, signals and pipes in a real one."""
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from vlsr import cli, cli_input, strict_json
from vlsr.cli import main

ROOT = Path(__file__).resolve().parents[1]
SMOL = str(ROOT / "data/models/smollm2_135m/config.json")
LLAMA70 = str(ROOT / "data/models/llama3_1_70b/config.json")
B200, A100 = "nvidia_b200", "nvidia_a100_sxm4_80gb"
FAST_CHIP = str(ROOT / "examples/chips/nw45_final_fast.yaml")
DESIGN = str(ROOT / "examples/design/hbm_decode.yaml")
COMMANDS = ("run", "roofline", "bundle", "rack", "sweep", "pareto", "calibrate", "design", "batch", "doctor", "cache", "compare", "circuit", "follow", "layer", "memory", "traffic", "ui", "mcp")
RUN = ("run", "--hw", B200, "--model", SMOL, "--phase", "decode", "--batch", "1", "--seq", "8")
BF16 = "weights=bf16,activations=bf16,kv_cache=bf16,compute=bf16"
# 141 GB of weights on an 80 GB GPU, refused before the simulation.
TOO_BIG = ("run", "--hw", A100, "--model", LLAMA70, "--phase", "decode", "--batch", "1", "--seq", "8", "--precision", BF16)
ENV = {**os.environ, "PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1"}
posix = pytest.mark.skipif(os.name != "posix", reason="signals and pipes")


@pytest.fixture(autouse=True)
def work(tmp_path, monkeypatch):
    """Every command starts in an empty directory, so that a stray file shows."""
    folder = tmp_path / "cwd"
    folder.mkdir()
    monkeypatch.chdir(folder)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("VLSR_DEBUG", raising=False)
    return folder


@pytest.fixture
def files(tmp_path):
    """Inputs that are wrong in the ways files usually are."""
    contents = {"syntax.yaml": b"a: [1, 2\nb: {", "empty.yaml": b"", "list.yaml": b"- 1\n", "text.yaml": b"hello",
                "binary.yaml": b"\xff\xfe\x00\x80", "syntax.json": b"{nope", "empty.json": b"{}", "list.json": b"[1]"}
    for name, content in contents.items():
        (tmp_path / name).write_bytes(content)
    return lambda name: str(tmp_path / name)


@pytest.fixture
def refuse(capsys, work):
    """Run a command that must be refused as invalid input: its message, after checking the streams, the exit code,
    the JSON form and the directory."""
    def call(*argv):
        try:
            code = main(list(argv))
        except SystemExit as stop:
            code = stop.code
        out, err = capsys.readouterr()
        assert (code, out) == (2, ""), (argv, out, err)
        assert "Traceback" not in err and "unexpected error" not in err
        assert err.strip().splitlines()[-1].startswith(f"vlsr {argv[0]}: error: "), err
        answer_code = main([*argv, "--json"])
        answer = strict(capsys.readouterr().out)
        assert (answer_code, answer["command"], answer["status"], answer["exit_code"]) == (2, argv[0], "error", 2)
        assert answer["error"]["message"] == answer["refusal_reason"]
        if argv[0] in ("batch", "ui", "mcp"):       # no --json of their own: refused all the same, in JSON
            return err
        assert answer["refusal_reason"] and answer["refusal_reason"] in err
        assert not list(work.iterdir())
        return answer["refusal_reason"]
    return call


def strict(text):
    """Parse RFC 8259 JSON: Python's NaN and Infinity extensions are refused."""
    def constant(name):
        raise AssertionError(f"{name} is not JSON")
    return json.loads(text, parse_constant=constant)


def vlsr(*argv, **options):
    return subprocess.run([sys.executable, "-m", "vlsr", *argv], env=ENV, capture_output=True, text=True, timeout=240,
                          **options)


# ---- help ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("argv", [(), *((command,) for command in COMMANDS), ("run", SMOL, FAST_CHIP)], ids=" ".join)
def test_help(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        main([*argv, "--help"])
    out, err = capsys.readouterr()
    assert stop.value.code == 0 and out.startswith("usage: vlsr") and not err
    if not argv:
        assert all(command in out for command in COMMANDS)


def test_every_option_is_explained():
    parser = cli.build_parser()
    commands = next(action for action in parser._actions if hasattr(action, "choices") and action.choices).choices
    assert set(commands) == set(COMMANDS)
    silent = [(name, action.dest) for name, command in commands.items() for action in command._actions
              if not action.help]
    assert not silent


def test_run_help_describes_both_forms_and_the_exit_codes(capsys):
    with pytest.raises(SystemExit):
        main(["run", "--help"])
    out = capsys.readouterr().out
    assert "vlsr run MODEL CHIP" in out and "3 physically infeasible" in out


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0 and capsys.readouterr().out.startswith("vlsr ")


# ---- a wrong command line --------------------------------------------------------------------------------------------
def test_unknown_command_suggests_one(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["rooflin"])
    out, err = capsys.readouterr()
    assert stop.value.code == 2 and not out and "did you mean roofline?" in err
    for argv in (["rooflin", "--json"], ["--json"]):
        assert main(argv) == 2
        assert strict(capsys.readouterr().out)["error"]["type"] == "UsageError"


@pytest.mark.parametrize("command", COMMANDS)
def test_unknown_option_is_refused_by_its_own_command(command, refuse):
    needed = {"run": RUN[1:], "roofline": (SMOL, B200), "rack": (SMOL, B200), "compare": (SMOL, B200, B200), "sweep": ("x.yaml",),
              "pareto": ("x.json",), "calibrate": ("--hw", B200, "--model", SMOL, "--trace", "t", "--map", "m"),
              "cache": ("info",), "layer": ("gqa",)}
    assert "--not-an-option" in refuse(command, *needed.get(command, ()), "--not-an-option")


@pytest.mark.parametrize("argv,message", [
    ((*RUN, "--sql", "8"), "did you mean --seq?"),
    ((*RUN, "--phase", "decoed"), "did you mean decode?"),
    ((*RUN, "--batch", "-1"), "positive integer"),
    ((*RUN, "--seq", "0"), "positive integer"),
    ((*RUN, "--top", "-4"), "0 or a positive integer"),
    ((*RUN, "--precision", "weights=bf17"), "did you mean bf16?"),
    ((*RUN, "--precision", "wieghts=bf16"), "did you mean weights?"),
    ((*RUN, "--precision", "bf16"), "key=value"),
    ((*RUN, "--mapper", "analytik"), "did you mean analytic?"),
    ((*RUN, "--mapper-option", "reuse_trafic=1"), "did you mean reuse_traffic?"),
    ((*RUN, "--verify-mapper", "analytic", "-2"), "positive integer"),
    ((*RUN, "--fmt-fallback", "bf17=fp16"), "did you mean bf16?"),
    ((*RUN, "--build", "a=[1"), "not a YAML value"),
    ((*RUN, "--optimizer", "adamw"), "training phase"),
    ((*RUN, "--set", "nonsense"), "key=value"),
    ((*RUN, "--set", "memory.hbm.bandwith=2TB/s"), "did you mean bandwidth_bytes_per_s?"),
    ((*RUN, "--set", "system.chips=-3"), "positive integer"),
    (("run", SMOL), "MODEL and CHIP first"),
    (("run", SMOL, FAST_CHIP, "--batch", "-1"), "positive integer"),
    (("roofline", SMOL, B200, "--ctx", "nan"), "positive integer"),
    (("roofline", SMOL, B200, "--precision", "weights=bf17"), "did you mean bf16?"),
    (("rack", SMOL, B200, "--gpus", "-1"), "positive integer"),
    (("rack", SMOL, B200, "--gpus", ""), "positive integer"),
    (("rack", "--gpus", "8", SMOL, "b200"), "did you mean nvidia_b200?"),
    (("rack", SMOL, B200, "--port-fraction", "nan"), "above 0 and at most 1"),
    (("rack", SMOL, B200, "--phase", "decoed"), "did you mean decode?"),
    (("rack", SMOL, B200, "--precision", "weights=bf17"), "did you mean bf16?"),
    (("design",), "--list"),
    (("design", ""), "empty"),
    (("design", "--show", "b200"), "did you mean nvidia_b200?"),
    (("pareto", "x.json", "--objectives", "tokens_per_w"), "did you mean tokens_per_"),
    (("pareto", "x.json", "--max", "power_w=nan"), "expected a number"),
    (("ui", "--port", "70000"), "between 1 and 65535"),
    (("batch", "--timeout", "-1"), "positive number of seconds"),
], ids=lambda value: " ".join(value[-2:])[-40:] if isinstance(value, tuple) else None)
def test_a_mistyped_value_names_the_fix(argv, message, refuse):
    assert message in refuse(*argv)


# ---- a wrong name ----------------------------------------------------------------------------------------------------
CHIP_COMMANDS = {"run": lambda chip: (*RUN[:2], chip, *RUN[3:]), "roofline": lambda chip: ("roofline", SMOL, chip),
                 "rack": lambda chip: ("rack", SMOL, chip),
                 "calibrate": lambda chip: ("calibrate", "--hw", chip, "--model", SMOL, "--trace", "t", "--map", "m")}
MODEL_COMMANDS = {"run": lambda model: (*RUN[:4], model, *RUN[5:]), "roofline": lambda model: ("roofline", model, B200),
                  "rack": lambda model: ("rack", model, B200), "first answer": lambda model: ("run", model, FAST_CHIP)}


@pytest.mark.parametrize("command", CHIP_COMMANDS)
@pytest.mark.parametrize("typed,meant", [("b200", "nvidia_b200"), ("b200_class", "nvidia_b200"),
                                         ("h100", "nvidia_h100_sxm"), ("nvida_b200", "nvidia_b200")])
def test_a_mistyped_chip_suggests_the_preset(command, typed, meant, refuse):
    assert f"did you mean {meant}" in refuse(*CHIP_COMMANDS[command](typed))


@pytest.mark.parametrize("command", MODEL_COMMANDS)
@pytest.mark.parametrize("typed,meant", [("qwen3", "qwen3_8b"), ("smollm2", "smollm2_135m"), ("mixtrl_8x7b", "mixtral_8x7b")])
def test_a_mistyped_model_suggests_a_bundled_one(command, typed, meant, refuse):
    assert f"did you mean {meant}" in refuse(*MODEL_COMMANDS[command](typed))


def test_a_command_that_reads_the_config_itself_refuses_a_hub_id_first(refuse, tmp_path):
    for argv in (("rack", "Qwen/Qwen3-8B", B200), ("roofline", "Qwen/Qwen3-8B", B200, "--chips", "8"),
                 ("run", "Qwen/Qwen3-8B", FAST_CHIP)):
        reason = refuse(*argv)
        assert "local config.json" in reason and "did you mean qwen3_8b" in reason
    folder = str(ROOT / "data/models/smollm2_135m")
    assert cli_input.check_local_model(folder, "vlsr rack") == SMOL


def test_what_is_suggested_is_accepted():
    assert cli_input.check_model("qwen3_8b") == str(ROOT / "data/models/qwen3_8b/config.json")
    assert cli_input.check_model("Qwen/Qwen3-8B") == "Qwen/Qwen3-8B"
    for name in cli_input.presets():
        cli_input.check_chip(name)
        cli_input.check_hardware(name)
    for path in cli_input.similar_chips("nw45_fnal.yaml"):
        cli_input.check_chip(path)
    assert cli_input.similar("zzzz", cli_input.presets()) == []


def test_an_input_of_another_command_names_that_command(refuse):
    assert "vlsr run --hw nvidia_b200" in refuse("run", SMOL, B200)
    assert "vlsr design" in refuse("run", SMOL, DESIGN)
    assert "vlsr design" in refuse("run", "--hw", DESIGN, *RUN[3:])
    assert "vlsr run MODEL" in refuse("run", "--hw", FAST_CHIP, *RUN[3:])
    assert "vlsr run MODEL" in refuse("design", FAST_CHIP)
    assert "hbm_decode.yaml" in refuse("design", "hbm_decoed.yaml")


# ---- a wrong file ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,message", [("syntax.yaml", ":2:2: expected"), ("empty.yaml", "expected a mapping"),
                                          ("list.yaml", "expected a mapping"), ("text.yaml", "expected a mapping"),
                                          ("binary.yaml", "utf-8")])
def test_a_broken_yaml_file_is_named(name, message, files, refuse):
    path = files(name)
    for argv in (*(make(path) for make in CHIP_COMMANDS.values()), ("run", SMOL, path), ("design", path),
                 ("sweep", path), ("pareto", path)):
        reason = refuse(*argv)
        assert name in reason and message in reason, argv


@pytest.mark.parametrize("name", ["syntax.json", "empty.json", "list.json"])
def test_a_broken_json_file_is_named(name, files, refuse):
    path = files(name)
    for argv in (*(make(path) for make in MODEL_COMMANDS.values()), ("pareto", path),
                 ("calibrate", "--hw", B200, *RUN[3:], "--trace", path, "--map", files("list.yaml"))):
        assert name in refuse(*argv), argv
    if name != "empty.json":        # an empty store is a store
        assert name in refuse("rack", SMOL, B200, "--gpus", "1", "--cache", path)


def test_a_missing_file_or_a_directory_is_named(tmp_path, refuse):
    for command in ("design", "sweep", "pareto"):
        assert "missing.yaml: No such file" in refuse(command, "missing.yaml")
        assert str(tmp_path) in refuse(command, str(tmp_path))
    assert main(["batch", "--input", "missing.jsonl"]) == 2
    for argv in (("run", "--hw", str(tmp_path), *RUN[3:]), ("roofline", SMOL, str(tmp_path))):
        assert "directory" in refuse(*argv)


def test_a_kernel_map_is_checked(tmp_path):
    from vlsr.calibrate import load_mapping
    assert load_mapping({"L.*": "gemm"}) == [("L.*", "gemm")]
    for wrong in ([1], {}, {"(": "x"}):
        with pytest.raises(ValueError, match="kernel map"):
            load_mapping(wrong)


# ---- JSON and exit codes ---------------------------------------------------------------------------------------------
def test_json_text_is_strict():
    import numpy as np
    value = {"a": float("nan"), "b": [float("inf"), -float("inf"), 1.5], "c": np.float32("nan"), "d": np.int64(3),
             "e": (np.float64(2.5),)}
    assert strict(strict_json.dumps(value)) == {"a": None, "b": [None, None, 1.5], "c": None, "d": 3, "e": [2.5]}


@pytest.mark.parametrize("argv", [
    (*RUN, "--no-json"), ("roofline", "smollm2_135m", B200, "--ctx", "8"),
    ("rack", SMOL, B200, "--gpus", "1,3", "--context", "8"), ("design", DESIGN, "--inspect"), ("design", "--list"),
    ("doctor",)], ids=lambda argv: " ".join(argv[:1] + argv[-1:]))
def test_json_is_all_of_stdout(argv, work):
    done = vlsr(*argv, "--json", cwd=work)
    answer = strict(done.stdout)
    assert (done.returncode, answer["command"], answer["exit_code"], answer["status"]) == (0, argv[0], 0, "ok")
    assert answer["refusal_reason"] is None and "Traceback" not in done.stderr
    assert not list(work.iterdir())


def test_infeasible_is_3_with_and_without_json(capsys, work):
    for argv in (TOO_BIG, ("roofline", LLAMA70, A100, "--ctx", "8", "--precision", BF16),
                 ("rack", LLAMA70, A100, "--gpus", "1", "--context", "8", "--precision", BF16)):
        assert main(list(argv)) == 3, argv
        assert "Traceback" not in (err := capsys.readouterr().err) and f"vlsr {argv[0]}: " in err
        assert main([*argv, "--json"]) == 3
        answer = strict(capsys.readouterr().out)
        assert (answer["status"], answer["exit_code"]) == ("infeasible", 3) and answer["refusal_reason"]
    assert not list(work.iterdir())     # not even the default file of vlsr run: nothing was evaluated


def test_sweep_and_pareto_json(tmp_path, capsys, work):
    experiment = tmp_path / "tiny.yaml"
    experiment.write_text(yaml.safe_dump({"name": "tiny", "hardware": ["fabric_hbm"], "models": [SMOL], "options": {
        "mapper": "analytic"}, "scenarios": [{"phase": "decode", "batch": 1, "seq_len": 8}]}))
    assert main(["sweep", str(experiment), "--json"]) == 0
    answer = strict(capsys.readouterr().out)
    assert answer["kind"] == "vlsr.sweep/1" and len(answer["records"]) == 1 and not list(work.iterdir())
    stored = tmp_path / "stored.json"
    stored.write_text(json.dumps(answer))
    assert main(["pareto", str(stored), "--json"]) == 0
    assert len(strict(capsys.readouterr().out)["front"]) == 1
    assert main(["pareto", str(stored), "--max", "tokens_per_s=0"]) == 3        # no point is left to rank
    assert "no candidate" in capsys.readouterr().err
    assert main(["pareto", str(stored), "--max", "tokens_per_s=0", "--json"]) == 3
    assert strict(capsys.readouterr().out)["status"] == "infeasible" and not list(work.iterdir())


def test_no_json_leaves_no_file_and_json_out_still_writes(tmp_path, capsys, work, monkeypatch):
    out = tmp_path / "out.json"
    assert main([*RUN, "--no-json", "--json-out", str(out)]) == 0
    assert strict(out.read_text())["kind"] == "vlsr.run/1" and not list(work.iterdir())

    import vlsr.firstanswer as firstanswer
    seen = []

    def run_cli(model, chip, batches, contexts, out, exact, anchors, no_run, announce=True):
        seen.append((out, announce))
        return _card(out)

    def _card(out):
        Path(out).mkdir(parents=True)
        (Path(out) / "card.json").write_text(json.dumps({"points": []}))
        return 0
    monkeypatch.setattr(firstanswer, "run_cli", run_cli)
    assert main(["run", SMOL, FAST_CHIP, "--no-json"]) == main(["run", "--no-json", SMOL, FAST_CHIP]) == 0
    assert [announce for _, announce in seen] == [False, False]
    assert not list(work.iterdir()) and not any(Path(out).exists() for out, _ in seen)


def test_a_bug_is_one_line_and_exit_1(monkeypatch, capsys):
    import vlsr.design as design
    monkeypatch.setattr(design, "evaluate_config", lambda *a, **k: 1 / 0)
    assert main(["design", DESIGN]) == 1
    err = capsys.readouterr().err
    assert "vlsr design: unexpected error: ZeroDivisionError" in err and "Traceback" not in err
    assert main(["design", DESIGN, "--json"]) == 1
    assert strict(capsys.readouterr().out)["error"]["type"] == "ZeroDivisionError"
    monkeypatch.setenv("VLSR_DEBUG", "1")
    assert main(["design", DESIGN]) == 1 and "Traceback" in capsys.readouterr().err


def test_a_failed_doctor_check_is_typed(monkeypatch, capsys):
    from vlsr import doctor
    monkeypatch.setattr(doctor, "run_checks", lambda: [doctor.Check("Core", doctor.FAIL, "broken")])
    assert main(["doctor", "--json"]) == 1
    answer = strict(capsys.readouterr().out)
    assert (answer["ok"], answer["status"], answer["refusal_reason"]) == (False, "error", "Core: broken")


# ---- the report ------------------------------------------------------------------------------------------------------
def test_wide_roofline_columns_stay_apart(capsys):
    assert main(["roofline", SMOL, "cerebras_wse3", "--ctx", "8"]) == 0
    out = capsys.readouterr().out
    assert next(line for line in out.splitlines() if " sram " in line).split()[3] == "21000.00" and "-0.00" not in out


# ---- batch, streams and signals --------------------------------------------------------------------------------------
def test_batch_empty_input_is_said(work):
    for text in ("", "\n\n"):
        done = vlsr("batch", input=text, cwd=work)
        assert (done.returncode, done.stdout) == (0, "") and "no requests" in done.stderr


def test_batch_refuses_bad_lines_alone(tmp_path, work):
    requests = tmp_path / "requests.jsonl"
    requests.write_bytes(b"\n".join([b"\xff\xfe", b"[" * 100_000, b'{"model": "qwen3", "chip": "nvidia_b200"}',
                                     b'{"model": 5, "chip": "nvidia_b200"}',
                                     json.dumps({"model": SMOL, "chip": "b200"}).encode(), b'{"config": "nope.yaml"}']))
    done = vlsr("batch", "--input", str(requests), "--workers", "1", cwd=work)
    answers = sorted(map(strict, done.stdout.splitlines()), key=lambda answer: answer["index"])
    assert done.returncode == 2 and [answer["exit_code"] for answer in answers] == [2] * 6
    for answer, reason in zip(answers, ("utf-8", "not a JSON request", "did you mean qwen3_8b", "model must be a string",
                                        "did you mean nvidia_b200", "No such file")):
        assert reason in answer["refusal_reason"]
    assert "Traceback" not in done.stderr and not list(work.iterdir())


@posix
def test_a_closed_pipe_is_quiet(work):
    shown = subprocess.Popen([sys.executable, "-m", "vlsr", "design", "--catalog"], env=ENV, cwd=work,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    shown.stdout.readline()
    shown.stdout.close()
    assert shown.stderr.read() == "" and shown.wait(timeout=60) == 1


@posix
def test_an_interrupt_is_one_line(tmp_path, work):
    waiting = tmp_path / "waiting.yaml"
    os.mkfifo(waiting)          # a design that never finishes loading
    # A shell's background job ignores SIGINT, and so would a command started by tests that run in one.
    running = subprocess.Popen([sys.executable, "-m", "vlsr", "design", str(waiting)], env=ENV, cwd=work, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    writer = None
    deadline = time.monotonic() + 60
    while writer is None and time.monotonic() < deadline:
        try:
            writer = os.open(waiting, os.O_WRONLY | os.O_NONBLOCK)      # succeeds once the command is reading
        except OSError:
            time.sleep(0.05)
    running.send_signal(signal.SIGINT)
    out, err = running.communicate(timeout=60)
    os.close(writer)
    assert (running.returncode, out, err) == (130, "", "vlsr design: interrupted\n")


def test_ui_refuses_a_port_in_use(capsys):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        assert main(["ui", "--no-browser", "--port", str(port)]) == 2
    assert f"port {port}" in capsys.readouterr().err
