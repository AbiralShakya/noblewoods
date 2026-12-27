"""``vlsr traffic``: the server against queues whose waiting time is known, and the ledger of every wait."""
import random
from math import log

import pytest

from vlsr import traffic as t


class Reading:
    """A server that only reads prompts, at one second a thousand tokens."""

    decode = staticmethod(lambda batch, context: (1e9, 0.0))
    read = staticmethod(lambda generating, pieces: [((b - a) / 1000, 0.0) for a, b in pieces])


ONE = t.Server(slots=1, tokens=10**9)


def queue(load, n, exponential, seed=1):
    """Mean time in the queue and in the system, one request at a time, in service times."""
    r = random.Random(seed)
    clock, arrive, prompt = 0.0, [], []
    for _ in range(n):
        clock += r.expovariate(load)
        arrive.append(clock)
        prompt.append(max(1, round(1000 * r.expovariate(1))) if exponential else 1000)
    got = t.serve(arrive, prompt, [1] * n, Reading, ONE)
    return arrive, prompt, got


@pytest.mark.parametrize("load, exponential", [(0.3, True), (0.9, True), (0.3, False), (0.9, False)])
def test_every_wait_is_lindley_s(load, exponential):
    """W(k+1) = max(0, W(k) + S(k) - gap): exact for one server in order of arrival, whatever the arrivals."""
    arrive, prompt, got = queue(load, 20_000, exponential)
    w = 0.0
    for k in range(len(arrive)):
        assert got.first_s[k] - arrive[k] == pytest.approx(w + prompt[k] / 1000, abs=1e-6)
        if k + 1 < len(arrive):
            w = max(0.0, w + prompt[k] / 1000 - (arrive[k + 1] - arrive[k]))


@pytest.mark.parametrize("load, exponential", [(0.3, True), (0.9, True), (0.3, False), (0.9, False)])
def test_the_mean_wait_is_the_formula_s(load, exponential):
    """M/M/1 waits r/(1-r) service times at the mean and M/D/1 half of that. The recursion above gives every wait of ``serve``, so it is run here for 40 million
    requests, as many as 1% takes at a load of 0.9. For M/M/1 the time in the system is exponential, so its 99% is known too."""
    np = pytest.importorskip("numpy")
    waits, times = [], []
    for seed in range(8):
        r = np.random.default_rng(seed)
        service = r.exponential(1.0, 5_000_000) if exponential else np.ones(5_000_000)
        steps = np.concatenate(([0.0], np.cumsum(service[:-1] - r.exponential(1 / load, service.size - 1))))
        wait = steps - np.minimum.accumulate(steps)
        waits.append(wait.mean())
        times.append(np.quantile(wait + service, 0.99))
    formula = load / (1 - load) * (1 if exponential else 0.5)
    assert np.mean(waits) == pytest.approx(formula, rel=0.01)
    if exponential:
        assert np.mean(times) == pytest.approx(log(100) / (1 - load), rel=0.01)


class Plain:
    """Decoding takes 10 ms and 0.1 ms a request, a prompt token 0.05 ms, a prompt step without decoding 8 ms."""

    decode = staticmethod(lambda batch, context: (0.010 + 1e-4 * batch, 1.0))
    read = staticmethod(lambda generating, pieces: [(5e-5 * (b - a) + (0 if generating else 0.008 / len(pieces)), 0.1 + (0 if generating else 0.5 / len(pieces))) for a, b in pieces])


def test_one_request_alone_by_hand():
    """1,000 prompt tokens in steps of 400: three steps of 8 ms and 50 ms of reading; then 9 tokens at 10.1 ms."""
    got = t.serve([0.0], [1000], [10], Plain, t.Server(tokens=400, idle_w=50))
    assert got.first_s[0] == pytest.approx(0.074) and got.last_s[0] == pytest.approx(0.074 + 9 * 0.0101)
    assert got.joules == pytest.approx(3 * 0.5 + 3 * 0.1 + 9) and got.steps == 12


@pytest.mark.parametrize("server", [t.Server(), t.Server(slots=8), t.Server(tokens=300), t.Server(memory_tokens=3000, request_tokens=8), t.Server(prompt_first=True), t.Server(host_s=0.002, memory_tokens=4000)])
def test_every_second_of_every_request_has_a_cause(server):
    r = random.Random(3)
    arrive = sorted(r.uniform(0, 8) for _ in range(300))
    prompt, output = [r.randrange(1, 900) for _ in arrive], [r.randrange(1, 200) for _ in arrive]
    got = t.serve(arrive, prompt, output, Plain, server)
    for k in range(300):
        assert sum(got.wait[k].values()) == pytest.approx(got.first_s[k] - arrive[k], abs=1e-9)
        assert sum(got.after[k].values()) == pytest.approx(got.last_s[k] - got.first_s[k], abs=1e-9)
        assert got.last_s[k] - got.first_s[k] >= 0.0101 * (output[k] - 1) - 1e-9
    assert (got.evictions > 0) == (server.memory_tokens < 1e9)


def test_a_request_too_long_for_the_memory_is_refused():
    with pytest.raises(ValueError, match="does not fit"):
        t.serve([0.0], [100], [500], Plain, t.Server(memory_tokens=300))


def test_the_highest_rate_meets_the_limits_and_a_little_more_does_not():
    rows, limit = [(200, 50)], {"first_token_s": 0.2, "per_token_s": 0.05}
    rate = t.highest_rate(rows, 1000, 0, Plain, t.Server(), limit)
    met = lambda x: t.measure(t.draw(rows, 1000, 0), x, Plain, t.Server(), limit=limit)["met"]
    assert met(rate) >= 0.99 > met(1.05 * rate) and t.highest_rate(rows, 1000, 0, Plain, t.Server(), limit, 0.5) > rate
    assert t.highest_rate(rows, 200, 0, Plain, t.Server(), {"first_token_s": 0.01, "per_token_s": 1}) == 0


def test_a_server_that_plans_ahead_takes_a_newcomer_one_step_later():
    """Two requests of ten tokens at 10.1 to 10.2 ms a step; the second comes in the middle of the third step."""
    arrive = [0.0, 0.0083 + 2.5 * 0.0101]
    at = lambda ahead: t.serve(arrive, [6, 6], [10, 10], Plain, t.Server(ahead=ahead)).wait[1]["running"]
    assert at(False) == pytest.approx(0.5 * 0.0101) and at(True) == pytest.approx(1.5 * 0.0101)


def test_lengths_come_from_a_file_of_yours(tmp_path):
    (tmp_path / "mine.csv").write_text("prompt,output\n10,20\n30,0\n5,6\n")
    assert t.lengths(str(tmp_path / "mine.csv"))[0] == [(10, 20), (5, 6)] and t.lengths("512:128")[0] == [(512, 128)]
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    for source, says in ((str(tmp_path / "bad.csv"), "name a column"), ("nothing", "azure-conv"), ("0:5", "azure-conv")):
        with pytest.raises(ValueError, match=says):
            t.lengths(source)


def test_steps_between_the_priced_ones():
    """One pass over n tokens takes 10 ms to read the weights or 0.05 ms a token, the longer; and a token pays 1 ns for each one before it."""
    from vlsr.traffic_prices import Steps
    price = lambda n: (max(0.010, 5e-5 * n) + 1e-9 * n * n, 1.0 + 1e-9 * n * n)
    s = Steps({(1, 0): (1.0, 1.0), (3, 0): (2.0, 2.0), (1, 1600): (2.0, 1.0), (3, 1600): (4.0, 2.0)}, {n: price(n) for n in (1, 200, 2048, 4096)})
    assert s.decode(2, 800)[0] == pytest.approx(2.25, abs=0.01)
    one = lambda generating, *pieces: sum(x for x, _ in s.read(generating, pieces))
    assert one(0, (0, 2048)) == pytest.approx(price(2048)[0]) and one(0, (0, 3000)) == pytest.approx(price(3000)[0])
    assert one(0, *[(0, 128)] * 16) == pytest.approx(5e-5 * 2048 + 16 * 1e-9 * 128**2)          # side by side: all of the arithmetic, and no looking at each other
    assert one(0, (0, 1000)) + one(0, (1000, 2000)) == pytest.approx(price(2000)[0]) and one(1, (0, 100)) < 1e-4      # room beside the weights



@pytest.fixture
def priced(monkeypatch):
    """A chip whose steps are given, so that the command runs without the engine."""
    from vlsr import traffic_prices as p
    steps = p.Steps({(1, 0): (0.010, 1.0), (256, 0): (0.030, 3.0), (1, 4096): (0.011, 1.1), (256, 4096): (0.060, 6.0)}, {1: (0.010, 1.0), 200: (0.012, 5.0), 2048: (0.120, 50.0)})
    monkeypatch.setattr(p, "engine_steps", lambda *a, **k: steps)
    monkeypatch.setattr(p, "idle_watts", lambda *a: 80.0)
    monkeypatch.setattr(p, "memory", lambda *a: {"capacity": 80e9, "weights": 16e9, "request": 0.0, "token": 131072.0})


def test_the_command_says_what_it_was_checked_against(priced, capsys):
    from vlsr.cli import main
    assert main(["traffic", "llama3_1_8b", "--lengths", "500:100", "--requests", "500"]) == 0
    out = capsys.readouterr().out
    for word in ("Time to first token", "99%", "J a token", "Highest rate", "The slowest 1% to their first token", "1.21 a second measured", "63% too high", "not for steps of a few milliseconds"):
        assert word in " ".join(out.split()) or word in out
    assert max(map(len, out.splitlines())) < 230 and len(out.splitlines()) < 45


def test_the_command_in_json_and_its_mistakes(priced, capsys):
    import json
    from vlsr.cli import main
    assert main(["traffic", "llama3_1_8b", "--lengths", "500:100", "--requests", "300", "--rate", "2", "--json"]) == 0
    found = json.loads(capsys.readouterr().out)
    seen = found["seen"]
    assert seen["rate"] == 2 and seen["first_token_s"]["p50"] <= seen["first_token_s"]["p95"] <= seen["first_token_s"]["p99"]
    assert found["slower"]["highest_rate"] < found["highest_rate"] and sum(seen["why_first"]["shares"].values()) == pytest.approx(1, abs=0.03)
    for args, says in ((["--lengths", "nowhere.csv"], "give azure-conv"), (["--host-ms", "-1"], "--host-ms")):
        assert main(["traffic", "llama3_1_8b", *args]) == 2
        assert says in capsys.readouterr().err


def test_the_steps_that_ship_are_the_engine_s():
    """data/traffic holds the default's steps, so that the first run does not take minutes: one of them, priced again. And pricing for traffic leaves the engine as it was."""
    import json
    from vlsr import asserted, bundled, estimate_range
    from vlsr._resources import resource_path
    from vlsr.traffic_prices import _one, _store
    model, chip = bundled.model("llama3_1_8b"), bundled.chip("a100_vllm_graph")
    shipped = json.loads(resource_path("data", "traffic", _store(model, chip).name).read_text())
    before = asserted.STUDY.get(), estimate_range.estimate_range
    assert _one((model, chip, "decode", 8, 256, None)) == pytest.approx(shipped["decode-8-256"], rel=1e-12)
    assert (asserted.STUDY.get(), estimate_range.estimate_range) == before


def test_what_an_a100_does_in_a_step_that_reads_and_generates():
    """The two measured ratios, and none on other chips. The step is longer by the repeated reading of the caches and nothing else."""
    from vlsr import bundled
    from vlsr.traffic_prices import Steps
    assert t.repeated(4) == pytest.approx(3.9) and t.repeated(7) == pytest.approx(5.6) and t.repeated(1) == 1
    assert t.mixed_reads(bundled.model("llama3_1_8b"), "a100_vllm_graph") == pytest.approx(3.9) and t.mixed_reads(bundled.model("llama3_1_8b"), "nvidia_h100_sxm") == 1
    steps = Steps({(1, 8): (0.010, 1.0), (1, 1608): (0.012, 1.0), (2, 8): (0.010, 1.0), (2, 1608): (0.014, 1.0)}, {1: (0.010, 1.0), 2048: (0.100, 1.0), 4096: (0.200, 1.0)})
    last = lambda mixed: t.serve([0.0, 0.020], [1600, 100], [3, 1], steps, t.Server(mixed=mixed)).first_s[1]
    assert last(3) - last(1) == pytest.approx(2 * (0.012 - 0.010), rel=0.02)



def test_users_who_wait_for_their_answer():
    """Ten at once, one at a time on the server, a second each: the first waits 1 s, the tenth 10, and from then on everyone 10."""
    n = 100
    arrive = [0.0] * n
    got = t.serve(arrive, [1000] * n, [1] * n, Reading, ONE, at_once=10)
    waits = [got.first_s[k] - arrive[k] for k in range(n)]
    assert waits[:10] == pytest.approx(range(1, 11)) and waits[10:] == pytest.approx([10] * 90) and got.end_s == pytest.approx(n)


def test_gaps_between_tokens_add_up_to_the_time_after_the_first():
    r = random.Random(5)
    arrive = sorted(r.uniform(0, 5) for _ in range(200))
    output = [r.randrange(1, 80) for _ in arrive]
    for server in (t.Server(), t.Server(prompt_first=True, host_request_s=1e-4)):
        got = t.serve(arrive, [r.randrange(1, 900) for _ in arrive], output, Plain, server)
        assert sum(n for _, n in got.gaps) == sum(output) - 200
        assert sum(v * n for v, n in got.gaps) == pytest.approx(sum(got.last_s) - sum(got.first_s))


def test_two_queues_in_a_row():
    """A reading chip and a decoding chip that serve one request at a time, with times drawn from exponentials, are M/M/1 behind M/M/1 (Jackson): each has the time in the system of its own."""
    r = random.Random(11)
    n, clock, arrive = 30_000, 0.0, []
    for _ in range(n):
        clock += r.expovariate(0.5)
        arrive.append(clock)
    prompt, output = ([max(1, round(1000 * r.expovariate(1))) for _ in arrive], [1 + max(1, round(50 * r.expovariate(1))) for _ in arrive])

    class Each(Reading):
        decode = staticmethod(lambda batch, context: (0.02, 0.0))

    got = t.Shape(Each, ONE, read=1, write=1)(arrive, prompt, output)
    first = sum(got.first_s[k] - arrive[k] for k in range(n)) / n
    then = sum(got.last_s[k] - got.first_s[k] for k in range(n)) / n
    assert first == pytest.approx(2, rel=0.05) and then == pytest.approx(2, rel=0.05)


@pytest.mark.parametrize("shape", [dict(chips=3), dict(read=1, write=2, token_bytes=1e5), dict(read=2, write=1, token_bytes=1e6)])
def test_a_fleet_keeps_every_request_and_every_second(shape):
    r = random.Random(4)
    arrive = sorted(r.uniform(0, 5) for _ in range(300))
    prompt, output = [r.randrange(1, 900) for _ in arrive], [r.randrange(1, 100) for _ in arrive]
    got = t.Shape(Plain, t.Server(memory_tokens=20000, idle_w=10), **shape)(arrive, prompt, output)
    for k in range(300):
        assert sum(got.wait[k].values()) == pytest.approx(got.first_s[k] - arrive[k], abs=1e-9)
        assert sum(got.after[k].values()) == pytest.approx(got.last_s[k] - got.first_s[k], abs=1e-9)
        assert got.last_s[k] - got.first_s[k] >= 0.0101 * (output[k] - 1) - 1e-9
        assert got.after[k]["decode"] <= (0.010 + 1e-4 * 256) * (output[k] - 1) + 1e-9          # its own tokens and no other request's
    one = t.Shape(Plain, t.Server(memory_tokens=20000, idle_w=10))(arrive, prompt, output)
    alone = t.serve(arrive, prompt, output, Plain, t.Server(memory_tokens=20000, idle_w=10))
    assert vars(one) == vars(alone)


def test_the_measurement_script_reads_its_own_files(tmp_path):
    """repro/traffic/own_run: the client's file gives the quantities VLSR predicts, by the same definitions."""
    import importlib.util
    import json
    import subprocess
    from pathlib import Path
    folder = Path(__file__).resolve().parents[1] / "repro" / "traffic" / "own_run"
    spec = importlib.util.spec_from_file_location("own_score", folder / "score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "rate_2.json").write_text(json.dumps({"seconds": 4.0, "joules": 30.0, "requests": [{"sent": 1.0, "prompt": 5, "output": 3, "tokens_at": [1.5, 1.7, 1.8]}, {"sent": 2.0, "prompt": 5, "output": 1, "tokens_at": [2.2]}]}))
    seen = module.read(tmp_path / "rate_2.json")
    assert seen["first_token_s"]["p99"] == pytest.approx(0.5) and seen["per_token_s"]["p50"] == pytest.approx(0.15) and seen["between_tokens_s"]["p99"] == pytest.approx(0.2)
    assert seen["tokens_per_s"] == 1.0 and seen["j_per_token"] == 7.5
    assert subprocess.run(["bash", "-n", str(folder / "run.sh")]).returncode == 0


def test_an_answer_the_host_would_set_is_refused_in_words(priced, capsys, monkeypatch):
    from vlsr import traffic_prices as p
    from vlsr.cli import main
    monkeypatch.setattr(p, "engine_steps", lambda *a, **k: p.Steps({(1, 0): (0.002, 1.0), (256, 0): (0.004, 3.0)}, {1: (0.002, 1.0), 2048: (0.02, 50.0)}))
    args = ["traffic", "llama3_1_8b", "--lengths", "500:100", "--requests", "300", "--rate", "5", "--first-token", "0.1"]
    assert main(args) == 0 and "DO NOT USE THIS ANSWER" in capsys.readouterr().out
    assert main([*args, "--host-ms", "1"]) == 0 and "DO NOT USE" not in capsys.readouterr().out


def test_a_prompt_shorter_than_one_compressed_group_can_be_priced():
    """Qwen4's sparse attention scores groups of four tokens. A prompt of one to three has none, and pricing traffic starts with a prompt of one."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    ask = {"spec": (root / "examples/chips/nw45_vlsr_realistic.yaml").read_text(), "model": "qwen4_35b_a3b", "phase": "prefill", "batch": 1, "context": 1}
    got = subprocess.run([sys.executable, "-m", "vlsr.stack.point"], input=json.dumps(ask), capture_output=True, text=True, cwd=root)
    answer = json.loads(got.stdout.splitlines()[-1])
    assert "summary" in answer, answer.get("error")
    assert not [row for row in answer["operations"]["by_name"] if "indexer_scores" in row["name"]]
