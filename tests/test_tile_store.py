"""Attention tiles kept on disk and counted side by side: the same counts, whatever the cache holds."""
import json
import os

import pytest

from vlsr.mappers import tile_store as store


@pytest.fixture
def folder(tmp_path, monkeypatch):
    path = tmp_path / "tiles.jsonl"
    monkeypatch.setattr(store, "_file", lambda: path)
    monkeypatch.delenv("VLSR_NO_CACHE", raising=False)
    monkeypatch.setenv("VLSR_TILE_WORKERS", "3")
    store._kept.cache_clear()
    yield path
    store._kept.cache_clear()


def tile(calls):
    def count(m, n, *rest):
        calls.append((m, n))
        if m == 13:
            raise ValueError("refused")
        return {("QK", "Engine", "", "compute"): m * n, ("QK", "Scratch", "Q", "read"): m / 3}
    return store.stored(count)


def test_a_tile_is_counted_once_and_read_back_exactly(folder):
    calls = []
    first = tile(calls)
    assert first(7, 5) == first(7, 5) == {("QK", "Engine", "", "compute"): 35, ("QK", "Scratch", "Q", "read"): 7 / 3} and calls == [(7, 5)]
    store._kept.cache_clear()
    again = tile(calls)(7, 5)                         # another process: only the file is left
    assert again == first(7, 5) and [type(v) for v in again.values()] == [int, float] and list(again) == list(first(7, 5)) and calls == [(7, 5)]


def test_a_spoiled_file_only_costs_time(folder):
    calls = []
    tile(calls)(7, 5)
    folder.write_bytes(b'not json\n["x"]\n' + folder.read_bytes()[:-20])
    store._kept.cache_clear()
    assert tile(calls)(7, 5)[("QK", "Engine", "", "compute")] == 35 and len(calls) == 2


def test_no_cache_neither_reads_nor_writes(folder, monkeypatch):
    monkeypatch.setenv("VLSR_NO_CACHE", "1")
    tile([])(7, 5)
    assert not folder.exists()


def test_side_by_side_gives_what_one_by_one_gives(folder):
    calls = []
    ask = tile(calls)
    order = [(m, 4) for m in range(1, 20)]

    def build():                                       # what it is given while the tiles are listed is empty
        return sum(ask(*a).get(("QK", "Engine", "", "compute"), 0) for a in order)

    assert store.wanted([build, build]) == order
    store.prepare(ask, [build])
    assert not calls and len(ask.memory) == 18        # counted elsewhere; the refused one is left for the search to word
    with pytest.raises(ValueError, match="refused"):
        build()
    assert calls == [(13, 4)] and len(folder.read_text().splitlines()) == 18
    assert all(ask(*a) == ask.count(*a) for a in order if a[0] != 13)


def test_the_workbench_finds_its_models_from_any_folder(tmp_path):
    """``vlsr ui`` started outside the repository: the Circuits tab could not read a model."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    code = "import json; from vlsr.stack import fixed_data; print(json.dumps(dict(spec=fixed_data()['spec'], model='qwen3_0p6b', phase='decode', batch=1, context=256)))"
    env = {**os.environ, "PYTHONPATH": str(root), "HF_HUB_OFFLINE": "1"}
    request = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, check=True).stdout
    answer = json.loads(subprocess.run([sys.executable, "-m", "vlsr.stack.point"], cwd=tmp_path, env=env, input=request, capture_output=True, text=True).stdout.splitlines()[-1])
    assert answer["ok"], answer.get("reason")
