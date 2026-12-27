"""Our chips in other number formats, and the chip files the Circuits page offers."""
import pytest

pytest.importorskip("fastapi")
from starlette.testclient import TestClient

from vlsr import ui_server
from vlsr.number_formats import CHOICES, QUALITY


@pytest.fixture(scope="module")
def client():
    with TestClient(ui_server.create_app(hosted=False), base_url="http://localhost") as c:
        yield c


def ask(client, chips, model="qwen3_0p6b"):
    said = client.post("/api/frontier", json={"model": model, "phase": "decode", "context": 512, "batches": [1], "chips": chips, "tp": 4})
    return said, {s["id"]: s["points"][0] for s in said.json().get("series", [])}


def test_the_proposal_says_when_its_gain_holds(client):
    rows = {p["id"]: p for p in client.get("/api/presets").json()["hardware_presets"]}
    v3 = rows["chip:nw45_vlsr3"]
    assert v3["status"] == "design" and all(word in v3["proposal"] for word in ("8-bit", "1.46 to 1.62", "1.33", "BF16", "simulated"))
    assert not rows["chip:nw45_vlsr2"]["proposal"]


def test_the_quality_of_a_format_is_the_repositorys_own_record(client):
    formats = {f["id"]: f for f in client.get("/api/presets").json()["chip_formats"]}
    assert set(formats) == {"", *ui_server.CHIP_FORMATS} and set(ui_server.CHIP_FORMATS) <= set(CHOICES)
    assert {k for k, f in formats.items() if f["quality"]["status"] == "measured"} == {"", "mxfp8"}
    assert {k for k, f in formats.items() if f["quality"]["status"] == "unverified"} == {"int4", "nvfp4", "mxfp4", "fp8"}
    assert formats["int4"]["quality"]["text"] == QUALITY["int4"]


def test_a_format_moves_speed_energy_and_array_area(client):
    of = "chip:nw45_vlsr_realistic"
    said, rows = ask(client, [of, f"{of}@bf16", f"{of}@nvfp4", f"{of}@int4"])
    assert said.status_code == 200
    base = rows[of]
    assert rows[f"{of}@bf16"]["throughput_tps"] < base["throughput_tps"] and rows[f"{of}@bf16"]["formats"].startswith("BF16")
    assert rows[f"{of}@int4"]["energy_j_per_token"] < base["energy_j_per_token"]
    narrow = rows[f"{of}@nvfp4"]
    assert narrow["format_array_mm2"] < -10 and narrow["die_area_mm2"] == base["die_area_mm2"]
    assert narrow["format_other"]["tokens_per_s"] >= 0.98 * narrow["throughput_tps"]
    again = ask(client, [of])[1][of]
    assert again["throughput_tps"] == base["throughput_tps"], "a format leaves nothing behind in the engine"


def test_a_format_is_refused_where_nothing_prices_it(client):
    for chip in ("nvidia_b200@bf16", "chip:nw45_vlsr2@int3"):
        said, _ = ask(client, [chip])
        assert said.status_code == 422 or said.status_code == 400
        assert "number format after @" in said.text


def test_the_circuits_page_can_open_every_chip_of_ours(client):
    chips = {c["id"]: c for c in client.get("/api/chip-files").json()["chips"]}
    assert {"chip:nw45_vlsr_realistic", "chip:nw45_vlsr2", "chip:nw45_vlsr3"} <= set(chips)
    for c in chips.values():
        assert c["spec"].startswith("chip: ") and c["facts"]
    assert client.get("/api/stack").json()["spec"] == chips["chip:nw45_vlsr_realistic"]["spec"]


def test_a_circuit_given_to_attach_is_no_chip(client):
    """A multiply-add in Verilog became hardware with 80 GB and 2 TB/s."""
    mac = "// mine\nmodule my_bf16_mac(input [15:0] a, output [31:0] y);\n  assign y = a;\nendmodule\n"
    for files, data in (({"file": ("my_bf16_mac.v", mac)}, {}), ({}, {"text": mac})):
        said = client.post("/api/extract-doc", files=files or None, data=data)
        assert said.status_code == 422 and "circuit, not a chip" in said.json()["error"]


def test_a_config_given_to_attach_becomes_a_model_of_every_page(client):
    from pathlib import Path
    text = (Path(__file__).parent / "fixtures/hf_configs/qwen3_0p6b/config.json").read_text()
    model = client.post("/api/import-config", json={"text": text, "name": "my_small.json"}).json()["model"]
    assert model["name"] == "my_small" and 0.5 < model["params_b"] < 0.8, "parameters in billions, counted from the shapes"
    assert model["id"] in {m["id"] for m in client.get("/api/presets").json()["models"]}
    assert model["id"] in {m["id"] for m in client.get("/api/workbench/knobs").json()["models"]}
    said = client.post("/api/workbench/estimate", json={"state": {"model": model["id"], "context": 512}}).json()
    assert said["ok"] and said["rows"]
    for bad in ("[1]", "{", '{"model_type": "nothing"}'):
        assert client.post("/api/import-config", json={"text": bad}).status_code in (400, 422)
