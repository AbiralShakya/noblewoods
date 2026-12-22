"""Scale-up port size against energy per token: nw45_vlsr, Qwen4-35B-A3B decode, batch 16, 4,096 tokens, tensor parallel,
in-switch reduction, NVL72 topology.

usage (from the repository root, with AccelForge and HotSpot):    python repro/rack_port_sizing.py

Writes data/rack/port_sizing.json. The one-chip step comes from data/rack/one_chip.json, or the simulator if it is not
there. chips_j is the chips' own energy, per token like every other energy here; bytes_s is the part of the network time
that depends on the port."""
from rack_sweep import CONTEXT, MODELS, ROOT

from vlsr import rack, strict_json
from vlsr.engine_behaviour import ENGINE_BEHAVIOUR

FRACTIONS = (1, 1 / 2, 1 / 4, 1 / 8, 1 / 16)
GPUS = (8, 16)                  # 16: the most this 16-head model splits over
TOPOLOGY = "nvl72"


def main():
    model = str(ROOT / "examples" / "chips" / MODELS["Qwen4-35B-A3B"])
    folder = ROOT / "data" / "rack"
    one = rack.chip_baseline(model, str(ROOT / "examples" / "chips" / "nw45_vlsr.yaml"), batch=16, context=CONTEXT,
                             phase="decode", cache=folder / "one_chip.json")
    shape, rows = rack.model_shape(model, one.get("activation_format")), []
    for gpus in GPUS:
        for fraction in FRACTIONS:
            r = rack.rack(shape, one, gpus, TOPOLOGY, "tp", "switch", fraction)
            level, tokens = r["levels"][TOPOLOGY], r["rack_tokens_per_step"]
            up = rack.levels(TOPOLOGY, gpus, fraction)[0]
            rows.append({"gpus": gpus, "port_fraction": fraction, "ports_per_gpu": up.ports_used // gpus,
                         "switches": up.switches, "step_s": r["step_s"], "comm_s": r["comm_s"],
                         "bytes_s": level["bandwidth_s"],
                         "chips_j": sum(v for k, v in r["energy_j_per_step"].items() if k.startswith("chips_")) / tokens,
                         "switch_j": level["switch_j"] / tokens, "link_j": level["link_j"] / tokens,
                         "lanes_idle_j": level["lanes_idle_j"] / tokens, "j_per_token": r["j_per_token"],
                         "j_per_token_pro_rata": r["switch_power_pro_rata"]["j_per_token"],
                         "tokens_per_s": r["tokens_per_s"]})
    rack.write_atomic(folder / "port_sizing.json", strict_json.dumps(
        {"engine_behaviour": ENGINE_BEHAVIOUR, "one_chip": one, "rows": rows}, indent=1) + "\n")
    print(f"data/rack/port_sizing.json: {len(rows)} rows")


if __name__ == "__main__":
    main()
