"""The measured numbers of setups.json beside predictions.json.  python repro/traffic/score.py"""
import json
from pathlib import Path

# As printed by benchmark_serving.py in each source, milliseconds and tokens a second. Opened after the commits that hold the predictions.
MEASURED = {"v12298": {"first_token_s": {"mean": 56.86, "p50": 47.85, "p99": 128.49}, "per_token_s": {"mean": 10.03, "p50": 8.55, "p99": 17.88}, "tokens_per_s": 11190.46},
            "v8918": {"first_token_s": {"mean": 28.01, "p50": 27.01, "p99": 78.94}, "per_token_s": {"mean": 13.90, "p50": 13.80, "p99": 17.90}, "tokens_per_s": 144.49}}


def table():
    found = json.loads(Path(__file__).with_name("predictions.json").read_text())
    for name, measured in MEASURED.items():
        for host, said in found[name].items():
            for what in ("first_token_s", "per_token_s"):
                for q, ms in measured[what].items():
                    yield name, host, f"{what[:-2].replace('_', ' ')}, {q}", ms, 1e3 * said[what][q]
            yield name, host, "tokens a second", measured["tokens_per_s"], said["tokens_per_s"]


if __name__ == "__main__":
    for name, host, what, was, said in table():
        print(f"{name:8s}{host:12s}{what:20s} measured {was:9.2f}   VLSR {said:9.2f}   {said / was - 1:+5.0%}")
