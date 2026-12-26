"""The capacity searches: measured beside predicted.  python repro/traffic/score_nanbeige.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
# results/ledger.sqlite of the source, metrics_json and scores_json of each trial: capacity; then for each rate first token p50, p99 and per token p50, p99 in ms, and answer tokens a second.
MEASURED = {"int4": {"trial": "t261119053805-9bcec6-n0", "capacity": 1.2139, "rungs": {
    "0.5000": (458.5, 844.5, 21.71, 26.09, 236.5), "0.7500": (478.9, 1382.5, 28.34, 34.48, 355.1), "1.1250": (552.3, 1812.7, 45.97, 69.61, 520.3), "1.3778": (878.9, 2906.7, 77.07, 126.85, 581.2),
    "1.6875": (1564.2, 6188.7, 199.22, 248.48, 613.2)}},
            "bf16": {"trial": "t261119050906-d249d0-n0", "capacity": 1.125, "rungs": {
    "0.5000": (428.2, 742.0, 54.67, 58.20, 212.8), "0.7500": (452.0, 1050.2, 63.31, 68.33, 318.1), "1.1250": (580.0, 6803.6, 83.88, 95.01, 468.5)}}}


def table():
    found = json.loads((HERE / "nanbeige_predictions.json").read_text())
    for key, said in found.items():
        was = MEASURED.get(key.split(",")[0])
        if was:
            yield key, "highest rate", was["capacity"], said["capacity"]
            for rate, (a, b, c, d, e) in was["rungs"].items():
                if r := said["rungs"].get(rate):
                    for what, x, y in (("first token p50", a, 1e3 * r["first_token_s p50"]), ("first token p99", b, 1e3 * r["first_token_s p99"]), ("per token p50", c, 1e3 * r["per_token_s p50"]),
                                       ("per token p99", d, 1e3 * r["per_token_s p99"]), ("tokens a second", e, r["tokens_per_s"])):
                        yield key, f"{float(rate):g} a second: {what}", x, y


if __name__ == "__main__":
    for key, what, was, said in table():
        print(f"{key:18s}{what:32s} measured {was:9.2f}   VLSR {said:9.2f}   {said / was - 1:+5.0%}")
