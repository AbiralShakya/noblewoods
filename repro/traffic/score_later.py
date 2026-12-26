"""The third set and the 40 GB board's users: measured beside predicted.  python repro/traffic/score_later.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Opened after the commits that hold the predictions. (quantity, percentile or None, measured in s, ms or a second)
LATER = {"read128": [("prompt_tokens_per_s", None, 16274.3)], "write64": [("tokens_per_s", None, 3937.5), ("between_tokens_s", "p99", 18.98)], "write128": [("tokens_per_s", None, 5764.2), ("between_tokens_s", "p99", 27.39)],
         "batch32": [("all_s", None, 7.514)], "batch64": [("all_s", None, 9.513)], "batch128": [("all_s", None, 12.623)],
         "burst": [("requests_per_s", None, 14.80), ("first_token_s", "mean", 273.71), ("first_token_s", "p99", 525.17), ("per_token_s", "mean", 53.79)]}
# Read from the points of the source's three plots, which print no numbers: tokens to about 1%, times to about 2%. One to 8 users were known in outline before.
USERS = {n: [("tokens_per_s", None, t), ("first_token_s", "p50", a), ("first_token_s", "p99", b), ("per_token_s", "p50", c), ("per_token_s", "p99", d)] for n, t, a, b, c, d in
         (("1", 75, 80, 105, 13.0, 13.1), ("2", 147, 67, 147, 13.1, 13.7), ("4", 275, 82, 243, 13.8, 14.9), ("8", 497, 95, 443, 14.7, 17.2), ("16", 694, 237, 1055, 21.4, 22.5), ("32", 929, 415, 1900, 31.1, 33.8), ("64", 1118, 453, 3750, 53.8, 56.7))}


def table():
    for measured, file in ((LATER, "later_predictions.json"), (USERS, "users_predictions.json")):
        found = json.loads((HERE / file).read_text())
        for name, rows in measured.items():
            for what, q, was in rows:
                yield name, f"{what} {q or ''}".strip(), was, 1e3 * found[name][what][q] if q else found[name][what]


if __name__ == "__main__":
    for name, what, was, said in table():
        print(f"{name:9s}{what:24s} measured {was:9.2f}   VLSR {said:9.2f}   {said / was - 1:+5.0%}")
