"""Measured numbers of the busy servers and of the 1B model beside their predictions.  python repro/traffic/score_busy.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Milliseconds, requests a second and all tokens a second, as the sources print them; opened after the commit that holds the predictions. "main" is scored; "changed" is the pull request's own arm.
MEASURED = {
    "overload": {"main": {"requests_per_s": 3.70, ("first_token_s", "p50"): 35613.55, ("first_token_s", "p99"): 100299.88, ("per_token_s", "p50"): 132.31, ("per_token_s", "p99"): 139.61, ("between_tokens_s", "p99"): 315.22},
                 "changed": {"requests_per_s": 4.77, ("first_token_s", "p50"): 18407.31, ("first_token_s", "p99"): 50472.81, ("per_token_s", "p50"): 98.31, ("per_token_s", "p99"): 101.61, ("between_tokens_s", "p99"): 219.23}},
    "users64": {"main": {"requests_per_s": 3.19, ("first_token_s", "p50"): 904.81, ("first_token_s", "p99"): 10589.95, ("per_token_s", "p50"): 76.06, ("per_token_s", "p99"): 77.86, ("between_tokens_s", "p99"): 245.91},
                "changed": {"requests_per_s": 3.62, ("first_token_s", "p50"): 754.04, ("first_token_s", "p99"): 9875.03, ("per_token_s", "p50"): 66.85, ("per_token_s", "p99"): 68.02, ("between_tokens_s", "p99"): 201.36}},
    "llama2": {"main": {("per_token_s", "p50"): 14.4, ("between_tokens_s", "p99"): 76.0}, "changed": {("per_token_s", "p50"): 14.4, ("between_tokens_s", "p99"): 52.2}},
    "llama4": {"main": {("first_token_s", "p50"): 148.5, ("per_token_s", "p50"): 22.2, ("between_tokens_s", "p99"): 100.3}, "changed": {("first_token_s", "p50"): 140.9, ("per_token_s", "p50"): 21.6, ("between_tokens_s", "p99"): 91.4}},
    "llama6": {"main": {("first_token_s", "p50"): 280.6, ("per_token_s", "p50"): 49.6, ("between_tokens_s", "p99"): 245.5}, "changed": {("first_token_s", "p50"): 210.6, ("per_token_s", "p50"): 38.3, ("between_tokens_s", "p99"): 168.6}},
    "offline1024": {"main": {"all_tokens_per_s": 9005}, "changed": {"all_tokens_per_s": 9922}},
    "offline4096": {"main": {"all_tokens_per_s": 7376}, "changed": {"all_tokens_per_s": 7739}},
    "offline1024q": {"main": {"all_tokens_per_s": 8882}, "changed": {"all_tokens_per_s": 9709}},
}
SMALL = {"v12298": {("first_token_s", "p50"): 47.85, ("first_token_s", "p99"): 128.49, ("per_token_s", "p50"): 8.55, ("per_token_s", "p99"): 17.88, "tokens_per_s": 11190.46},
         "v12287": {("first_token_s", "p50"): 158.08, ("first_token_s", "p99"): 1050.70, ("per_token_s", "p50"): 29.64, ("per_token_s", "p99"): 68.90, "tokens_per_s": 12850.45}}


def pairs(measured, said):
    """(quantity, measured, VLSR), times in milliseconds."""
    for key, was in measured.items():
        yield (" ".join(key).replace("_s ", " ").replace("_", " "), was, 1e3 * said[key[0]][key[1]]) if isinstance(key, tuple) else (key.replace("_per_s", " a second").replace("_", " "), was, said[key])


if __name__ == "__main__":
    found = json.loads((HERE / "busy_predictions.json").read_text())
    for name, arms in MEASURED.items():
        for board, said in found[name].items():
            for what, was, now in pairs(arms["main"], said):
                print(f"{name:13s}{board:12s}{what:22s} measured {was:10.2f}   VLSR {now:10.2f}   {now / was - 1:+5.0%}")
    small = json.loads((HERE / "small_predictions.json").read_text())
    for name, measured in SMALL.items():
        for host, said in small.items():
            if host.startswith(name):
                for what, was, now in pairs(measured, said):
                    print(f"{host:27s}{what:22s} measured {was:10.2f}   VLSR {now:10.2f}   {now / was - 1:+5.0%}")
