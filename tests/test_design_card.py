"""Unit tests of the design card (noblewoods.design_card)."""
import json

from noblewoods import design_card as C


def _row(tag, tok, J):
    return {"tag": tag, "feasible": True, "tokens_per_s": tok, "energy_j_per_token": J, "step_time_s": 1 / tok,
            "params": {"b": 1}, "energy_j_per_token_by_component": {"clock:mxu": J * 0.4, "static": J * 0.4, "memory:hbm": J * 0.2}}


def test_card_reads_runs_and_renders(tmp_path):
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps([_row("s", 100.0, 0.5), _row("c", 110.0, 0.47)]))
    c = C.card({"design": "d", "batch": 1, "runs": str(runs), "serial": "s", "concurrent": "c"})
    assert c["schedules"]["serial"]["tok_s"] == 100.0 and c["schedules"]["concurrent"]["j_tok"] == 0.47
    assert c["schedules"]["fair_serial"] is None
    md = C.render(c)
    assert "| serial | 100.0 | 0.5000 |" in md and "fair serial | not run" in md
