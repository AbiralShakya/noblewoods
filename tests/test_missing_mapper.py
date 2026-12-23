"""The fallback mapper says so beside the result (vlsr.design.missing_mapper_note)."""
from vlsr import design


def test_said_only_when_it_was_not_asked_for(monkeypatch):
    monkeypatch.setattr(design, "default_contraction_mapper", lambda: "analytic")
    assert "AccelForge is not installed" in design.missing_mapper_note()
    assert design.missing_mapper_note("analytic") is None
    monkeypatch.setattr(design, "default_contraction_mapper", lambda: "accelforge")
    assert design.missing_mapper_note() is None
