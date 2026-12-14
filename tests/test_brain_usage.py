import csv

from retina.app.server import brain_usage


def test_paid_basket_provider_counts(tmp_path):
    business = tmp_path / "business"
    business.mkdir()
    with (business / "baskets.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["list_planned_by", "list_provider"])
        writer.writeheader()
        writer.writerows([
            {"list_planned_by": "LLM shopping plan", "list_provider": "gemini"},
            {"list_planned_by": "LLM shopping plan", "list_provider": "groq"},
            {"list_planned_by": "student fallback list", "list_provider": "student"},
        ])
    assert brain_usage(tmp_path) == {
        "gemini": 1, "groq": 1, "student": 1, "rules": 0, "other": 0,
    }
