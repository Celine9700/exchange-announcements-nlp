"""Recompute the headline from the saved forecasts with plain Python."""
import json
from collections import defaultdict
from pathlib import Path

import pytest

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def test_headline_matches_saved_forecasts():
    report = json.loads((REPORTS / "test.json").read_text())
    groups = defaultdict(list)
    for line in (REPORTS / "test-forecasts.jsonl").read_text().splitlines():
        r = json.loads(line)
        assert 1_751_328_000_000 <= r["at"] < 1_796_083_200_000  # 1 July 2025 to 30 November 2026
        groups[r["group"]].append(((r["actual"] - r["type"]) ** 2, (r["actual"] - r["tfidf"]) ** 2))
    base, text = (sum(sum(x[k] for x in g) / len(g) for g in groups.values()) / len(groups) for k in (0, 1))
    assert len(groups) == report["groups"]
    assert 100 * (1 - text / base) == pytest.approx(report["primary"]["gain_percent"], abs=0.01)
