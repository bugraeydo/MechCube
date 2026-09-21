import json
from pathlib import Path

import pytest

EXPECTED = Path(__file__).resolve().parents[1] / "results" / "summary" / "manuscript_regression_values.json"


def test_locked_manuscript_values():
    values = json.loads(EXPECTED.read_text(encoding="utf-8"))
    grouped = values["table_2_grouped"]
    assert grouped["Raw-660"]["sample_weighted_mae"] == pytest.approx(5.091, abs=1e-12)
    assert grouped["Tucker-240"]["sample_weighted_mae"] == pytest.approx(5.075, abs=1e-12)
    assert values["paired_tucker240_minus_raw660"]["difference"] == pytest.approx(-0.015)
    assert values["table_3_fe_validation"]["contour1_reference_to_fine_median_percent"] == pytest.approx(0.027)
    assert values["table_3_fe_validation"]["principal_completed"] == 54

