from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_review_queues_do_not_modify_annotations():
    source = ROOT / "results" / "error_annotations.csv"
    original = source.read_bytes()
    app = AppTest.from_file(str(ROOT / "review_errors.py"), default_timeout=30).run()
    assert not app.exception
    assert len(app.selectbox(key="pair").options) == 221
    app.radio[0].set_value("Priority 20").run()
    assert not app.exception
    assert len(app.selectbox(key="pair").options) == 20
    app.radio[0].set_value("Reviewed").run()
    assert not app.exception
    assert any("No pairs" in item.value for item in app.info)
    assert source.read_bytes() == original
    assert not pd.read_csv(source).validated_by_human.eq("yes").any()
