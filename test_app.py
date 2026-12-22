from streamlit.testing.v1 import AppTest

from model import CATEGORICAL, NUMERIC, evaluate, load_data


def test_data_is_complete():
    features, target = load_data()
    assert list(features) == NUMERIC + CATEGORICAL
    assert len(features) == 7043 and not features.isna().any().any()
    assert 0.2 < target.mean() < 0.3


def test_model_quality():
    assert evaluate()["roc_auc"] > 0.83


def predict(tenure: int, **choices) -> int:
    app = AppTest.from_file("app.py", default_timeout=60).run()
    app.slider[0].set_value(tenure)
    for widget in app.selectbox:
        if widget.label in choices:
            widget.set_value(choices[widget.label])
    app.run()
    assert not app.exception
    return int(app.metric[0].value.rstrip("%"))


def test_app_separates_loyal_and_at_risk_customers():
    loyal = predict(70, **{"Contract": "Two year", "Payment method": "Credit card (automatic)"})
    at_risk = predict(1, **{"Internet service": "Fiber optic"})
    assert loyal < 15 and at_risk > 60


def test_app_without_phone_or_internet():
    predict(12, **{"Phone service": "No", "Internet service": "No"})
