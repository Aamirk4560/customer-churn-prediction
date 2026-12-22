# 📉 Customer Churn Prediction

A Streamlit app that estimates how likely a telecom customer is to leave.

## Features

- Covers 19 customer details, such as contract, services and charges
- Updates the probability as details change

## How it works

A logistic regression is trained on the IBM Telco Customer Churn dataset (7,043 customers) when the app starts.

Results from 5-fold cross-validation (run `python model.py` to repeat it):

| Accuracy | Precision | Recall | ROC AUC |
|---|---|---|---|
| 80.5% | 65.8% | 55.3% | 0.845 |

For comparison, always answering "stays" would be 73.5% accurate.

## Getting started

You need Python 3.11 or newer.

```bash
git clone https://github.com/Aamirk4560/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `model.py` | Data preparation, training and evaluation |
| `data/telco_customer_churn.csv` | IBM Telco Customer Churn dataset |
| `test_app.py` | Tests |

## Tests

```bash
pip install pytest
python -m pytest
```

## Limitations

- At the default 50% threshold the model finds 55% of the customers who leave. Use a lower threshold to find more, at the cost of more false alarms.

## Author

Aamir Ali ([@Aamirk4560](https://github.com/Aamirk4560))
