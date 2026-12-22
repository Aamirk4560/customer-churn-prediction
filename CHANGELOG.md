# Changelog

## First GitHub version

Changes from the original Hugging Face Spaces:

- This repository combines three Spaces that were attempts at the same app: Churn_Predictive_analysis, a and abc. None of them could make a valid prediction, because the model or its scaler was missing or was fitted again on each input.
- Preparation and model are one pipeline, so inputs are treated the same way in training and in the app.
- `TotalCharges` is read as a number. Before, it was treated as text.
- A random forest was replaced with logistic regression, which scored slightly better.
- Added cross-validated scores and tests.
