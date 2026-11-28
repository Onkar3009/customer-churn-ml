# Customer Churn Predictor

Compare logistic regression and a random forest on a stratified 80/20 split. Both pipelines learn missing-value replacements, numeric scales and categorical encodings from training data only. Customer IDs are excluded. Precision, recall and F1 use churn as the positive class.

## Files and data flow

src/data_source.py fetches IBM Telco data on first use and generates 2,000 seeded synthetic records if offline. The included CSV is the offline dataset. To fetch IBM data, move data/telco_churn.csv aside before training with internet access. src/ml_pipeline.py trains both pipelines and writes models/*.pkl plus models/metrics.json. app.py compares the held-out results and scores new customer profiles. Positive logistic coefficients increase fitted churn log-odds. Forest importance measures impurity reduction.

The training entry point is `train.py`. The Streamlit entry point is `app.py`. Dependencies are listed in `requirements.txt`, and `.streamlit/config.toml` defines the black-and-purple theme.

## Run on Windows

Open PowerShell in this repository. Use a 64-bit Python installation. The explicit interpreter path works without activating the environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address printed by Streamlit. Subsequent sessions can skip installation and training after artifacts exist.

## Key insight

The synthetic holdout has 297 stays and 103 churns. Logistic regression correctly predicted 271 stays and 32 churns, giving 75.75% accuracy. It missed 71 churns, so recall was only 31.07%. Predicting Stay for everyone would already score 74.25% accuracy on this split.
