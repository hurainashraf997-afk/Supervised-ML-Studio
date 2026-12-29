# Supervised ML Studio

A complete beginner-friendly Supervised Machine Learning project with:
- House Price Prediction (Regression)
- Loan Eligibility Demonstration (Classification)
- Model training and evaluation
- Interactive Streamlit dashboard with a muted forest-green, sage, white and beige theme

## Setup (Windows PowerShell)

Open PowerShell in this folder and run:

```powershell
py -m pip install -r requirements.txt
py train_models.py
py -m streamlit run app.py
```

The training script creates the `models` folder artifacts. Run it before starting the dashboard.

## Important
The CSV datasets included here are synthetic educational datasets. The loan model is only a classroom demonstration and must not be used for real lending decisions. House predictions are not professional valuations.
