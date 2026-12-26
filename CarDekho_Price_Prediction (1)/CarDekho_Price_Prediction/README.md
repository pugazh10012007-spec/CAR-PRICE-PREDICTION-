# CarDekho Used Car Price Prediction

A machine learning project that estimates the resale price of a used car, with a Flask web app.

## Features
- Data cleaning: duplicate removal, unit parsing, brand extraction, car age
- Leak-free scikit-learn pipeline (imputing, scaling, one-hot encoding)
- Compares Linear, Ridge, Random Forest and Gradient Boosting with 5-fold cross-validation
- Reports R2, MAE and RMSE on a held-out 20% test set
- Charts: price distribution, model comparison, actual vs predicted, feature importance

## Setup
1. Install Python 3.10 or newer.
2. Download the "Vehicle dataset from CarDekho" from Kaggle and copy `Car details v3.csv` into `data/`.
3. Run:

```bash
pip install -r requirements.txt
python train.py
python app.py
```

4. Open http://127.0.0.1:5000

## Structure
```
train.py            training and evaluation
app.py              web app
src/data_prep.py    data cleaning
templates/          web page
data/               put the CSV here
outputs/            charts and metrics (created by train.py)
```

## Limitations
- Prices reflect the period the dataset was collected, not today's market.
- Car condition, accident history and city are not in the data.
