# Retail Store Inventory Forecasting

Predicting daily units sold for each store and product, using only information known before the day.

This repository holds two versions of the project:

1. **The original version** (`ML_Project.ipynb`, `ML_Project.pdf`, `MLProject.py`), built as my capstone project at Techolas Technologies in June 2025.
2. **The corrected version** (`Corrected_Forecasting.ipynb`), where I went back to the original, found several problems in how it was set up, and rebuilt the modelling properly.

The original is kept as it was submitted, so the two can be compared.

## Dataset

Retail Store Inventory Forecasting Dataset from Kaggle: 73,100 synthetic daily records across stores and products from January 2022 to January 2024. Columns include inventory level, units sold, units ordered, a demand forecast, price, discount, competitor pricing, weather, region, category, holiday or promotion, and season.

## Why the original scores were too good

The original models reached an R² of about 0.99. When I looked closer, that score came from mistakes in the setup, not from the models being good:

- **Target leakage.** The target was `Demand Forecast`, and `Units Sold` was used as an input. The two columns have a correlation of 0.997, so the model was almost copying the answer from its inputs.
- **Random train/test split on time series data.** Rows were shuffled before splitting, so the model trained on future days and was tested on past ones. Real forecasting never has that information.
- **RMSE was really MSE.** The square root was never taken, so the reported "RMSE" values were wrong.
- **Categories given a fake order.** Label encoding and manual mapping turned categories like region and weather into 0, 1, 2, 3, which tells linear models that "West" is bigger than "East".
- **No baseline.** There was nothing simple to compare against, so there was no way to tell whether machine learning was actually helping.
- **Outlier removal on the target.** IQR filtering removed rows with high sales, which are real demand spikes a forecast should handle.

## What changed in the corrected version

- The target is now `Units Sold`, the real demand.
- `Demand Forecast` is dropped because it leaks the answer. `Units Ordered` is also left out, because it is not clear it would be known before the day.
- Lag features were added, all built with `shift(1)` so only past days are used:
  - sales yesterday (`lag_1`)
  - sales on the same day last week (`lag_7`)
  - average sales over the previous 7 days (`rolling_mean_7`)
- Date features (day of week, month) and price relative to competitor (`price_diff`) were added.
- Categorical columns are one hot encoded instead of label encoded.
- The split is by date. The model trains on January 2022 to October 2023 and is tested on the last 3 months (October 2023 to January 2024).
- Two simple baselines were added: "same as yesterday" and "7 day average".
- Models that need scaling (Linear Regression, Ridge, KNN, SVR) use a `Pipeline` with `StandardScaler`, fitted on training data only.
- Cross validation uses `TimeSeriesSplit`, so every fold trains on earlier dates and validates on later ones.
- XGBoost was tuned with `GridSearchCV` using `TimeSeriesSplit`.
- RMSE is now calculated correctly.

## Results (test set: last 3 months)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 68.88 | 87.85 | 0.340 |
| Ridge | 68.88 | 87.85 | 0.340 |
| XGBoost (tuned) | 69.00 | 87.97 | 0.339 |
| Gradient Boosting | 69.02 | 88.04 | 0.337 |
| AdaBoost | 69.06 | 87.94 | 0.339 |
| XGBoost | 69.29 | 88.44 | 0.331 |
| Random Forest | 69.41 | 88.76 | 0.327 |
| Decision Tree | 69.48 | 88.89 | 0.325 |
| SVR | 69.86 | 89.21 | 0.320 |
| KNN | 76.71 | 96.79 | 0.199 |
| Baseline: 7 day average | 93.46 | 115.64 | -0.143 |
| Baseline: yesterday | 119.61 | 153.02 | -1.002 |

Time series cross validation on the training data gave the same ranking, with Linear Regression lowest at a mean MAE of 68.95 (± 0.33).

## What the results mean

- **The honest R² is about 0.34, not 0.99.** This is a much lower number, but it is a real one. It reflects how well daily sales can be predicted from what is known in advance.
- **Every model beats both baselines.** Linear Regression has about 26% lower MAE than the 7 day average baseline, so the models do add value.
- **Linear Regression was the best model.** All the stronger models (Random Forest, Gradient Boosting, tuned XGBoost) landed within about one unit of MAE of it. When a simple model matches complex ones, the simple one is the better choice: it is faster, easier to explain and easier to maintain.
- **The dataset is synthetic**, so there is a limit to how much real pattern exists for any model to find.

## Files

| File | What it is |
|---|---|
| `Corrected_Forecasting.ipynb` | Corrected version: leakage fix, time based split, lag features, baselines, all models compared |
| `ML_Project.ipynb` | Original notebook (June 2025) |
| `ML_Project.pdf` | Original project report, as submitted |
| `MLProject.py` | Streamlit app from the original version |
| `MLProject.pk1`, `scaler.pk1`, `le1.pk1`, `le2.pk1`, `le3.pk1` | Saved model, scaler and label encoders used by the original app |
| `retail_store_inventory.csv` | Dataset |
| `data_pic.jpg` | Image shown in the Streamlit app |

Note: the Streamlit app and saved model belong to the original version, so they still predict `Demand Forecast` using the original setup.

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost streamlit joblib pillow
```

Corrected notebook: open `Corrected_Forecasting.ipynb` in Jupyter, with `retail_store_inventory.csv` in the same folder, and run all cells. The XGBoost tuning step can take a few minutes.

Original app:

```bash
streamlit run MLProject.py
```

## Tools

Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Streamlit, Jupyter.
