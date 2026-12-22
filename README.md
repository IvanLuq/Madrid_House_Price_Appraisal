# Madrid House Price Appraisal

Estimates the asking price of a home in Madrid from what a buyer can see in an online listing. We compared seven models on 21,742 listings and built a web demo with the best one.

![The web demo: click a point on the map, describe the home and get an estimate with its likely range](figures/web_demo.png)

## Results

The final model is LightGBM. On homes it had never seen, its average error is **16.2%**.

| How it was measured | R² | Average error (MAPE) | Median error |
|---|---|---|---|
| Nested cross-validation, used to choose the model | 0.945 | 14.6% | €36,086 |
| **Held-out test set, used once at the end** | **0.885** | **16.2%** | **€42,705** |

All seven models, in nested cross-validation:

| Model | R² | MAPE | RMSE (€) |
|---|---|---|---|
| **LightGBM** | 0.945 | **14.58%** | **237,751** |
| XGBoost | 0.951 | 14.95% | 249,491 |
| GradientBoosting | 0.951 | 15.05% | 246,470 |
| RandomForest | 0.918 | 19.57% | 299,292 |
| Linear Regression | 0.912 | 20.41% | 459,055 |
| ElasticNet | 0.911 | 20.55% | 464,218 |
| Ridge | 0.903 | 21.38% | 396,455 |

**What we learned**

- Size is the strongest predictor by far, followed by the district, which is split into several rows in the chart below.
- More tuning barely helps. The error that remains seems to come from what a listing doesn't say, such as the quality of the interior.
- We did not reach our own target of an error under 7.5%, so the estimate is a guide and not a professional valuation.

<img src="figures/fig2a_shap_beeswarm.png" width="600" alt="SHAP values: how much each feature moves the predicted price">

## Try the web demo

```bash
cd webapp
pip install -r requirements.txt
uvicorn app:app --port 8000
```

Then open http://127.0.0.1:8000. It runs on your computer and needs no keys or accounts. See [webapp/README.md](webapp/README.md) for how it works.

## How it works

1. **Clean the data:** remove impossible build years, fill missing amenities by decade, and drop columns with too many gaps.
2. **Avoid leaks:** split the data 80/20 first, then learn every transformation from the training part only.
3. **Compare models:** nested cross-validation with 5 outer and 3 inner folds.
4. **Test once:** measure the chosen model on the held-out homes.
5. **Explain it:** partial dependence and SHAP values show what drives each price.

## What is in this repository

| Path | Content |
|---|---|
| [`Data_Science_Final_Project.pdf`](Data_Science_Final_Project.pdf) | The full report. Start here for the details |
| [`working.ipynb`](working.ipynb) | The notebook with all the code and outputs |
| [`webapp/`](webapp) | The web demo (FastAPI and Leaflet) |
| [`figures/`](figures) | Every chart from the analysis |
| `data/houses_Madrid.csv` | The listings (Idealista and Fotocasa) |
| `best_lgbm.pkl` | The trained model that the demo uses |

To run the notebook, start Jupyter from the root of the repository:

```bash
pip install pandas numpy scikit-learn matplotlib scipy xgboost lightgbm torch shap regex
jupyter notebook working.ipynb
```

## Team

Final project for Applied Data Science, a master's course at Reykjavík University (May 2026), by Davíð Rúnar Matthíasson, Iván Luque García and Julian Lorenz. Iván built the price estimator and the web demo.
