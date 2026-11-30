# Streamlit ML Toolkit

Upload a CSV or Excel file and go from raw data to a compared set of trained models in the browser, with no code. Every preprocessing step is explained on screen as it happens.

<p align="center">
  <img src="assets/model-comparison.png" width="620" alt="Automatic mode: seven classifiers ranked by accuracy on the Iris dataset, with Logistic Regression best at 1.0000">
  <br><sub>Automatic modelling on the Iris dataset: seven classifiers ranked, with a dummy baseline for reference</sub>
</p>

**Demo video (1 min):** [watch on YouTube](https://www.youtube.com/watch?v=EVEbTLVU-Ws) · **First version (Aug 2023):** [watch on YouTube](https://www.youtube.com/watch?v=ZY9gGKUU_6k)

## Features

**Preprocessing, two modes**
- **Automatic:** text columns holding numbers become numeric; rows with nulls are dropped when a column has 30% nulls or fewer, otherwise nulls are filled (median for numbers, mode for text); remaining text columns are label-encoded. Each step is logged in the app.
- **Manual:** choose per column how to handle nulls: mode or drop for text; mean, median, or drop for numbers.

**Exploration**
- Drop columns and pick the target from dropdowns.
- Optional plots: a histogram per feature, summary statistics, box plots, a pair plot, count plots, and a correlation heatmap.

**Modelling, two modes**
- **Automatic:** trains several models and ranks them. A text target runs classification (Random Forest, SVC, Logistic Regression, KNN, Decision Tree, Naive Bayes, plus a most-frequent dummy baseline, ranked by accuracy); a numeric target runs regression (Random Forest, Linear Regression, SVR, Decision Tree, ranked by R²).
- **Manual:** pick one algorithm and see its metrics.
  - Classification: Logistic Regression, KNN, XGBoost, or SVM; accuracy and macro precision, recall, and F1.
  - Regression: Linear, Lasso, Ridge, XGBoost, KNN, or SVR; R², MAE, MSE, and RMSE.

<p align="center">
  <img src="assets/automatic-preprocessing.png" width="480" alt="Upload screen with the Automatic preprocessing mode selected and the detected column types">
  <br><sub>Upload and automatic preprocessing</sub>
</p>

## Project structure

| File | Role |
|---|---|
| `app.py` | Streamlit entry point and page flow |
| `automatic_data_preprocessing.py` / `manual_data_preprocessing.py` | The two preprocessing modes |
| `data_visualization.py` | Plots and summary statistics |
| `automatic_classification.py` / `automatic_regression.py` | Train and rank several models |
| `manual_classification_algorithm.py` / `manual_regression_algorithm.py` | Train one chosen model |

## Run it

Python 3.10 or 3.11 (the pinned scikit-learn 1.2.2 has no wheels for newer versions):

```bash
git clone https://github.com/Mostafa-Tarek-00/Streamlit-ML-Toolkit.git
cd Streamlit-ML-Toolkit
pip install -r requirements.txt
streamlit run app.py
```

**Note:** `requirements.txt` pins pandas below 3, next to scikit-learn 1.2.2. The preprocessing also recognizes pandas 3's new `str` text columns (`column_types.py`), so moving to pandas 3 later needs no code change there.

## Roadmap

- Handle unbalanced classes and let users tune model parameters.
- Combine models (ensembles) and export the trained model.

## License

[MIT](LICENSE)
