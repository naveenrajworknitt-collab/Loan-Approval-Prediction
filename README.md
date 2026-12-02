# Loan Approval Prediction

An interactive end-to-end machine learning notebook for binary loan approval classification. It combines exploratory data analysis, financial feature engineering, model benchmarking, hyperparameter optimization, explainable AI and model export.

## Dataset

- Source: [Loan Approval US & Canada — Hugging Face](https://huggingface.co/datasets/kaopanboonyuen/loan-approval-us-ca)
- Target: `loan_status` (positive class: `1`)
- Split: 80% development data and 20% independent stratified test data
- Random seed: 42

## Key features

- Univariate and bivariate exploratory data analysis.
- Feature evaluation and financial feature engineering.
- Preprocessing pipelines with missing-value imputation, standardization and one-hot encoding.
- Interactive selection of 14 classification algorithms.
- Stratified three-fold cross-validation with an F1-score leaderboard.
- Optional Optuna optimization with user-defined models and trial counts.
- SHAP permutation-based explainability for a selected model.
- Independent holdout evaluation and export of one selected model as a Joblib pipeline.

## Supported models

| Category | Algorithms |
| --- | --- |
| Linear | Logistic Regression, SGD Classifier, Linear SVM |
| Distance-based | K-Nearest Neighbors |
| Probabilistic | Gaussian Naive Bayes |
| Tree-based | Decision Tree, Random Forest, Extra Trees |
| Boosting | Gradient Boosting, Hist Gradient Boosting, AdaBoost, XGBoost, LightGBM, CatBoost |

## Engineered features

| Feature | Calculation |
| --- | --- |
| Employment age ratio | Years employed / age |
| Credit issue density | (Delinquencies + derogatory marks) / credit history years |
| Savings coverage | Savings assets / loan amount |
| Debt plus loan to income | (Current debt + loan amount) / annual income |
| Total credit issues | Delinquencies + derogatory marks |

## Tech stack

Python, Google Colab, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Prince, Hugging Face Datasets, XGBoost, LightGBM, CatBoost, Optuna, SHAP and Joblib.

## Getting started

1. Open `Loan_Approval_Interactive.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Run the dependency installation cell and subsequent cells in order.
3. Select models by entering comma-separated menu numbers or `all`.
4. Review the cross-validation leaderboard.
5. Choose whether to run Optuna. Select models and enter a positive trial count for each.
6. Select one model for SHAP analysis or enter `skip`.
7. Select one final baseline or tuned model and review its holdout evaluation.
8. Confirm whether to save and download the selected pipeline.

The notebook installs additional dependencies using:

```bash
pip install prince datasets xgboost lightgbm catboost optuna shap
```

## Evaluation

Model selection and optimization use development-data cross-validation F1 scores. Final evaluation includes accuracy, precision, recall, F1, ROC AUC and a confusion matrix. The holdout set is reserved before exploratory analysis and feature selection. No fixed performance score is claimed for this interactive version.

## Model export and inference

The exported `.joblib` artifact contains the fitted preprocessing pipeline and classifier. Feature engineering is external to the saved pipeline: apply the notebook's `engineer_features()` function to raw inputs, select the expected feature columns, and replace infinite values with missing values before prediction. Only load trusted Joblib artifacts.

## Hardware support

The current notebook uses CPU-based training, including on a GPU-enabled Colab runtime. T4 acceleration requires additional GPU configuration for compatible estimators such as XGBoost and CatBoost. Full end-to-end execution on Colab has not been verified.

## Limitations

This is an educational ML project, not a production lending decision system. Real-world deployment requires additional fairness, calibration, privacy, regulatory compliance and external validation checks.
