# Customer Churn Prediction – Machine Learning

## Project Overview

This project uses supervised machine learning to predict whether a telecommunications customer is likely to leave the company (customer churn).

The project uses the Telco Customer Churn dataset, containing 7,043 customer records, to train and evaluate three classification models.

## Dataset

- **Dataset:** Telco Customer Churn
- **Records:** 7,043 customers
- **Features:** 20 input features
- **Target:** Churn (Yes/No)
- **Source:** [Kaggle – Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The dataset is not included in this repository. Download it from Kaggle and place the CSV file inside the `data/` directory.

Expected filename: `WA_Fn-UseC_-Telco-Customer-Churn.csv`

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Project Workflow

1. Load and inspect the dataset.
2. Clean and prepare the data.
3. Separate input features and the target variable.
4. Split the data into training and testing sets.
5. Build preprocessing pipelines for numerical and categorical features.
6. Train three machine learning classification models.
7. Evaluate and compare model performance.
8. Analyse feature importance.

## Machine Learning Models

Three classification algorithms were trained and evaluated:

- Logistic Regression
- Random Forest
- Gradient Boosting

## Model Performance

The models were evaluated using accuracy, precision, recall and F1-score.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.738 | 0.504 | **0.783** | **0.614** |
| Random Forest | 0.804 | 0.667 | 0.524 | 0.587 |
| Gradient Boosting | **0.806** | **0.674** | 0.524 | 0.589 |

Logistic Regression achieved the highest recall and F1-score, while Gradient Boosting achieved the highest accuracy and precision.

The most suitable model depends on the business objective. Higher recall can be useful when identifying as many potential churners as possible is important.

## Results and Visualizations

The project generates:

- Confusion matrices for all three models.
- A feature importance chart based on the Random Forest model.
- A CSV file containing model comparison results.

### Logistic Regression – Confusion Matrix

![Logistic Regression Confusion Matrix](confusion_matrix_logistic_regression.png)

### Random Forest – Confusion Matrix

![Random Forest Confusion Matrix](confusion_matrix_random_forest.png)

### Gradient Boosting – Confusion Matrix

![Gradient Boosting Confusion Matrix](confusion_matrix_gradient_boosting.png)

### Feature Importance

![Random Forest Feature Importance](feature_importance.png)

## Installation and Usage

### 1. Clone the repository

```bash

git clone https://github.com/nushryfaiz/customer-churn-prediction.git
cd customer-churn-prediction

```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the Telco Customer Churn CSV file from Kaggle and place it inside the `data/` directory.

### 5. Run the project

```bash
python churn_prediction.py
```

Generated charts and model results will be saved in the project directory.

## Limitations

- The models are trained and evaluated using a public historical dataset.
- The project is an offline machine learning experiment, not a live customer prediction system.
- Model performance may differ when applied to new customer data.

## Future Improvements

- Hyperparameter tuning and cross-validation.
- Further model evaluation and threshold optimisation.
- Testing with additional classification algorithms.
- Developing a prediction interface or API.

## Author

Mohamed Nusry  
Aspiring AI/ML Engineer  
GitHub: https://github.com/nushryfaiz