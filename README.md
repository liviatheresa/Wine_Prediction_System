# Wine Type Classification (Red vs. White)

A machine learning project that explores physicochemical properties of wine and classifies samples as **Red** or **White** wine using multiple classification algorithms.

## Project Overview

Using the Wine Quality dataset (`wine-quality-white-and-red.csv`), this project walks through an end-to-end data science workflow:
1. **Data Cleaning:** Inspecting dataset shape, summary statistics, missing values, and removing duplicate records.
2. **Exploratory Data Analysis (EDA):** Visualizing distributions, correlations, and feature relationships across wine types and quality ratings.
3. **Preprocessing:** Encoding categorical target labels (`type`) and standardizing numerical features using `StandardScaler`.
4. **Model Training & Evaluation:** Comparing **Logistic Regression**, **Random Forest**, and **Support Vector Machine (SVM)** classifiers using accuracy, classification reports, confusion matrices, and feature importance.

## Dataset

* **File:** `wine-quality-white-and-red.csv`
* **Target Variable:** `type` (Red vs. White wine)
* **Features:** Physicochemical properties including `alcohol`, `density`, `volatile acidity`, `residual sugar`, `pH`, `quality`, and other chemical attributes.

## Exploratory Data Analysis

The notebook includes visualizations using `matplotlib` and `seaborn`:
* Boxplots comparing `alcohol` content across wine `quality` scores and wine `type` (`alcohol`, `density`, `volatile acidity`, `pH`)
* Scatter plot analyzing the relationship between `alcohol` and `density`
* Histograms with KDE curves for `alcohol` and `residual sugar` distributions by wine type
* Correlation heatmaps before and after target label encoding
* Countplot showing class distribution between red and white wine samples

## Models Implemented

The dataset is split using an **80/20 stratified train-test split** (`random_state=42`) and scaled with `StandardScaler`:
* **Logistic Regression**
* **Random Forest Classifier** (`n_estimators=200`, `random_state=42`)
* **Support Vector Machine (SVM)** (`kernel='rbf'`)

### Evaluation Metrics
* Accuracy Score comparison across all three models
* Detailed `classification_report` (Precision, Recall, F1-Score) for Random Forest
* Confusion Matrix heatmap
* Feature Importance bar chart derived from the Random Forest model

## Tech Stack

* **Python 3**
* **Pandas** – Data manipulation and cleaning
* **Matplotlib & Seaborn** – Data visualization
* **Scikit-learn** – Preprocessing, train-test splitting, model training, and evaluation

## How to Run

1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
