# Telco Customer Churn Prediction

This project analyzes the Telco customer churn dataset to build a predictive model for identifying customers who are likely to churn.

> **Note:** This project was completed as part of a course requirement. I do not plan to continue or maintain this project. It requires more practical data to keep the idea and the project alive.

## Description

The project involves the following steps:
1.  Data loading and initial exploration.
2.  Data cleaning and preprocessing.
3.  Exploratory Data Analysis (EDA) with visualizations.
4.  Feature engineering.
5.  Model training using a Decision Tree Classifier.
6.  Model evaluation and visualization of the decision tree.

The goal is to understand the factors that contribute to customer churn and to build a model that can predict it with reasonable accuracy.

## Getting Started

### Prerequisites

*   Python 3
*   pip

### Installation

1.  Clone the repository or download the source code.
2.  Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```

### Usage

The project is primarily developed in a Jupyter Notebook (`analysis.ipynb`). To explore the analysis and the model, you can run the notebook using Jupyter:

```bash
jupyter notebook analysis.ipynb
```

The `main.py` script contains the core logic for training the model and making predictions.

## Dataset

The dataset used is `WA_Fn-UseC_-Telco-Customer-Churn.csv`, which can be found on Kaggle: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

This dataset contains information about a fictional telco company that provided home phone and Internet services to 7043 customers in California in Q3. Each row represents a customer, and the columns contain information about their subscribed services, account information, and demographic data. The "Churn" column indicates whether the customer left within the last month and is the target for our predictive model. The goal is to use this information to develop focused customer retention programs.

## Model

The predictive model is a Decision Tree Classifier from the `scikit-learn` library. The trained model is used to predict customer churn based on various customer attributes. The decision tree itself is visualized and saved as a PDF.

## Visualizations

The `pics` directory contains several visualizations generated during the analysis, including:
*   Correlation matrix
*   Distribution of churn by contract type, payment method, and internet service type.
*   Relationship between total charges, monthly charges, and tenure.
*   A visualization of the trained decision tree.
