# Insurance Risk Analytics

An actuarial-focused data analysis and predictive modeling project exploring the relationship between individual risk factors and medical insurance charges.

### 1. Exploratory Data Analysis

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/roberthasitorus/insurance-risk-analytics/blob/main/exploratory_analysis.ipynb)

Exploration of medical insurance charges, cost drivers, and relationships between risk factors.

### 2. Risk Modeling and Evaluation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/roberthasitorus/insurance-risk-analytics/blob/main/risk_modeling.ipynb)

Predictive regression modeling, feature engineering, cross-validation, and high-cost risk assessment.

## Overview

I started this project to better understand how statistical modeling can be applied to insurance cost estimation and financial risk assessment.

Using a dataset of 1,338 observations, I explored demographic and health-related variables, developed predictive regression models, and evaluated their limitations when estimating high-cost medical expenses.

## Methodology

- Exploratory data analysis and correlation analysis
- Data cleaning and categorical encoding
- Multiple linear regression
- Feature engineering using a BMI-smoking interaction
- Five-fold cross-validation
- Residual analysis and high-cost risk assessment

## Model Performance

Introducing an interaction between BMI and smoking status improved predictive performance across all evaluated metrics.

| Metric | Baseline Model | Improved Model |
|---|---:|---:|
| MAE | $4,177.05 | $2,828.97 |
| RMSE | $5,956.34 | $4,572.81 |
| Test R² | 0.8069 | 0.8862 |
| Cross-validation R² | 0.7228 | 0.8188 |

The interaction model reduced mean absolute error by approximately 32.27% and increased test R² by 7.93 percentage points.

## Actual vs. Predicted Charges

![Model Predictions](improved_model_predictions.png)

## Residual Analysis

![Residual Analysis](residual_analysis.png)

Although the improved model explains a substantial proportion of the variation in medical charges, the residual analysis reveals nonlinear patterns and uneven prediction errors.

## High-Cost Risk Assessment

To evaluate the model from an insurance risk perspective, I analyzed individuals in the highest 10% of actual medical charges within the test dataset.

| Metric | Result |
|---|---:|
| High-cost threshold | $38,709.72 |
| Number of observations | 27 |
| High-cost MAE | $5,194.19 |
| Average underestimation | $2,123.32 |
| Combined underestimation | $57,329.74 |

These findings highlight why overall model performance alone is insufficient when assessing insurance risk, particularly for high-cost individuals.

## Limitations and Future Work

- Explore nonlinear and alternative regression models.
- Investigate prediction errors across demographic and risk groups.
- Validate findings using an independent dataset.
- Evaluate potential fairness concerns in insurance applications.

This project is exploratory and is not intended for real-world insurance pricing or underwriting.

## Repository Structure

- [Exploratory Data Analysis](exploratory_analysis.ipynb)
- [Risk Modeling and Evaluation](risk_modeling.ipynb)

## Tools and Technologies

Python, Pandas, NumPy, Matplotlib, Scikit-learn, Google Colab

## Dataset

[Medical Insurance Dataset](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv)

## Author

Robertha Sitorus

Mathematics — Applied Mathematics  
Minor in Computer Science  
Purdue University

[LinkedIn](https://www.linkedin.com/in/roberthas/) | [Personal Website](https://roberthasitorus.com)
