# MaintenAI – AI-Powered Predictive Maintenance System

An interactive machine predictive maintenance application developed using Machine Learning and Streamlit.

## Overview

MaintenAI uses a K-Nearest Neighbors (KNN) classification model to predict potential machine failures based on machine operating conditions.

The system accepts machine parameters and displays predictions through an interactive dashboard with visualizations.

## Features

- KNN-based machine failure prediction
- Interactive machine parameter input
- Product type selection (L, M, H)
- Machine failure prediction
- Failure probability estimates
- Interactive charts and visualizations
- Prediction history

## Dataset

**AI4I 2020 Predictive Maintenance Dataset**

Input features:
- Product Type
- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear

Target:
- Machine Failure (0 = No Failure, 1 = Failure)

## Technologies Used

- Python
- Scikit-learn
- K-Nearest Neighbors (KNN)
- Pandas
- Streamlit
- Plotly
- Joblib

## Project Structure

```text
MaintenAI/
├── machine.py
├── KNN-Maintaince-predictive machine.sav
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run machine.py
```

## Disclaimer

This project is an educational machine learning application. Predictions are based on the training dataset and should not be treated as certified industrial safety decisions.