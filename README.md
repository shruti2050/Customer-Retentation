# Customer Churn Prediction Dashboard

This project is a machine learning based web application that predicts whether a customer is likely to leave a telecom service or stay.  
The application is built using Streamlit and includes data visualization, model evaluation, and real-time prediction features.

---

## Features

- Customer churn prediction
- Interactive dashboard
- Churn analysis using graphs
- Model performance metrics
- ROC curve and confusion matrix
- Real-time prediction form

---

## Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

---

## Project Structure

```bash
Customer-Churn-App/
│
├── app.py
├── requirements.txt
│
├── models/
│   ├── logistic_model.pkl
│   ├── scaler.pkl
│   └── model_columns.pkl
│
├── data/
│   └── Telco Customer Churn/
│       ├── train.csv
│       └── test.csv
│
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/customer-churn-dashboard.git
```

Move into the project folder:

```bash
cd customer-churn-dashboard
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

## Run the Project

```bash
streamlit run app.py
```

---

## Model Information

The project uses Logistic Regression for churn prediction.

Performance metrics used:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

---

## Input Features

The prediction is based on:
- Age
- Gender
- Monthly Charges
- Tenure
- Internet Service
- Contract Type
- Payment Method

---

## Deployment

The project can be deployed using:
- Streamlit Cloud
- Render
- Railway

---

## Screenshots

### Dashboard

![Dashboard](screenshots/dashboard.png)

### Analytics Section

![Analytics](screenshots/analytics.png)

### Prediction Result

![Prediction](screenshots/prediction.png)

## Author

Shruti Joshi