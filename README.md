# ShopSense – E-Commerce Analytics & Machine Learning Platform

An end-to-end e-commerce analytics and machine learning project built using the Brazilian Olist E-Commerce dataset. ShopSense transforms raw e-commerce data into actionable business insights through SQL analytics, Python, machine learning, NLP, FastAPI, and Power BI.

## Project Overview

ShopSense focuses on understanding customer purchasing behavior, analyzing sales performance, identifying customer segments, predicting repeat purchases, and analyzing customer review sentiment.

The project demonstrates how data analytics and machine learning can support business decisions such as customer retention, marketing prioritization, and sales performance monitoring.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Database | Oracle SQL |
| Data Visualization | Matplotlib, Power BI |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| NLP | TF-IDF, Logistic Regression |
| API Development | FastAPI |
| Model Storage | Joblib, PyTorch |
| Version Control | Git, GitHub |

## Key Features

### 1. SQL Analytics
- Database table creation and data management.
- Sales and order analysis.
- Customer analysis.
- Cohort retention analysis.
- Business performance queries.

### 2. Exploratory Data Analysis
- Data cleaning and preprocessing.
- Missing-value analysis.
- Monthly sales trends.
- Order and delivery performance.
- Top-performing product categories and states.

### 3. Customer Segmentation
- RFM (Recency, Frequency, Monetary) analysis.
- K-Means clustering.
- Customer segmentation into business-oriented groups.
- Segment distribution and cluster evaluation.

### 4. Repeat-Purchase Prediction
- Created customer-level historical purchase features.
- Used Logistic Regression and Random Forest for comparison.
- Evaluated models using precision, recall, F1-score, and Average Precision (PR-AUC).
- Used customer ranking to identify high-priority marketing audiences.

**Selected Logistic Regression results:**

| Metric | Result |
|---|---:|
| PR-AUC | 0.0177 |
| Top 1% customer precision | 4.86% |
| Top 5% customer precision | 2.08% |
| Top 10% customer precision | 1.55% |

The model addresses an imbalanced prediction problem. Its primary business application is ranking customers for targeted marketing rather than making highly certain individual predictions.

### 5. Customer Lifetime Value Analysis
- Customer-level lifetime value estimation.
- Random Forest regression.
- Evaluation using MAE, RMSE, and R².

**Model evaluation:**
- MAE: 2.20
- RMSE: 18.26
- R²: -0.026

The current CLV model has limited predictive performance and is retained as an exploratory modeling component.

### 6. Market Basket Analysis
- Analyzed product combinations.
- Generated association rules.
- Evaluated support, confidence, and lift.
- Identified potential cross-selling opportunities.

### 7. Customer Review Sentiment Analysis
- Text preprocessing.
- TF-IDF feature extraction.
- Logistic Regression classification.
- Positive and negative sentiment prediction.

**Model accuracy:** Approximately 93%.

### 8. PyTorch
- Implemented a neural network for repeat-purchase prediction.
- Used class weighting to address class imbalance.
- Compared model performance using Average Precision.

### 9. FastAPI
Created REST API endpoints for machine learning predictions.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| POST | `/predict/repeat-purchase` | Repeat-purchase prediction |
| POST | `/predict/sentiment` | Review sentiment prediction |

Interactive API documentation is available through `/docs` when the API is running.

### 10. Power BI Dashboard

The interactive Power BI dashboard presents important business KPIs and sales insights.

**Dashboard highlights:**
- Total revenue
- Customer and order metrics
- Estimated profit
- Monthly revenue trends
- Order status distribution
- Top product categories
- Top revenue-generating states

![ShopSense Power BI Dashboard Preview](Dashboard/ShopSense_Dashboard_Preview.jpg)

[View Power BI Dashboard File](Dashboard/Shoopsense.pbix)

## Key Business Insights

| Business Metric | Result |
|---|---:|
| Total Revenue | R$13.22 Million |
| Total Customers | 93,358 |
| Delivered Order Rate | 97.02% |
| Top Revenue State | São Paulo |
| Top State Revenue | R$5.07 Million |
| Top Product Category | Health & Beauty |
| Top Category Revenue | R$1.23 Million |

These metrics are based on the project's processed dataset and analysis.

## Project Structure

```text
ShopSense/
│
├── Dashboard/
│   ├── Shoopsense.pbix
│   └── ShopSense_Dashboard_Preview.jpg
│
├── api/
│   └── main.py
│
├── reports/
│   └── figures/
│
├── sql/
│   ├── connection.sql
│   ├── table_creation.sql
│   ├── cohort_analysis.sql
│   └── table anlysis.sql
│
├── src/
│   ├── evaluation/
│   ├── features/
│   ├── models/
│   └── utils/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/abhishekkokate221-jpg/ShopSense.git
cd ShopSense
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / WSL:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Database Setup

- Install Oracle Database and SQL Developer.
- Configure the database connection using the SQL scripts in the `sql/` folder.
- Create the required tables.
- Import the Olist dataset before running SQL analysis.

### 5. Run the FastAPI Application

After generating or obtaining the required trained model files in the local `models/` directory, run:

```bash
uvicorn api.main:app --reload
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

**Note:** Raw and processed datasets, virtual environments, and trained model artifacts are excluded from GitHub. The required datasets and model files must be prepared locally before running the complete project.

## Dataset

**Source:** Brazilian Olist E-Commerce Public Dataset.

The dataset contains information about:
- Customers
- Orders
- Products
- Sellers
- Payments
- Order items
- Customer reviews

The dataset was used for SQL analysis, customer behavior analysis, machine learning, and business intelligence.

## Future Improvements

- Improve repeat-purchase prediction performance.
- Improve customer lifetime value estimation.
- Expand model evaluation and testing.
- Add automated model monitoring.

## Author

**Abhishek Kokate**

GitHub: https://github.com/abhishekkokate221-jpg

---

**Project:** ShopSense – E-Commerce Analytics & Machine Learning Platform