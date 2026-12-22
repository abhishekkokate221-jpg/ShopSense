# ShopSense – E-Commerce Analytics & Machine Learning Platform

**An end-to-end Data Science and Machine Learning project transforming e-commerce data into actionable business insights and predictive intelligence.**

ShopSense is an end-to-end analytics and machine learning platform built using the Brazilian Olist E-Commerce dataset. It combines SQL analytics, Python, Machine Learning, Deep Learning, NLP, FastAPI, Streamlit, and Power BI to analyze customer behavior, understand business performance, predict customer purchasing behavior, and extract insights from customer reviews.

---

## Project Highlights

| Area | Implementation |
|---|---|
| Data Analytics | SQL, Python, Pandas, NumPy |
| Business Intelligence | Power BI – 4 interactive dashboard pages |
| Customer Segmentation | RFM Analysis, K-Means Clustering |
| Predictive Analytics | Repeat-Purchase / Customer Churn Prediction |
| Deep Learning | PyTorch Neural Network |
| Customer Lifetime Value | Regression-based CLV prediction |
| Recommendation Analytics | Market Basket Analysis |
| Natural Language Processing | TF-IDF, Sentiment Classification |
| Model Integration | FastAPI |
| Interactive Application | Streamlit |

## Dashboard Preview

Explore the ShopSense Power BI dashboard, covering business performance, customer intelligence, sentiment analytics, and model evaluation.

**Dashboard:** [Download ShopSense Power BI Dashboard](Dashboard/ShopSense_Final.pbix)

**Note:** Open the `.pbix` file using Microsoft Power BI Desktop.

---

## 1. Business Problem

E-commerce businesses generate large amounts of transactional and customer feedback data. However, extracting useful information from this data is essential for making better business decisions.

ShopSense addresses the following business questions:

- Which products and categories generate the highest revenue?
- Which customers are valuable, loyal, or at risk of becoming inactive?
- Can historical purchasing behavior help identify future repeat-purchase behavior?
- What is the estimated lifetime value of a customer?
- Which products are frequently purchased together?
- Are customer reviews positive or negative?
- How can analytics and machine learning support better business decisions?

## 2. Project Architecture

The project follows an end-to-end workflow:

```text
        Olist E-Commerce Dataset
                   |
                   v
          Data Processing
                   |
                   v
       SQL Analytics & Python EDA
                   |
                   v
          Feature Engineering
                   |
          +--------+---------+
          |        |         |
          v        v         v
       Customer   Machine   NLP &
      Segmentation Learning Sentiment
          |        |         |
          +--------+---------+
                   |
                   v
          Model Evaluation
                   |
          +--------+---------+
          |                  |
          v                  v
       FastAPI            Streamlit
          |                  |
          +--------+---------+
                   |
                   v
             Power BI
        Business Intelligence
```

## 3. Technical Implementation

### A. SQL Analytics and Exploratory Data Analysis

- Imported and analyzed the Brazilian Olist e-commerce dataset.
- Worked with customers, orders, products, sellers, payments, and reviews.
- Performed data cleaning, aggregation, joins, and business analysis using Oracle SQL.
- Used Python, Pandas, and NumPy for data preprocessing and exploratory analysis.
- Analyzed sales trends, customer purchasing patterns, order status, and product categories.

### B. Customer Segmentation

Implemented RFM (Recency, Frequency, Monetary) analysis to understand customer purchasing behavior.

- Recency: How recently a customer purchased.
- Frequency: How often a customer purchased.
- Monetary: How much a customer spent.
- Applied K-Means clustering to identify customer groups.
- Interpreted segments such as Champions, Loyal Customers, Potential Loyalists, and Hibernating Customers.

**K-Means silhouette score: 0.4946**

### C. Repeat-Purchase / Customer Churn Prediction

Developed a predictive workflow using historical customer purchasing behavior.

Implemented features including:

- Recency
- Frequency
- Monetary
- Average Order Value
- Purchase Diversity

Models explored:
- Logistic Regression
- Random Forest
- PyTorch Neural Network

The objective is to identify customers with different future purchasing tendencies and support customer retention analysis.

**Evaluation note:** Customer repeat-purchase prediction involves class imbalance. Precision-recall evaluation is therefore important, and model performance should be interpreted using the validation or test split and decision threshold being reported.

### D. Customer Lifetime Value Prediction

Developed a regression-based approach to estimate customer lifetime value using historical purchasing information.

**Model evaluation:**

| Metric | Result |
|---|---:|
| MAE | 2.198 |
| RMSE | 18.261 |
| R² Score | -0.026 |

The negative R² indicates that the current model does not explain the target variability sufficiently well. This is an identified area for further improvement.

### E. Market Basket Analysis

Applied association rule mining to identify product purchasing relationships.

Analyzed:
- Product combinations
- Support
- Confidence
- Lift

Example association:

`casa_conforto → cama_mesa_banho`

| Metric | Result |
|---|---:|
| Support | 0.000446 |
| Confidence | 0.1097 |
| Lift | 1.1414 |

These relationships can help explore cross-selling and product recommendation opportunities.

### F. Customer Review Sentiment Analysis

Developed an NLP-based sentiment classification model to analyze customer reviews.

Implementation:
- Review text preprocessing
- TF-IDF vectorization
- Logistic Regression classification
- Positive and negative sentiment analysis

**Dataset and performance:**

| Metric | Result |
|---|---:|
| Labeled reviews | 37,420 |
| Positive reviews | 26,530 |
| Negative reviews | 10,890 |
| Model accuracy | 92.64% |

The labeled dataset uses review scores to derive sentiment categories; neutral reviews are excluded from this binary classification.

### G. Deep Learning with PyTorch

Implemented a feed-forward neural network for customer purchasing behavior prediction.

The implementation includes:
- Tensor operations
- Neural network layers
- ReLU activation
- Binary classification output
- Class imbalance handling
- Model training and evaluation

This demonstrates practical application of PyTorch within the ShopSense project.

## 4. Power BI Business Intelligence Dashboard

Created four interactive Power BI dashboard pages to present business performance, customer insights, sentiment analysis, and machine learning results.

### Dashboard 1 – Business Overview

- Total Revenue
- Total Orders
- Total Customers
- Delivery Rate
- Monthly Revenue Trend
- Top Product Categories
- Revenue by State

### Dashboard 2 – Sentiment AI

- Total Reviews
- Positive and Negative Reviews
- Sentiment Distribution
- Monthly Sentiment Trends
- Review Insights
- Model Accuracy

### Dashboard 3 – Customer Intelligence

- Customer Segmentation
- Repeat Customer Analysis
- Cohort Retention Analysis
- Historical Customer Lifetime Value
- Customer Purchase Frequency
- Customer Spending Insights

### Dashboard 4 – Model Lab

- Machine Learning Model Performance
- Churn Model Evaluation
- Precision and Recall Analysis
- Feature Importance
- Model Comparison and Insights

## 5. Key Business Insights

Based on the processed e-commerce dataset:

| Business Metric | Result |
|---|---:|
| Total Revenue | R$13.22 Million |
| Total Customers | 93,358 |
| Delivered Order Rate | 97.02% |
| Revenue from São Paulo (SP) | R$5.07 Million |
| Top Revenue Category | Health & Beauty |
| Health & Beauty Revenue | R$1.23 Million |

Additional customer analysis identified:

- Approximately 3% of customers made repeat purchases in the analyzed dataset.
- Hibernating customers represented the largest RFM segment.
- Customer segmentation revealed distinct purchasing behavior patterns.

These findings help identify opportunities for customer retention, customer engagement, and revenue growth.

## 6. FastAPI Integration

Integrated machine learning models with FastAPI to expose prediction functionality through REST API endpoints.

Implemented functionality includes:
- API health checking
- Customer purchasing behavior prediction
- Customer review sentiment prediction

Run the API locally:

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

API documentation:

`http://localhost:8000/docs`

## 7. Streamlit Application

Developed an interactive Streamlit application to make ShopSense analytics and prediction functionality accessible through a user interface.

Run locally:

```bash
streamlit run dashboard/app.py
```

Open:

`http://localhost:8501`

## 8. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Database | Oracle SQL |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Power BI |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| NLP | TF-IDF, Logistic Regression |
| API Development | FastAPI |
| Application | Streamlit |
| Model Persistence | Joblib, PyTorch |
| Version Control | Git, GitHub |

## 9. Project Structure

```text
ShopSense/
│
├── api/
│   └── main.py
│
├── dashboard/
│   └── app.py
│
├── Dashboard/
│   └── ShopSense_Final.pbix
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── reports/
│
├── sql/
│
├── src/
│   ├── data/
│   ├── features/
│   └── models/
│
├── requirements.txt
├── README.md
└── .gitignore
```

*The structure above describes the main project areas. Individual files and subfolders may vary.*

## 10. Installation and Setup

### Prerequisites

- Python 3.10 or later (use a compatible environment for the installed dependencies)
- Oracle Database / Oracle SQL environment for SQL workflows
- Git
- Microsoft Power BI Desktop for the dashboard

### Step 1 – Clone the Repository

```bash
git clone https://github.com/abhishekkokate221-jpg/ShopSense.git
cd ShopSense
```

### Step 2 – Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Linux / WSL**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### Step 3 – Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 – Prepare the Dataset

Download the Brazilian Olist E-Commerce dataset and place the required files in the appropriate data directories.

Configure database credentials and data paths according to your local environment.

### Step 5 – Run the Application

Start the API:

```bash
uvicorn api.main:app --reload
```

Start the Streamlit application in another terminal:

```bash
streamlit run dashboard/app.py
```

**Important:** Raw datasets, processed datasets, and trained model artifacts are not included in the repository. Prepare the required data and model files before running prediction functionality.

## 11. Dataset

**Source:** Brazilian Olist E-Commerce Public Dataset

The dataset contains information about:
- Customers
- Orders
- Order items
- Products
- Sellers
- Payments
- Customer reviews
- Product categories

The project uses this data to perform business analytics, customer behavior analysis, predictive modeling, and sentiment analysis.

## 12. Limitations and Future Improvements

Current project limitations and potential improvements include:

- Improve repeat-purchase prediction performance under class imbalance.
- Improve CLV regression performance through feature engineering and model evaluation.
- Explore more advanced customer retention strategies.
- Improve product recommendation quality using additional behavioral signals.
- Enhance API deployment and application integration.
- Expand model monitoring and evaluation.

## 13. What This Project Demonstrates

ShopSense demonstrates practical experience in:

- Working with relational databases and SQL analytics.
- Cleaning and analyzing real-world datasets.
- Performing exploratory data analysis and feature engineering.
- Building and evaluating machine learning models.
- Applying NLP and deep learning techniques.
- Developing REST APIs for model integration.
- Building interactive business intelligence dashboards.
- Communicating analytical findings through business insights.

## 14. Author

**Abhishek Kokate**

BSc Computer Science Graduate | Aspiring Data Scientist & Machine Learning Engineer

GitHub: [abhishekkokate221-jpg](https://github.com/abhishekkokate221-jpg)

---

**ShopSense – Turning E-Commerce Data into Business Intelligence and Predictive Insights.**