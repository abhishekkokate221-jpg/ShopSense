
import streamlit as st
import requests

# 1. PAGE CONFIGURATION

st.set_page_config(
    page_title="ShopSense | Customer AI",
    page_icon="🤖",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/predict/repeat-purchase"


# 2. PROFESSIONAL DESIGN

st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3, p, label {
    color: #F8FAFC !important;
}

[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stForm"] {
    background-color: #111C30;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 12px;
}

section[data-testid="stSidebar"] {
    background-color: #111827;
}

/* PREDICTION BUTTON */

.stFormSubmitButton > button {
    width: 100%;
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #3B82F6 !important;
    border-radius: 8px;
    padding: 12px;
    font-weight: 700;
}

.stFormSubmitButton > button p {
    color: #FFFFFF !important;
}

.stFormSubmitButton > button:hover {
    background-color: #1D4ED8 !important;
    color: #FFFFFF !important;
    border-color: #60A5FA !important;
}

.stFormSubmitButton > button:active {
    background-color: #1E40AF !important;
    color: #FFFFFF !important;
}

.stFormSubmitButton > button:focus {
    color: #FFFFFF !important;
    border-color: #60A5FA !important;
}

</style>
""", unsafe_allow_html=True)


# 3. HEADER

st.title("🤖 ShopSense Customer AI")

st.caption(
    "AI-Powered Customer Behaviour & Repeat Purchase Prediction"
)

st.divider()


# 4. CUSTOMER INPUT SECTION

st.subheader("Customer Information")

st.write(
    "Enter customer purchase information to estimate "
    "the likelihood of a repeat purchase."
)

with st.form("customer_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        recency = st.number_input(
            "Recency (Days)",
            min_value=0,
            value=120
        )

        frequency = st.number_input(
            "Frequency (Orders)",
            min_value=0,
            value=2
        )

        monetary = st.number_input(
            "Monetary (Total Spending)",
            min_value=0.0,
            value=250.0
        )

    with col2:

        average_order_value = st.number_input(
            "Average Order Value",
            min_value=0.0,
            value=125.0
        )

        purchase_diversity = st.number_input(
            "Purchase Diversity",
            min_value=0,
            value=2
        )

    predict_button = st.form_submit_button(
        "🔍 Predict Customer Behaviour"
    )


# 5. PREDICTION SECTION

if predict_button:

    customer_data = {
        "Recency": recency,
        "Frequency": frequency,
        "Monetary": monetary,
        "Average_Order_Value": average_order_value,
        "Purchase_Diversity": purchase_diversity
    }

    try:

        response = requests.post(
            API_URL,
            json=customer_data,
            timeout=15
        )

        response.raise_for_status()

        result = response.json()

        prediction = result["repeat_purchase_prediction"]
        probability = float(
            result["repeat_purchase_probability"]
        )
        message = result["result"]

        st.divider()

        st.subheader("Prediction Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Customer Prediction",
                message
            )

        with result_col2:
            st.metric(
                "Model Probability",
                f"{probability * 100:.2f}%"
            )

        st.progress(
            max(0.0, min(1.0, probability))
        )

        if prediction == 1:
            st.success(
                "This customer is predicted to purchase again."
            )
        else:
            st.warning(
                "This customer is predicted not to purchase again."
            )

        st.caption(
            "Probability is the model's estimated score, "
            "not a guarantee of future customer behaviour."
        )

        # CUSTOMER INPUT SUMMARY

        st.divider()

        st.subheader("Customer Input Summary")

        summary_col1, summary_col2, summary_col3 = st.columns(3)

        summary_col1.metric("Recency", f"{recency} days")
        summary_col2.metric("Frequency", frequency)
        summary_col3.metric("Monetary", f"{monetary:,.2f}")

        summary_col4, summary_col5 = st.columns(2)

        summary_col4.metric(
            "Average Order Value",
            f"{average_order_value:,.2f}"
        )

        summary_col5.metric(
            "Purchase Diversity",
            purchase_diversity
        )

    except requests.exceptions.ConnectionError:

        st.error(
            "Cannot connect to FastAPI. "
            "Please start the backend on port 8000."
        )

    except requests.exceptions.RequestException as error:

        st.error(f"API request failed: {error}")

    except (KeyError, ValueError, TypeError):

        st.error(
            "Unexpected API response. Please check the backend output."
        )


# 6. FOOTER

st.divider()

st.caption(
    "ShopSense AI | Customer Analytics & Machine Learning Platform"
)
