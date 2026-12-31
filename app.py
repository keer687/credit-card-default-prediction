import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Credit Card Default Prediction", page_icon="💳")
st.title("Credit Card Default Prediction")
st.write("Enter the customer's details to estimate the probability of default.")

@st.cache_resource
def load_model():
    return joblib.load("credit_card_default_rf.pkl")


model = load_model()

with st.form("customer_details"):
    st.subheader("Customer and payment details")

    col1, col2 = st.columns(2)
    with col1:
        limit_bal = st.number_input("Credit limit (LIMIT_BAL)", min_value=0, value=50000, step=1000)
        sex = st.selectbox("Sex", ["F", "M"])
        education = st.selectbox("Education", ["Graduate school", "University", "High School", "Others"])
        marriage = st.selectbox("Marriage", ["Married", "Single", "Other"])
        age = st.number_input("Age", min_value=18, max_value=100, value=30)

    with col2:
        st.caption("PAY fields: repayment status for the previous six months")
        pays = {
            f"PAY_{month}": st.number_input(f"PAY_{month}", min_value=-2, max_value=8, value=0, step=1)
            for month in [0, 2, 3, 4, 5, 6]
        }

    st.caption("Enter the last six monthly bill amounts and payments.")
    bill_cols = st.columns(3)
    bills = {}
    for idx, month in enumerate(range(1, 7)):
        with bill_cols[(month - 1) % 3]:
            bills[f"BILL_AMT{month}"] = st.number_input(f"BILL_AMT{month}", value=0, step=100)

    payment_cols = st.columns(3)
    payments = {}
    for idx, month in enumerate(range(1, 7)):
        with payment_cols[(month - 1) % 3]:
            payments[f"PAY_AMT{month}"] = st.number_input(f"PAY_AMT{month}", min_value=0, value=0, step=100)

    submitted = st.form_submit_button("Predict")

if submitted:
    row = {
        "LIMIT_BAL": limit_bal,
        "SEX": sex,
        "EDUCATION": education,
        "MARRIAGE": marriage,
        "AGE": age,
        **pays,
        **bills,
        **payments,
    }
    input_df = pd.DataFrame([row])

    # Match the category cleanup and one-hot encoding used before model training.
    input_df["EDUCATION"] = input_df["EDUCATION"].replace({"0": "Others", "Unknown": "Others"})
    input_df["MARRIAGE"] = input_df["MARRIAGE"].replace({"0": "Other"})
    input_df = pd.get_dummies(
        input_df,
        columns=["SEX", "EDUCATION", "MARRIAGE"],
        drop_first=True,
    )
    input_df = input_df.reindex(columns=model.feature_names_in_, fill_value=0)

    probability = float(model.predict_proba(input_df)[0, 1])
    prediction = int(model.predict(input_df)[0])
    st.metric("Estimated default probability", f"{probability:.1%}")
    st.write("Model prediction:", "Default" if prediction == 1 else "No default")
    st.caption("This is a model estimate for a project demonstration, not a lending decision.")
