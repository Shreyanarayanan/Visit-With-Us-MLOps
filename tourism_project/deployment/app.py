import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
LABELS = {
    "Age": "Age", "TypeofContact": "Type of contact", "CityTier": "City tier",
    "DurationOfPitch": "Pitch duration (minutes)", "Occupation": "Occupation", "Gender": "Gender",
    "NumberOfPersonVisiting": "People visiting", "NumberOfFollowups": "Follow-ups",
    "ProductPitched": "Product pitched", "PreferredPropertyStar": "Preferred hotel stars",
    "MaritalStatus": "Marital status", "NumberOfTrips": "Trips per year", "Passport": "Has a passport",
    "PitchSatisfactionScore": "Pitch satisfaction score", "OwnCar": "Owns a car",
    "NumberOfChildrenVisiting": "Children under 5 visiting", "Designation": "Designation",
    "MonthlyIncome": "Monthly income",
}

st.set_page_config(page_title="Wellness package predictor")


@st.cache_resource
def load():
    model = joblib.load(MODEL_DIR / "best_model.joblib")
    schema = json.loads((MODEL_DIR / "schema.json").read_text())
    return model, schema


model, schema = load()
st.title("Will this customer buy the wellness package?")
st.write("Enter the customer’s details to estimate how likely a purchase is.")

with st.form("customer"):
    values = {}
    left, right = st.columns(2)
    for i, col in enumerate(schema["columns"]):
        box = left if i % 2 == 0 else right
        label = LABELS.get(col, col)
        if col in schema["categorical"]:
            values[col] = box.selectbox(label, schema["categorical"][col])
            continue
        s = schema["numeric"][col]
        low, high, mid = int(s["min"]), int(s["max"]), int(s["median"])
        if col in ("Passport", "OwnCar"):
            values[col] = int(box.selectbox(label, ["No", "Yes"], index=mid) == "Yes")
        else:
            values[col] = box.number_input(label, min_value=low, max_value=high, value=mid, step=1)
    submitted = st.form_submit_button("Predict")

if submitted:
    inputs = pd.DataFrame([values], columns=schema["columns"])
    proba = float(model.predict_proba(inputs)[0, 1])
    if proba >= 0.5:
        st.success(f"Likely to buy. Estimated score: {proba:.0%}")
    else:
        st.info(f"Unlikely to buy. Estimated score: {proba:.0%}")
    st.dataframe(inputs)
