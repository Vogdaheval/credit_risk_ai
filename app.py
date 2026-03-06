import streamlit as st
import pandas as pd
import joblib

#loading the model
model = joblib.load("credit_risk_model.pkl")
st.title("AI Credit Risk Scoring System")
st.write("Enter borrower information to predict credit risk.")
#Example inputs
laufzeit = st.number_input("Loan Duration (months)", 1, 72)
hoehe = st.number_input("Loan amount")
alter = st.number_input("Age")

rate = st.selectbox("Installment Rate", [1,2,3,4])
wohnzeit = st.selectbox("Years at Residence", [1,2,3,4])

#Prediction Button
if st.button("Predict Credit Risk"):
    input_dict = {
        "laufkont": 1,
        "laufzeit": laufzeit,
        "moral": 2,
        "verw": 0,
        "hoehe": hoehe,
        "sparkont": 1,
        "beszeit": 3,
        "rate": rate,
        "famges": 2,
        "buerge": 1,
        "wohnzeit": wohnzeit,
        "verm": 2,
        "alter": alter,
        "weitkred": 1,
        "wohn": 2,
        "bishkred": 1,
        "beruf": 2,
        "pers": 1,
        "telef": 1,
        "gastarb": 1,
    }
    input_data = pd.DataFrame([input_dict])
    prediction = model.predict(input_data)
    prob = model.predict_proba(input_data)[0][1]
    st.write(f"Probability of Good Credit: {prob:.2f}")
    if prediction[0] == 1:
        st.success("Low Credit Risk (Good Credit)")
    else:
        st.error("High Credit Risk (Bad Credit)")

# #full input dictionary
# import pandas as pd
# input_dict = {
#     "laufkont": laufkont,
#     "laufzeit": laufzeit,
#     "moral": moral,
#     "verw": verw,
#     "hoehe": hoehe,
#     "sparkont": sparkont,
#     "beszeit": beszeit,
#     "rate": rate,
#     "famges": famges,
#     "buerge": buerge,
#     "wohnzeit": wohnzeit,
#     "verm": verm,
#     "alter": alter,
#     "weitkred": weitkred,
#     "wohn": wohn,
#     "bishkred": bishkred,
#     "beruf": beruf,
#     "pers": pers,
#     "telef": telef,
#     "gastarb": gastarb
# }
# input_data = pd.DataFrame([input_dict])
# st.write(input_data.columns)
# prediction = model.predict(input_data)