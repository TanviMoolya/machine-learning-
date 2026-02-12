
import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_excel("data sets for ml project.xlsx")

# Encoding
le1 = LabelEncoder()
le2 = LabelEncoder()
le3 = LabelEncoder()

df['Digital Banking Usage Frequency'] = le1.fit_transform(df['Digital Banking Usage Frequency'])
df['Issue Resolution Satisfaction'] = le2.fit_transform(df['Issue Resolution Satisfaction'])
df['Recommendation Likelihood'] = le3.fit_transform(df['Recommendation Likelihood'])

X = df[['Age',
        'Digital Banking Usage Frequency',
        'Issue Resolution Satisfaction',
        'Services Used']]

y = df['Recommendation Likelihood']

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

# UI
st.title("🏦 Bank Customer Recommendation Prediction System")

st.write("Predict whether a customer will recommend the bank based on their profile and satisfaction level.")

age = st.number_input("Age", 18, 100)

usage = st.selectbox("Digital Banking Usage Frequency",
                     ["Daily", "Weekly", "Monthly", "Rarely"])

issue = st.selectbox("Issue Resolution Satisfaction",
                     ["Satisfied", "Neutral", "Unsatisfied"])

services_used = st.slider("Services Used", 1, 5)

if st.button("Predict Recommendation"):

    usage_encoded = le1.transform([usage])[0]
    issue_encoded = le2.transform([issue])[0]

    input_data = pd.DataFrame(
        [[age, usage_encoded, issue_encoded, services_used]],
        columns=X.columns
    )

    prediction = model.predict(input_data)
    result = le3.inverse_transform(prediction)[0]

    st.success(f"Prediction: Customer will likely '{result}' recommend the bank.")
