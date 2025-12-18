import streamlit as st
import pickle
import numpy as np

# Load trained SVM model
with open("svm_iris_model.pkl", "rb") as file:
    model = pickle.load(file)

st.set_page_config(page_title="Iris Flower Prediction", layout="centered")

st.title("🌸 Iris Flower Prediction (SVM)")
st.write("Enter flower measurements to predict the species")

# Input fields
sepal_length = st.number_input("Sepal Length (cm)", 0.0, 10.0, step=0.1)
sepal_width  = st.number_input("Sepal Width (cm)", 0.0, 10.0, step=0.1)
petal_length = st.number_input("Petal Length (cm)", 0.0, 10.0, step=0.1)
petal_width  = st.number_input("Petal Width (cm)", 0.0, 10.0, step=0.1)

if st.button("Predict Flower"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)

    flower_map = {
        0: "Setosa 🌼",
        1: "Versicolor 🌷",
        2: "Virginica 🌺"
    }

    st.success(f"🌟 Predicted Species: **{flower_map[prediction[0]]}**")
