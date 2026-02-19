import streamlit as st
import pandas as pd
import joblib

st.title("Wine Cluster App (DBSCAN)")

# Load model
model = joblib.load("dbscan_model.pkl")

st.header("Enter Wine Features")

alcohol = st.number_input("Alcohol", value=13.0)
malic_acid = st.number_input("Malic Acid", value=2.0)
ash = st.number_input("Ash", value=2.3)
ash_alcanity = st.number_input("Ash Alcanity", value=19.0)
magnesium = st.number_input("Magnesium", value=100.0)
total_phenols = st.number_input("Total Phenols", value=2.2)
flavanoids = st.number_input("Flavanoids", value=2.0)
nonflavanoid_phenols = st.number_input("Nonflavanoid Phenols", value=0.3)
proanthocyanins = st.number_input("Proanthocyanins", value=1.5)
color_intensity = st.number_input("Color Intensity", value=5.0)
hue = st.number_input("Hue", value=1.0)
od280 = st.number_input("OD280", value=2.6)
proline = st.number_input("Proline", value=700.0)

if st.button("Find Cluster"):

    input_data = pd.DataFrame([[
        alcohol, malic_acid, ash, ash_alcanity, magnesium,
        total_phenols, flavanoids, nonflavanoid_phenols,
        proanthocyanins, color_intensity, hue, od280, proline
    ]])

    # DBSCAN has no predict, so we re-fit
    cluster = model.fit_predict(input_data)[0]

    if cluster == -1:
        st.error("Noise (Outlier)")
    else:
        st.success(f"Cluster: {cluster}")