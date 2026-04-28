import streamlit as st
import pandas as pd

from hybrid import hybrid_recommend
from evaluation import precision_at_k, recall_at_k
from visualize import plot_similarity

st.set_page_config(page_title="Recommendation System", layout="wide")

st.title("🎬 Hybrid Recommendation System")

# Load dataset
df = pd.read_csv("dataset.csv")

# =========================
# USER INPUT
# =========================
user_id = st.selectbox("Select User ID", sorted(df["UserID"].unique()))
movie = st.selectbox("Select a Movie", sorted(df["Movie"].unique()))

# =========================
# RECOMMEND BUTTON
# =========================
if st.button("Get Recommendations"):

    recs = hybrid_recommend(user_id, movie, df)

    st.subheader("🎯 Recommended Movies")
    for i, r in enumerate(recs, 1):
        st.write(f"{i}. {r}")

    # =========================
    # EVALUATION
    # =========================
    user_movies = list(df[df["UserID"] == user_id]["Movie"])

    prec = precision_at_k(recs, user_movies)
    rec = recall_at_k(recs, user_movies)

    st.subheader("📊 Evaluation Metrics")
    st.write(f"Precision@5: {prec:.2f}")
    st.write(f"Recall@5: {rec:.2f}")

# =========================
# SIMILARITY VISUALIZATION
# =========================
st.subheader("📈 Similarity Matrix")

fig = plot_similarity(df)
st.pyplot(fig)