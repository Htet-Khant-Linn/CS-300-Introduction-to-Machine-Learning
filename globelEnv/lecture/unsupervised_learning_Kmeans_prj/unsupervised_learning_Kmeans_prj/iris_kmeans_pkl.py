
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import joblib
import os

# --------------------------------
# 1. Load Iris Dataset
# --------------------------------

iris = load_iris()
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# --------------------------------
# 2. Sidebar Parameters
# --------------------------------

st.sidebar.title("Parameter Interface")

feature_list = df.columns.tolist()

x_feature = st.sidebar.selectbox(
    "Select X-axis feature", feature_list
)

y_feature = st.sidebar.selectbox(
    "Select Y-axis feature", feature_list
)

k = st.sidebar.slider(
    "Number of clusters (k)", 2, 10, 3
)

cluster_choice = st.sidebar.selectbox(
    "Select cluster to view", list(range(k))
)

# --------------------------------
# 3. Train K-Means Model
# --------------------------------

kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(df)

df["cluster"] = labels

# --------------------------------
# 4. Save Model
# --------------------------------

model_file = "kmeans_model.pkl"

if st.sidebar.button("Save K-Means Model"):

    joblib.dump(kmeans, model_file)

    st.sidebar.success(
        f"Model saved as {model_file}"
    )


st.title("Iris K-Means Clustering Dashboard")

col_table, col_chart = st.columns(2)

with col_table:

    st.subheader("Cluster Data Table")

    st.write(
        df[df["cluster"] == cluster_choice]
    )

    if st.checkbox("Show full dataset"):
        st.write(df)


with col_chart:

    st.subheader("Cluster Visualization")

    fig, ax = plt.subplots()

    for c in range(k):

        c_data = df[df["cluster"] == c]

        ax.scatter(
            c_data[x_feature],
            c_data[y_feature],
            label=f"Cluster {c}"
        )

    centroids = kmeans.cluster_centers_

    xi = feature_list.index(x_feature)
    yi = feature_list.index(y_feature)

    ax.scatter(
        centroids[:, xi],
        centroids[:, yi],
        marker="X",
        s=200,
        color="black",
        label="Centroids"
    )

    ax.set_xlabel(x_feature)
    ax.set_ylabel(y_feature)
    ax.legend()

    st.pyplot(fig)


st.markdown("---")

st.header("Predict Cluster for New Iris Instance")

col1, col2 = st.columns(2)
col3, col4 = st.columns(2)

with col1:
    sepal_length = st.number_input(
        "Sepal Length (cm)", 0.0, 10.0, 5.1
    )

with col2:
    sepal_width = st.number_input(
        "Sepal Width (cm)", 0.0, 10.0, 3.5
    )

with col3:
    petal_length = st.number_input(
        "Petal Length (cm)", 0.0, 10.0, 1.4
    )

with col4:
    petal_width = st.number_input(
        "Petal Width (cm)", 0.0, 10.0, 0.2
    )

# --------------------------------
# 7. Load Saved Model and Predict
# --------------------------------

if st.button("Predict Cluster"):

    if os.path.exists(model_file):

        # Load saved model
        loaded_model = joblib.load(model_file)

        new_point = pd.DataFrame(
            [[
                sepal_length,
                sepal_width,
                petal_length,
                petal_width
            ]],
            columns=feature_list
        )

        pred_cluster = loaded_model.predict(new_point)[0]

        st.success(
            f"This new iris instance belongs to "
            f"**Cluster {pred_cluster}**"
        )

    else:

        st.error(
            "Model file not found. Please save the model first."
        )
