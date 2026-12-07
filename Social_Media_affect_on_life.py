
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(
    page_title="Social Media Impact on Life",
    page_icon="📊",
    layout="wide"
)

st.title("Social Media Impact on Life")
st.write("Explore social media usage, lifestyle patterns, and academic performance.")

uploaded_file = st.sidebar.file_uploader(
    "Upload your dataset",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    try:
        df = pd.read_csv("Social_media_impact_on_life.csv")
    except FileNotFoundError:
        st.info("Upload your CSV file using the sidebar to get started.")
        st.stop()

df = df.dropna(subset=["Academic_Performance_GPA"]).reset_index(drop=True)

st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    ["Overview", "Data Exploration", "Relationships", "GPA Prediction"]
)

if page == "Overview":

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Observations", len(df))
    col2.metric("Variables", len(df.columns))
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Dataset Preview")
    st.dataframe(df, use_container_width=True)

    st.subheader("Descriptive Statistics")
    st.dataframe(df.describe(include="all").T, use_container_width=True)

    st.subheader("Missing Values")
    missing = df.isnull().sum()
    st.bar_chart(missing[missing > 0])

elif page == "Data Exploration":

    st.header("Interactive Data Exploration")

    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

    if numeric_columns:

        selected_column = st.selectbox(
            "Select a variable",
            numeric_columns
        )

        st.subheader(f"Distribution of {selected_column}")

        fig, ax = plt.subplots()

        sns.histplot(
            df[selected_column].dropna(),
            kde=True,
            ax=ax
        )

        ax.set_xlabel(selected_column)
        ax.set_ylabel("Frequency")

        st.pyplot(fig)

        st.subheader("Boxplot")

        fig, ax = plt.subplots()

        sns.boxplot(
            x=df[selected_column],
            ax=ax
        )

        st.pyplot(fig)

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    if categorical_columns:

        selected_category = st.selectbox(
            "Select a categorical variable",
            categorical_columns
        )

        st.subheader(f"Counts for {selected_category}")

        st.bar_chart(df[selected_category].value_counts())

elif page == "Relationships":

    st.header("Explore Relationships")

    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

    if len(numeric_columns) >= 2:

        x_column = st.selectbox(
            "X Axis",
            numeric_columns,
            index=0
        )

        y_column = st.selectbox(
            "Y Axis",
            numeric_columns,
            index=min(1, len(numeric_columns) - 1)
        )

        fig, ax = plt.subplots()

        sns.scatterplot(
            data=df,
            x=x_column,
            y=y_column,
            ax=ax
        )

        st.pyplot(fig)

        st.subheader("Correlation Matrix")

        fig, ax = plt.subplots(figsize=(10, 7))

        sns.heatmap(
            df[numeric_columns].corr(),
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            ax=ax
        )

        st.pyplot(fig)

elif page == "GPA Prediction":

    st.header("Academic Performance Prediction")

    target = "Academic_Performance_GPA"

    if target not in df.columns:
        st.error("The GPA column was not found.")
        st.stop()

    features = [
        "Daily_Usage_Hours",
        "Sleep_Duration_Hours",
        "Perceived_Stress_Score"
    ]

    features = [
        column for column in features
        if column in df.columns
    ]

    if len(features) < 1:
        st.error("No suitable predictors were found.")
        st.stop()

    model_data = df[features + [target]].dropna(
        subset=[target]
    )

    X = model_data[features]
    y = model_data[target]

    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_features:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    preprocessing = ColumnTransformer(transformers)

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            random_state=42
        ))
    ])

    if len(model_data) < 10:
        st.warning("At least 10 observations are recommended.")
        st.stop()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    col1, col2 = st.columns(2)

    col1.metric(
        "Test R²",
        round(r2_score(y_test, predictions), 3)
    )

    col2.metric(
        "Test RMSE",
        round(np.sqrt(mean_squared_error(y_test, predictions)), 3)
    )

    st.subheader("Enter Student Characteristics")

    user_inputs = {}

    for feature in features:

        if feature in numeric_features:

            user_inputs[feature] = st.slider(
                feature,
                float(X[feature].min()),
                float(X[feature].max()),
                float(X[feature].median())
            )

        else:

            user_inputs[feature] = st.selectbox(
                feature,
                X[feature].dropna().unique()
            )

    if st.button("Predict Academic GPA"):

        input_df = pd.DataFrame([user_inputs])

        predicted_gpa = model.predict(input_df)[0]

        st.success(
            f"Predicted Academic GPA: {predicted_gpa:.2f}"
        )

        st.caption(
            "This is an exploratory machine-learning estimate, "
            "not a causal conclusion."
        )
