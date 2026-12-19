
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)


st.title("🏠 House Price Prediction System")

st.write(
    "A Machine Learning application to predict house prices "
    "using Linear Regression, Decision Tree and Random Forest."
)

st.markdown("---")


# ----------------------------------
# LOAD DATASET
# ----------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("train.csv")


data = load_data()

X = data.drop("SalePrice", axis=1)


# ----------------------------------
# LOAD TRAINED MODELS
# ----------------------------------

@st.cache_resource
def load_models():

    models = {
        "Linear Regression": joblib.load(
            "models/Linear_Regression_Model.pkl"
        ),

        "Decision Tree": joblib.load(
            "models/Decision_Tree_Model.pkl"
        ),

        "Random Forest": joblib.load(
            "models/Random_Forest_Model.pkl"
        )
    }

    return models


models = load_models()


# ----------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------

st.sidebar.title("🏠 Navigation")

page = st.sidebar.radio(
    "Select a Page",
    [
        "Home",
        "House Price Prediction",
        "Model Comparison",
        "Feature Importance"
    ]
)


# ----------------------------------
# HOME PAGE
# ----------------------------------

if page == "Home":

    st.header("Welcome to House Price Prediction")

    st.write("""
    This project uses Machine Learning regression algorithms
    to estimate house prices based on different property features.

    **Algorithms used:**

    - Linear Regression
    - Decision Tree Regression
    - Random Forest Regression
    """)

    st.markdown("---")

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Houses", data.shape[0])

    col2.metric("Total Features", X.shape[1])

    col3.metric("Target Variable", "SalePrice")

    st.markdown("---")

    st.subheader("Dataset Preview")

    st.dataframe(data.head(10), use_container_width=True)

    st.subheader("House Price Distribution")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.hist(data["SalePrice"], bins=30)

    ax.set_xlabel("House Price")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of House Prices")

    st.pyplot(fig)

    plt.close(fig)


# ----------------------------------
# HOUSE PRICE PREDICTION
# ----------------------------------

elif page == "House Price Prediction":

    st.header("💰 Predict House Price")

    st.write(
        "Enter the property details below and select a "
        "machine learning model."
    )

    selected_model = st.selectbox(
        "Choose Prediction Model",
        list(models.keys())
    )

    st.markdown("---")

    st.subheader("Enter House Details")

    user_input = {}

    # Automatically create inputs for every model feature.
    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = [
        col for col in X.columns
        if col not in numeric_columns
    ]

    with st.expander("Numeric Features", expanded=True):

        for col in numeric_columns:

            median_value = X[col].median()

            if pd.isna(median_value):
                median_value = 0

            if pd.api.types.is_integer_dtype(X[col]):
                user_input[col] = st.number_input(
                    col,
                    value=int(median_value),
                    step=1,
                    key=f"num_{col}"
                )

            else:
                user_input[col] = st.number_input(
                    col,
                    value=float(median_value),
                    key=f"num_{col}"
                )

    with st.expander("Categorical Features"):

        for col in categorical_columns:

            options = (
                X[col]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            options = sorted(options)

            if len(options) > 0:

                user_input[col] = st.selectbox(
                    col,
                    options,
                    key=f"cat_{col}"
                )

            else:

                user_input[col] = ""

    st.markdown("---")

    if st.button("Predict House Price", type="primary"):

        input_df = pd.DataFrame(
            [user_input],
            columns=X.columns
        )

        prediction = models[selected_model].predict(input_df)[0]

        st.success("Prediction Completed!")

        st.metric(
            "Predicted House Price",
            f"${prediction:,.2f}"
        )

        st.info(
            f"Model Used: {selected_model}"
        )


# ----------------------------------
# MODEL COMPARISON
# ----------------------------------

elif page == "Model Comparison":

    st.header("📊 Model Performance Comparison")

    st.write(
        "Compare the performance of the three trained "
        "regression models."
    )

    comparison_file = "House_Price_Model_Comparison.csv"

    if os.path.exists(comparison_file):

        comparison = pd.read_csv(comparison_file)

        st.subheader("Performance Metrics")

        st.dataframe(
            comparison,
            use_container_width=True
        )

        # Automatically identify common metric columns.

        metric_columns = [
            col for col in comparison.columns
            if col.lower() in ["r2", "r2_score", "mae", "mse", "rmse"]
        ]

        for metric in metric_columns:

            st.subheader(f"{metric} Comparison")

            fig, ax = plt.subplots(figsize=(8, 4))

            ax.bar(
                comparison.iloc[:, 0].astype(str),
                comparison[metric]
            )

            ax.set_xlabel("Machine Learning Models")
            ax.set_ylabel(metric)
            ax.set_title(f"Model Comparison - {metric}")

            plt.xticks(rotation=15)

            st.pyplot(fig)

            plt.close(fig)

    else:

        st.warning(
            "House_Price_Model_Comparison.csv was not found. "
            "Copy this file from your Downloads folder into "
            "the main project folder."
        )


# ----------------------------------
# FEATURE IMPORTANCE
# ----------------------------------

elif page == "Feature Importance":

    st.header("📈 Feature Importance Analysis")

    st.write(
        "Discover which property features have the greatest "
        "influence on house prices."
    )

    random_forest = models["Random Forest"]

    # Find the trained estimator and preprocessing transformer.

    estimator = None
    preprocessor = None

    if hasattr(random_forest, "named_steps"):

        for step in random_forest.named_steps.values():

            if hasattr(step, "feature_importances_"):
                estimator = step

            if hasattr(step, "get_feature_names_out"):
                preprocessor = step

    if estimator is not None:

        importance = estimator.feature_importances_

        if preprocessor is not None:

            try:
                feature_names = preprocessor.get_feature_names_out()
            except Exception:
                feature_names = [
                    f"Feature {i + 1}"
                    for i in range(len(importance))
                ]

        else:

            feature_names = [
                f"Feature {i + 1}"
                for i in range(len(importance))
            ]

        feature_data = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance
        })

        feature_data = feature_data.sort_values(
            by="Importance",
            ascending=False
        )

        st.subheader("Top 15 Important Features")

        top_features = feature_data.head(15)

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.barh(
            top_features["Feature"][::-1],
            top_features["Importance"][::-1]
        )

        ax.set_xlabel("Importance Score")
        ax.set_ylabel("Features")
        ax.set_title("Random Forest Feature Importance")

        st.pyplot(fig)

        plt.close(fig)

        st.subheader("Feature Importance Table")

        st.dataframe(
            feature_data,
            use_container_width=True
        )

        csv = feature_data.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Feature Importance CSV",
            csv,
            "House_Price_Feature_Importance.csv",
            "text/csv"
        )

    else:

        st.error(
            "Could not extract feature importance from "
            "the Random Forest model."
        )


# ----------------------------------
# FOOTER
# ----------------------------------

st.markdown("---")

st.caption(
    "House Price Prediction System | "
    "Machine Learning Project | Python and Streamlit"
)
