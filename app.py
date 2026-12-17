
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Insurance Risk Analytics",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #F8F5ED;
    color: #183F32;
}
h1, h2, h3 {
    color: #183F32 !important;
    font-family: Georgia, serif;
}
[data-testid="stSidebar"] {
    background-color: #E4EBE1;
}
[data-testid="stMetric"] {
    background-color: #E4EBE1;
    padding: 20px;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("data/insurance.csv")

data = load_data()

features = ["age", "sex", "bmi", "children", "smoker", "region"]
X = data[features]
y = data["charges"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

@st.cache_resource
def train_models(X_train, y_train, X_test, y_test):
    algorithms = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            random_state=42
        )
    }

    models = {}
    results = []

    for name, algorithm in algorithms.items():
        preprocessor = ColumnTransformer(
            transformers=[
                ("categorical", OneHotEncoder(
                    handle_unknown="ignore"
                ), ["sex", "smoker", "region"])
            ],
            remainder="passthrough"
        )

        model = Pipeline([
            ("preprocessing", preprocessor),
            ("model", algorithm)
        ])

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        models[name] = model

        results.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
            "R²": r2_score(y_test, predictions)
        })

    return models, pd.DataFrame(results)

models, results = train_models(
    X_train, y_train, X_test, y_test
)

st.caption("ROBERTHA SITORUS / INDEPENDENT ACTUARIAL PROJECT")
st.title("Insurance Risk & Premium Analytics")

st.write(
    "An exploration of medical insurance costs through "
    "statistical modeling and machine learning."
)

overview, calculator, analytics, performance = st.tabs([
    "Overview",
    "Risk Calculator",
    "Data Analytics",
    "Model Performance"
])

with overview:
    st.header("Research Overview")

    a, b, c = st.columns(3)

    a.metric("Observations", f"{len(data):,}")
    b.metric("Average Charges", f"${data['charges'].mean():,.0f}")
    c.metric("Predictive Models", "3")

    st.subheader("Research Objective")

    st.write(
        "This project investigates how demographic and "
        "health-related characteristics influence medical "
        "insurance charges."
    )

    st.subheader("Methodology")

    st.write(
        "Three regression models are trained using an "
        "80% training and 20% testing split. Performance "
        "is evaluated using MAE, RMSE and R-squared."
    )

    st.subheader("Limitations")

    st.write(
        "This educational model uses a limited historical "
        "dataset. Predictions are not actual insurance "
        "quotes and should not be used for underwriting. "
        "Fairness, regulatory compliance and external "
        "validation require further investigation."
    )

with calculator:
    st.header("Medical Cost Estimator")

    left, right = st.columns(2)

    with left:
        age = st.slider("Age", 18, 64, 30)
        bmi = st.slider("BMI", 15.0, 55.0, 25.0)
        children = st.slider("Dependents", 0, 5, 0)

    with right:
        sex = st.selectbox("Recorded sex", ["female", "male"])
        smoker = st.selectbox("Smoking status", ["no", "yes"])
        region = st.selectbox(
            "Region",
            ["northeast", "northwest", "southeast", "southwest"]
        )

    selected_model = st.selectbox(
        "Prediction model",
        list(models.keys())
    )

    expense_ratio = st.slider(
        "Illustrative expense and margin ratio (%)",
        0, 40, 20
    ) / 100

    profile = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }])

    prediction = max(
        0, models[selected_model].predict(profile)[0]
    )

    premium = prediction / (1 - expense_ratio)

    a, b = st.columns(2)

    a.metric("Predicted Medical Charges", f"${prediction:,.2f}")
    b.metric("Illustrative Premium", f"${premium:,.2f}")

    st.caption(
        "Premium illustration assumes predicted charges "
        "represent expected losses. This is a simplified "
        "educational pricing scenario, not an insurance quote."
    )

with analytics:
    st.header("Exploratory Data Analysis")

    fig = px.histogram(
        data,
        x="charges",
        nbins=40,
        title="Distribution of Medical Charges",
        color_discrete_sequence=["#426B55"]
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.box(
        data,
        x="smoker",
        y="charges",
        color="smoker",
        title="Medical Charges by Smoking Status",
        color_discrete_sequence=["#426B55", "#D5A5A5"]
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.scatter(
        data,
        x="age",
        y="charges",
        color="smoker",
        title="Age and Medical Charges",
        color_discrete_sequence=["#426B55", "#D5A5A5"]
    )

    st.plotly_chart(fig, use_container_width=True)

with performance:
    st.header("Model Evaluation")

    st.dataframe(
        results.round(3),
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        results,
        x="Model",
        y="RMSE",
        title="Model Comparison: Prediction Error",
        color_discrete_sequence=["#426B55"]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.write("""
    **MAE:** Average absolute prediction error.

    **RMSE:** Prediction error that penalizes larger mistakes.

    **R²:** Proportion of observed variation explained
    by the model on the test dataset.
    """)

st.divider()
st.caption(
    "Robertha Sitorus | Independent Actuarial Analytics Project"
)
