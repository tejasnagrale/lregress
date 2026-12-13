import joblib
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="Food Delivery Late Prediction",
    page_icon="🛵",
    layout="wide",
)

MODEL_PATH = "balanced_rf_model.joblib"
DATA_PATH = "food_delivery_orders_dataset.csv"

WEATHER_OPTIONS = ["Clear", "Cloudy", "Rainy", "Stormy", "Foggy", "Windy", "Snowy"]
TRAFFIC_OPTIONS = ["Low", "Medium", "High", "Jam"]


def _build_feature_df(
    order_hour: int,
    is_weekend: int,
    order_total: float,
    distance_km: float,
    delivery_partner_experience_months: int,
    delivery_partner_rating: float,
    restaurant_preparation_time_minutes: int,
    actual_delivery_time_minutes: int,
    customer_rating: float,
    weather: str,
    traffic_level: str,
) -> pd.DataFrame:
    row = {
        "order_hour": int(order_hour),
        "is_weekend": int(is_weekend),
        "order_total": float(order_total),
        "distance_km": float(distance_km),
        "delivery_partner_experience_months": int(delivery_partner_experience_months),
        "delivery_partner_rating": float(delivery_partner_rating),
        "restaurant_preparation_time_minutes": int(restaurant_preparation_time_minutes),
        "actual_delivery_time_minutes": int(actual_delivery_time_minutes),
        "customer_rating": float(customer_rating),
    }
    for w in WEATHER_OPTIONS:
        row[f"weather_{w}"] = 1 if weather == w else 0
    for t in TRAFFIC_OPTIONS:
        row[f"traffic_level_{t}"] = 1 if traffic_level == t else 0
    return pd.DataFrame([row])


@st.cache_resource
def load_or_fallback_model(model_path: str, data_path: str):
    try:
        loaded = joblib.load(model_path)
        if hasattr(loaded, "predict"):
            return loaded, "joblib", None
        pickle_err = "Loaded object does not have a .predict() method."
    except Exception as exc:
        pickle_err = str(exc)

    try:
        df = pd.read_csv(data_path)
        important_columns = [
            "order_hour",
            "is_weekend",
            "order_total",
            "distance_km",
            "weather",
            "traffic_level",
            "delivery_partner_experience_months",
            "delivery_partner_rating",
            "restaurant_preparation_time_minutes",
            "actual_delivery_time_minutes",
            "customer_rating",
            "late_delivery",
        ]
        df = df[important_columns].dropna()
        df_encoded = pd.get_dummies(
            df,
            columns=["weather", "traffic_level"],
            drop_first=False,
            dtype=int,
        )
        X = df_encoded.drop(columns=["late_delivery"])
        y = df_encoded["late_delivery"].astype(int)

        clf = RandomForestClassifier(
            n_estimators=150,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X, y)
        return clf, "retrained_from_csv", pickle_err
    except Exception as csv_exc:
        return None, "failed", f"Joblib error: {pickle_err} | CSV fallback error: {csv_exc}"


st.title("🛵 Food Delivery Late Prediction App")
st.markdown(
    "Predict whether a food delivery order will be **late** (`late_delivery = 1`) "
    "using a balanced Random Forest classifier."
)

model, source_mode, load_note = load_or_fallback_model(MODEL_PATH, DATA_PATH)

if model is None:
    st.error("Unable to load or train the model.")
    st.markdown(
        "Place `food_delivery_orders_dataset.csv` in the same folder as `app.py` for automatic "
        "training, or re-generate `balanced_rf_model.joblib` in an environment matching "
        "your deployment runtime."
    )
    if load_note:
        st.code(load_note)
    st.stop()

if source_mode == "retrained_from_csv":
    st.info(
        "Loaded via automatic fallback: fitted directly from `food_delivery_orders_dataset.csv` "
        "because `balanced_rf_model.joblib` could not be unpickled in this runtime."
    )

st.subheader("Enter Order, Routing & Delivery Details")

col1, col2, col3 = st.columns(3)

with col1:
    order_hour = st.number_input("Order Hour (0 – 23)", min_value=0, max_value=23, value=19, step=1)
    is_weekend = st.selectbox(
        "Is Weekend",
        options=[0, 1],
        format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
        index=1,
    )
    order_total = st.number_input("Order Total", min_value=0.0, max_value=100000.0, value=450.0, step=10.0, format="%.2f")
    distance_km = st.number_input("Distance (km)", min_value=0.0, max_value=200.0, value=4.5, step=0.1, format="%.1f")

with col2:
    weather = st.selectbox("Weather", options=WEATHER_OPTIONS, index=0)
    traffic_level = st.selectbox("Traffic Level", options=TRAFFIC_OPTIONS, index=1)
    delivery_partner_experience_months = st.number_input(
        "Delivery Partner Experience (Months)", min_value=0, max_value=240, value=12, step=1
    )
    delivery_partner_rating = st.number_input(
        "Delivery Partner Rating (1.0 – 5.0)", min_value=1.0, max_value=5.0, value=4.6, step=0.1, format="%.1f"
    )

with col3:
    restaurant_preparation_time_minutes = st.number_input(
        "Restaurant Prep Time (Minutes)", min_value=0, max_value=300, value=20, step=1
    )
    actual_delivery_time_minutes = st.number_input(
        "Actual Delivery Time (Minutes)", min_value=0, max_value=500, value=42, step=1
    )
    customer_rating = st.number_input(
        "Customer Rating (1.0 – 5.0)", min_value=1.0, max_value=5.0, value=4.5, step=0.1, format="%.1f"
    )

input_df = _build_feature_df(
    order_hour=order_hour,
    is_weekend=is_weekend,
    order_total=order_total,
    distance_km=distance_km,
    delivery_partner_experience_months=delivery_partner_experience_months,
    delivery_partner_rating=delivery_partner_rating,
    restaurant_preparation_time_minutes=restaurant_preparation_time_minutes,
    actual_delivery_time_minutes=actual_delivery_time_minutes,
    customer_rating=customer_rating,
    weather=weather,
    traffic_level=traffic_level,
)

if hasattr(model, "feature_names_in_"):
    expected_cols = list(model.feature_names_in_)
    for col in expected_cols:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[expected_cols]

st.markdown("---")

if st.button("Predict Late Delivery", type="primary"):
    pred_class = int(model.predict(input_df)[0])
    res_col1, res_col2 = st.columns(2)

    with res_col1:
        if pred_class == 1:
            st.error("⚠️ Prediction: **Late Delivery (1)**")
        else:
            st.success("✅ Prediction: **On-Time Delivery (0)**")

    with res_col2:
        if hasattr(model, "predict_proba"):
            late_prob = float(model.predict_proba(input_df)[0][1])
            st.metric("Late Delivery Probability", f"{late_prob * 100:.2f}%")

    with st.expander("View Encoded Feature Input DataFrame"):
        st.dataframe(input_df, use_container_width=True)
