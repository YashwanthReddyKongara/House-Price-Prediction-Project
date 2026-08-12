import streamlit as st
import pandas as pd
import joblib

# ---------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("house_price_prediction_model.pkl")


model = load_model()

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------

st.title("🏠 House Price Prediction")
st.write(
    "Enter the details of a house to estimate its price using "
    "a Machine Learning model."
)

st.divider()

# ---------------------------------------------------
# INPUT SECTION
# ---------------------------------------------------

st.subheader("🏡 Enter House Details")

col1, col2, col3 = st.columns(3)

with col1:
    area = st.number_input(
        "Area",
        min_value=100,
        max_value=50000,
        value=5000,
        step=100
    )

    bedrooms = st.number_input(
        "Bedrooms",
        min_value=1,
        max_value=10,
        value=3,
        step=1
    )

    bathrooms = st.number_input(
        "Bathrooms",
        min_value=1,
        max_value=10,
        value=2,
        step=1
    )

    stories = st.number_input(
        "Stories",
        min_value=1,
        max_value=10,
        value=2,
        step=1
    )


with col2:

    mainroad = st.selectbox(
        "Main Road",
        ["yes", "no"]
    )

    guestroom = st.selectbox(
        "Guest Room",
        ["yes", "no"]
    )

    basement = st.selectbox(
        "Basement",
        ["yes", "no"]
    )

    hotwaterheating = st.selectbox(
        "Hot Water Heating",
        ["yes", "no"]
    )


with col3:

    airconditioning = st.selectbox(
        "Air Conditioning",
        ["yes", "no"]
    )

    parking = st.number_input(
        "Parking Spaces",
        min_value=0,
        max_value=10,
        value=2,
        step=1
    )

    prefarea = st.selectbox(
        "Preferred Area",
        ["yes", "no"]
    )

    furnishingstatus = st.selectbox(
        "Furnishing Status",
        [
            "furnished",
            "semi-furnished",
            "unfurnished"
        ]
    )

# ---------------------------------------------------
# PREDICTION
# ---------------------------------------------------

st.divider()

if st.button(
    "🔮 Predict House Price",
    use_container_width=True
):

    input_data = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "mainroad": mainroad,
        "guestroom": guestroom,
        "basement": basement,
        "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning,
        "parking": parking,
        "prefarea": prefarea,
        "furnishingstatus": furnishingstatus
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction Generated!")

    st.metric(
        label="Estimated House Price",
        value=f"{prediction:,.2f}"
    )

    st.write("### 🧾 House Details")

    display_data = input_data.T
    display_data.columns = ["Value"]

    st.dataframe(
        display_data,
        use_container_width=True
    )