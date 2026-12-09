
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from train_model import train_model
from prediction import predict_demand


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="StockSense",
    page_icon="📦",
    layout="wide"
)


# =====================================
# 2. CUSTOM DASHBOARD STYLING
# =====================================

st.markdown("""
<style>

.main {
    background-color: #f8fafc;
}

h1 {
    color: #1e3a8a;
    font-weight: 800;
}

h2, h3 {
    color: #1e40af;
}

.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 10px;
    border: 1px solid #e2e8f0;
}

[data-testid="stFileUploader"] {
    background-color: white;
    padding: 15px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# 3. APPLICATION HEADER
# =====================================

st.title("📦 StockSense")

st.subheader("AI-Powered Product Demand Prediction")

st.markdown(
    "Make smarter inventory decisions using historical sales "
    "data and Machine Learning."
)

st.divider()


# =====================================
# 4. UPLOAD SALES DATASET
# =====================================

st.header("1. Upload Sales Dataset")

uploaded_file = st.file_uploader(
    "Upload your sales CSV file",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        data = pd.read_csv(uploaded_file)

        required_columns = [
            "Date",
            "Product",
            "Units_Sold",
            "Price"
        ]

        if not all(col in data.columns for col in required_columns):

            st.error(
                "Dataset must contain Date, Product, "
                "Units_Sold and Price."
            )

            st.stop()


        # Validate dataset

        data["Date"] = pd.to_datetime(
            data["Date"],
            errors="coerce"
        )

        data["Units_Sold"] = pd.to_numeric(
            data["Units_Sold"],
            errors="coerce"
        )

        data["Price"] = pd.to_numeric(
            data["Price"],
            errors="coerce"
        )

        data = data.dropna(
            subset=required_columns
        )

        if data.empty or len(data) < 3:

            st.error(
                "Please upload at least 3 valid sales records."
            )

            st.stop()


        if (
            (data["Units_Sold"] < 0).any()
            or (data["Price"] <= 0).any()
        ):

            st.error(
                "Sales units cannot be negative "
                "and prices must be positive."
            )

            st.stop()


        data["Product"] = data["Product"].astype(str).str.strip()

        if (data["Product"] == "").any():

            st.error("Product names cannot be empty.")

            st.stop()


        st.success("Sales dataset uploaded successfully!")


        # =====================================
        # 5. DISPLAY PREVIOUS SALES
        # =====================================

        st.header("2. Previous Sales")

        st.dataframe(
            data,
            use_container_width=True
        )


        # Dashboard metrics

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Records",
            len(data)
        )

        col2.metric(
            "Total Products",
            data["Product"].nunique()
        )

        col3.metric(
            "Total Units Sold",
            int(data["Units_Sold"].sum())
        )

        st.divider()


        # =====================================
        # 6. TRAIN MACHINE LEARNING MODEL
        # =====================================

        st.header("3. Train Machine Learning Model")

        if st.button("Train Model", type="primary"):

            try:

                with st.spinner("Training ML model..."):

                    train_model(data)

                st.session_state["trained_file"] = uploaded_file.name

                st.success(
                    "Machine Learning model trained successfully!"
                )

            except Exception as e:

                st.error(f"Training failed: {e}")


        st.divider()


        # =====================================
        # 7. PREDICT FUTURE PRODUCT DEMAND
        # =====================================

        st.header("4. Predict Future Product Demand")

        if st.session_state.get("trained_file") == uploaded_file.name:

            products = sorted(
                data["Product"].unique()
            )

            selected_product = st.selectbox(
                "Select Product",
                products
            )

            product_price = float(
                data.loc[
                    data["Product"] == selected_product,
                    "Price"
                ].mean()
            )

            st.write(
                f"Average Product Price: ₹{product_price:,.2f}"
            )

            default_date = (
                data["Date"].max().to_period("M") + 1
            ).to_timestamp().date()

            prediction_date = st.date_input(
                "Select Future Prediction Month",
                value=default_date
            )


            if st.button("Predict Demand"):

                if prediction_date <= data["Date"].max().date():

                    st.warning(
                        "Please select a date after the latest sales date."
                    )

                else:

                    result = predict_demand(
                        selected_product,
                        product_price,
                        prediction_date.year,
                        prediction_date.month
                    )

                    st.session_state["prediction"] = {
                        "product": selected_product,
                        "date": prediction_date,
                        "units": result
                    }

                    st.success(
                        f"Predicted Demand: {result} units"
                    )

        else:

            st.info(
                "Please train the ML model before making predictions."
            )


        st.divider()


        # =====================================
        # 8. SALES ANALYSIS AND CHARTS
        # =====================================

        st.header("5. Sales Analysis and Prediction Charts")

        if st.session_state.get("trained_file") == uploaded_file.name:

            chart_product = st.selectbox(
                "Select Product for Chart",
                sorted(data["Product"].unique()),
                key="chart_product"
            )

            product_data = data[
                data["Product"] == chart_product
            ].sort_values("Date")


            monthly_sales = (
                product_data.groupby("Date")["Units_Sold"]
                .sum()
            )


            fig, ax = plt.subplots(figsize=(10, 5))

            ax.plot(
                monthly_sales.index,
                monthly_sales.values,
                marker="o",
                label="Previous Sales"
            )


            prediction = st.session_state.get("prediction")

            if (
                prediction
                and prediction["product"] == chart_product
            ):

                ax.scatter(
                    prediction["date"],
                    prediction["units"],
                    marker="*",
                    s=200,
                    label="Predicted Demand"
                )


            ax.set_title(
                f"Sales Analysis - {chart_product}"
            )

            ax.set_xlabel("Date")

            ax.set_ylabel("Units Sold")

            ax.legend()

            ax.grid(True)

            st.pyplot(fig)

            plt.close(fig)

        else:

            st.info(
                "Train the model to view sales charts."
            )


    except Exception as e:

        st.error(
            f"Unable to process dataset: {e}"
        )


else:

    st.info(
        "Please upload a sales CSV file to get started."
    )


# =====================================
# 9. FOOTER
# =====================================

st.divider()

st.caption(
    "StockSense | Python | Pandas | NumPy | "
    "Scikit-learn | Streamlit"
)
