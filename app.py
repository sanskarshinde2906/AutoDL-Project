import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from src.data_preprocessing import data_understanding


st.title("AutoML / AutoDL – Data Understanding Step")

uploaded_file = st.file_uploader(
    "Upload your dataset (.csv or .xlsx)",
    type=["csv", "xlsx"]
)

target_column = st.text_input("Enter target column name")

if uploaded_file is not None and target_column != "":

    # File type check
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    elif uploaded_file.name.endswith(".xlsx"):
        df = pd.read_excel(uploaded_file)
    else:
        st.error("Unsupported file format")
        st.stop()

    if st.button("Run Data Understanding"):

        try:
            cleaned_df, summary, missing_report, extra_info = data_understanding(
                df, target_column
            )

            st.success("✅ Data Understanding Completed")

            # ---------------- SUMMARY ----------------
            st.subheader("📌 Dataset Summary")
            st.json(summary)

            # ---------------- SHAPE ----------------
          

            # ---------------- MISSING VALUES ----------------
            st.subheader("🧩 Missing Value Report (%)")
            st.dataframe(missing_report)

            # ---------------- EXTRA INFO ----------------
            st.subheader("⚙️ Feature Quality Info")

            st.write("Dropped Columns (>70% missing):", extra_info["dropped_columns"])
            st.write('Numerical Columns Description:', extra_info["numerical_description"])
            
            st.write("Constant Columns:", extra_info["constant_columns"])
            st.write("High Cardinality Columns:", extra_info["high_cardinality_columns"])
            st.write("Shape before cleaning:", df.shape)
            st.write("Shape after cleaning:", cleaned_df.shape)

            # ---------------- CLEANED DATA ----------------
            st.subheader("🧼 Cleaned Data Preview")
            st.dataframe(cleaned_df.head())

            # ---------------- PIE CHARTS ----------------
            st.subheader("📊 Categorical Columns Distribution")

            cat_value_counts = extra_info["categorical_value_counts"]

            if len(cat_value_counts) == 0:
                st.info("No categorical columns suitable for pie chart.")
            else:
                for col, value_counts in cat_value_counts.items():
                    st.markdown(f"**{col}**")

                    fig, ax = plt.subplots()
                    ax.pie(
                        value_counts.values,
                        labels=value_counts.index,
                        autopct="%1.1f%%",
                        startangle=90
                    )
                    ax.axis("equal")

                    st.pyplot(fig)

        except Exception as e:
            st.error(str(e))
