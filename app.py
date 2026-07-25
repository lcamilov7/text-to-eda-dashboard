import streamlit as st
import pandas as pd
import json
import os
from groq import Groq

st.set_page_config(page_title="Text to EDA Dashboard", layout="wide")

st.title("Text-to-Data EDA Dashboard")
st.markdown(
    "Paste a paragraph containing figures, metrics, or tabular data. "
    "The LLM will extract structured data, display it as a table, and generate an exploratory data analysis."
)

# --- Groq client ---
api_key = os.environ.get("GROQ_API_KEY")
if not api_key:
    st.error("Environment variable `GROQ_API_KEY` not set. Please configure it and restart the app.")
    st.stop()

client = Groq(api_key=api_key)

# --- LLM helpers ---
def extract_table_from_text(text: str) -> dict:
    prompt = f"""You are a data-extraction assistant. From the text below, identify every piece of numerical or categorical
data and format it as a clean JSON table. Follow these rules strictly:

1. Return **only** valid JSON (no markdown fences, no extra commentary).
2. The JSON must have the structure:
   {{"columns": ["col1", "col2", ...], "rows": [["val1", "val2", ...], ...]}}
3. Numbers must be actual numbers (not strings). Keep currencies and percentages as numeric values
   (e.g., "$10M" becomes 10, "20%" becomes 20). Homogenize units when obvious.
4. If the text describes categories with corresponding values, place categories in the first column.
5. If there is only a single list of numbers without explicit categories, use a single column named "Value".

Text:
{text}"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    return response.choices[0].message.content


def generate_eda(df: pd.DataFrame) -> str:
    data_text = df.to_markdown(index=False)
    stats_text = df.describe(include="all").to_markdown()

    prompt = f"""You are a seasoned data analyst. Perform a thorough exploratory data analysis on the dataset below.
Structure your answer with the following sections:

1. **Dataset Overview** – what the data represents.
2. **Key Statistics** – min, max, mean, median, dispersion, etc.
3. **Patterns & Trends** – upward/downward trends, seasonality, correlations.
4. **Outliers & Anomalies** – any values that stand out.
5. **Actionable Recommendations** – concrete suggestions based on the data.

Be concise but insightful. Use bullet points where helpful.

Dataset:
{data_text}

Descriptive statistics:
{stats_text}"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return response.choices[0].message.content


# --- UI ---
text_input = st.text_area(
    "Enter text with data or figures:",
    height=200,
    placeholder=(
        "E.g.: 'In Q1 revenue was $10M with 500 new customers, Q2 $12M / 620 customers, "
        "Q3 $11.5M / 580 customers, and Q4 $15M / 720 customers.'"
    ),
)

if st.button("Extract & Analyze", type="primary", disabled=not text_input.strip()):
    # --- Extraction ---
    with st.spinner("Extracting structured data from text..."):
        raw_response = extract_table_from_text(text_input.strip())

    try:
        # Robust JSON extraction (handle optional markdown fences)
        json_str = raw_response.strip()
        if "```" in json_str:
            # Remove code fences
            json_str = json_str.split("```")[1]
            if json_str.startswith("json"):
                json_str = json_str[4:]
        json_str = json_str.strip()

        data = json.loads(json_str)
        df = pd.DataFrame(data["rows"], columns=data["columns"])

        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="ignore")

        st.subheader("Extracted Data Table")
        st.dataframe(df, use_container_width=True)

        # --- Quick visualizations ---
        st.subheader("Quick Visualizations")

        numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns.tolist()
        if numeric_cols:
            cols = st.columns(min(len(numeric_cols), 2))
            for i, ncol in enumerate(numeric_cols[:2]):
                with cols[i]:
                    chart_df = pd.DataFrame({"value": df[ncol]})
                    if len(df.columns) > 1 and df.columns[0] not in numeric_cols:
                        chart_df.index = df[df.columns[0]].astype(str)
                    if i == 0:
                        st.bar_chart(chart_df)
                    else:
                        st.line_chart(chart_df)

        # --- LLM EDA ---
        st.subheader("LLM-Powered EDA")
        with st.spinner("Generating insights..."):
            eda_report = generate_eda(df)
        st.markdown(eda_report)

        # --- Download ---
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="extracted_data.csv",
            mime="text/csv",
        )

    except (json.JSONDecodeError, KeyError) as exc:
        st.error("Could not parse the LLM response into a table. Raw response below:")
        st.text(raw_response)
        st.exception(exc)
