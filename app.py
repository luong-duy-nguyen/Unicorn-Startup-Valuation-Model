"""Unicorn Valuation Model: Streamlit app.

Run locally:  streamlit run app.py
Needs clean_data.csv in the same folder (made by analysis.ipynb).
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="Unicorn Valuation Model", layout="wide")

CAT_COLS = ["industry", "country", "continent"]
NUM_COLS = ["join_year", "years_to_unicorn", "log_funding", "num_investors"]


@st.cache_data
def load_data():
    df = pd.read_csv("clean_data.csv")
    df["log_funding"] = np.log(df["funding_b"])
    return df


@st.cache_resource
def train_model(df):
    # Same Random Forest as the notebook, trained on all rows for the app.
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("num", SimpleImputer(strategy="median", add_indicator=True), NUM_COLS),
    ])
    model = Pipeline([
        ("prep", prep),
        ("model", RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                        random_state=42, n_jobs=-1)),
    ])
    model.fit(df[CAT_COLS + NUM_COLS], np.log(df["valuation_b"]))
    return model


df = load_data()
model = train_model(df)

st.title("🦄 Unicorn Valuation Model")
st.caption(
    "Estimates what a startup that has already reached $1B+ is typically valued at, "
    f"based on {len(df):,} companies from the CB Insights unicorn list (Kaggle). "
    "Built with a Random Forest on log(valuation)."
)

tab_predict, tab_explore = st.tabs(["Predict a valuation", "Explore the data"])

# ---------------- Predict ----------------
with tab_predict:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Describe the company")
        industry = st.selectbox("Industry", sorted(df["industry"].unique()),
                                index=sorted(df["industry"].unique()).index("Fintech"))
        countries = df["country"].value_counts().index.tolist()
        country = st.selectbox("Country (small countries are grouped as Other)", countries)
        if country == "Other":
            continent = st.selectbox("Continent", sorted(df["continent"].unique()))
        else:
            continent = df.loc[df["country"] == country, "continent"].mode()[0]
            st.write(f"Continent: **{continent}**")
        year_founded = st.slider("Year founded", 2000, 2022, 2015)
        join_year = st.slider("Year it hit $1B", max(year_founded, 2007), 2022,
                              max(year_founded + 5, 2007) if year_founded + 5 <= 2022 else 2022)
        funding_m = st.number_input("Total funding raised ($M)", min_value=10, max_value=20000,
                                    value=500, step=50)
        investors = st.slider("Number of well-known investors listed", 0, 4, 3)

    row = pd.DataFrame([{
        "industry": industry, "country": country, "continent": continent,
        "join_year": join_year, "years_to_unicorn": join_year - year_founded,
        "log_funding": np.log(funding_m / 1000), "num_investors": investors,
    }])
    pred_b = float(np.exp(model.predict(row)[0]))

    with right:
        st.subheader("Estimated valuation")
        st.metric("Model estimate", f"${pred_b:,.1f}B")
        st.write(
            f"Funding multiple: **{pred_b / (funding_m / 1000):.1f}x** the money raised."
        )
        peers = df[df["industry"] == industry]["valuation_b"]
        st.write(
            f"Median {industry.lower()} unicorn in the data: **${peers.median():,.1f}B** "
            f"({len(peers)} companies)."
        )
        st.info(
            "Read this as a peer benchmark, not a price. On held-out companies a typical "
            "miss was around 1.9x (see the notebook). The data has only companies that "
            "already became unicorns, valuations are rounded to whole billions, and it has "
            "no revenue or growth figures."
        )

# ---------------- Explore ----------------
with tab_explore:
    st.subheader("Filter the unicorn list")
    c1, c2 = st.columns(2)
    pick_ind = c1.multiselect("Industries", sorted(df["industry"].unique()))
    pick_cont = c2.multiselect("Continents", sorted(df["continent"].unique()))
    view = df.copy()
    if pick_ind:
        view = view[view["industry"].isin(pick_ind)]
    if pick_cont:
        view = view[view["continent"].isin(pick_cont)]

    m1, m2, m3 = st.columns(3)
    m1.metric("Companies", f"{len(view):,}")
    m2.metric("Median valuation", f"${view['valuation_b'].median():,.1f}B" if len(view) else "n/a")
    m3.metric("Total valuation", f"${view['valuation_b'].sum():,.0f}B")

    st.write("**New unicorns per year**")
    st.bar_chart(view.groupby("join_year").size().rename("new unicorns"))

    st.write("**Funding raised vs valuation** (both in $B)")
    st.scatter_chart(view.dropna(subset=["funding_b"]), x="funding_b", y="valuation_b")

    st.write("**Top 15 by valuation**")
    st.dataframe(
        view.sort_values("valuation_b", ascending=False)
            .head(15)[["Company", "valuation_b", "industry", "country", "join_year", "funding_b"]],
        hide_index=True,
    )
