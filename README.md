# Unicorn Valuation Model

A peer-benchmark model that estimates the valuation of a $1B+ private startup from its industry, country, speed to unicorn status and capital raised.

**Live app:** [unicorn-startup-valuation.streamlit.app](https://unicorn-startup-valuation.streamlit.app/)

<img width="1384" alt="Streamlit app screenshot" src="https://github.com/user-attachments/assets/90b26f70-1dd8-4449-95ba-05a8676204c7" />

## Question

Given a few public facts about a startup that has already reached a $1B+ valuation (industry, country, how fast it got there, how much it raised), what is a typical valuation for a company like it?

**Intended user:** a VC analyst who wants a quick peer benchmark to judge whether a rumored valuation looks rich or cheap.

## Data

- Kaggle [Unicorn Companies](https://www.kaggle.com/datasets/adilshamim8/startup-growth-and-investment-data) dataset, compiled from the [CB Insights Global Unicorn Club](https://www.cbinsights.com/research-unicorn-companies) list.
- 1,074 companies, 10 columns. One row is one private company valued at $1B or more (snapshot around 2022).

## Method

1. **Clean:** converted text such as `$180B` and `$500M` to numbers (in $ billions), parsed join dates, built *years to unicorn* (join year minus year founded), counted listed investors, merged duplicate industry spellings, and grouped countries outside the top 10 as "Other".
2. **Target:** log(valuation), because valuations are highly skewed (median $2B, max $180B).
3. **Features (7):** industry, country, continent, year joined, years to unicorn, log(funding raised), number of listed investors.
4. **Models:** mean baseline, Linear Regression, Random Forest (200 trees), compared on an 80/20 train/test split with 5-fold cross-validation.
5. **App:** a Streamlit app that predicts a valuation from user inputs and lets you filter and chart the list.

## Key results (held-out test set, 215 companies)

| Model | RMSE (log) | Typical miss | R² |
|---|---|---|---|
| Baseline (predict the mean) | 0.851 | 2.34x | 0.00 |
| Linear Regression | 0.655 | 1.92x | 0.41 |
| **Random Forest** | **0.637** | **1.89x** | **0.44** |

- The Random Forest cut error (RMSE) by about 25% versus the baseline. 5-fold CV R² averaged 0.45 for the forest and 0.36 for Linear Regression.
- **Funding raised is the dominant driver**, at about 71% of the forest's feature importance. Years to unicorn (8%) and industry (7%) come next.

## Limitations

- **Survivorship bias:** only companies that already reached $1B are included, so the model cannot say whether a startup *will* become a unicorn.
- Valuations are rounded to whole billions and come from each company's last priced round, so many are stale (2021 rounds especially).
- No revenue, growth or margin data, which is what investors actually price on. More than half the variation is unexplained.
- About 1,000 rows is a small sample.

## Repository structure

```
├── analysis.ipynb          # project brief (CRISP-DM), cleaning, EDA, modeling, evaluation
├── app.py                  # Streamlit app
├── Unicorn_Companies.csv   # raw data
├── clean_data.csv          # cleaned table used by the app
└── requirements.txt        # dependencies for Streamlit Community Cloud
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To reproduce the analysis, open [`analysis.ipynb`](analysis.ipynb) in Jupyter or Google Colab.
