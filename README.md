# Unicorn Valuation Model 🦄

**Question:** Given a few public facts about a startup that has already reached a $1B+ valuation (industry, country, how fast it got there, how much it raised), what is a typical valuation for a company like it?

**Who it's for:** a VC analyst who wants a quick peer benchmark to judge whether a rumored valuation looks rich or cheap.

**Live app:** [[Streamlit link]](https://unicorn-startup-valuation.streamlit.app/)

![App screenshot: <img width="1384" height="644" alt="image" src="https://github.com/user-attachments/assets/90b26f70-1dd8-4449-95ba-05a8676204c7" />
<img width="1388" height="542" alt="image" src="https://github.com/user-attachments/assets/c008e3a1-4b97-44ea-810d-1fa31c9bc1ee" />


## Data
- Kaggle "Unicorn Companies" dataset, built from the CB Insights Global Unicorn Club list: [Kaggle link]
- 1,074 companies, 10 columns. One row = one private company valued at $1B or more (snapshot around 2022).

## Method
1. **Clean:** turned text like `$180B` and `$500M` into numbers (in $ billions), parsed join dates, built *years to unicorn* (join year minus year founded), counted listed investors, fixed duplicate industry spellings, grouped small countries as "Other".
2. **Target:** log(valuation), because valuations are very skewed (median $2B, max $180B).
3. **Features (7):** industry, country, continent, year joined, years to unicorn, log(funding raised), number of listed investors.
4. **Models:** mean baseline, Linear Regression, Random Forest (200 trees). 80/20 train/test split plus 5-fold cross-validation.
5. **App:** Streamlit app that predicts a valuation from user inputs and lets you filter and chart the list.

## Key results (held-out test set, 215 companies)
| Model | RMSE (log) | Typical miss | R² |
|---|---|---|---|
| Baseline (guess the average) | 0.851 | 2.34x | 0.00 |
| Linear Regression | 0.654 | 1.92x | 0.41 |
| **Random Forest** | **0.637** | **1.89x** | **0.44** |

- The Random Forest cut error (RMSE) by about 25% versus the baseline. 5-fold CV R² averaged 0.45 for the forest and 0.36 for linear regression.
- **Funding raised is the dominant driver** (about 71% of the forest's feature importance). Industry and speed to unicorn come next, at under 10% each.

## Limits
- **Survivorship bias:** only companies that already reached $1B are included, so the model can't say whether a startup *will* become a unicorn.
- Valuations are rounded to whole billions and come from each company's last priced round, so many are stale (2021 rounds especially).
- No revenue, growth or margin data, which is what investors actually price on. More than half the variation is unexplained.
- About 1,000 rows is a small sample.

## Files
- `analysis.ipynb`: CRISP-DM brief, cleaning, exploration, models, evaluation
- `app.py`: Streamlit app
- `data/Unicorn_Companies.csv`: raw data from Kaggle
- `data/clean_data.csv`: cleaned data used by the app
- `requirements.txt`: packages for Streamlit Community Cloud

## Run it yourself
```bash
pip install -r requirements.txt
streamlit run app.py
```
