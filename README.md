# retail-demand

Retail demand forecasting for inventory optimization (FMCG), group project for Introduction to Business Analytics.

**Business question:** how much of each product category will sell at each store over the next 14 days, and how much should each store reorder every Monday?

**Data**
- Real: Kaggle Rossmann Store Sales, daily sales of 1,115 German stores from 2013-01-01 to 2015-07-31 (`data/raw/`)
- Synthetic: 6 FMCG categories, promotions, weather, suppliers, daily stock and stockouts, built on top of the real sales (`data/synthetic/`)

## Repo layout

```
retail-demand/
├── README.md, requirements.txt
├── docs/               WORK_SPLIT.md, DATA_DICTIONARY.md, BUSINESS_UNDERSTANDING.md, figures/
├── data/
│   ├── raw/            Kaggle files + store_states.csv (never edit)
│   ├── synthetic/      generated data
│   └── processed/      cleaned data
├── data_generation/    products.py, weather.py, supply_chain.py, merge.py
├── eda/                EDA + realism check
└── cleaning/           data quality + cleaning
```

## How to run

Python 3.9 or later. From the repo root:

```bash
pip install -r requirements.txt

python data_generation/products.py        # category sales and promotions
python data_generation/weather.py         # weather per state
python data_generation/supply_chain.py    # suppliers and stock simulation
python data_generation/merge.py           # final synthetic table with errors

python -m eda.run_eda                     # EDA + realism check
```

Then run `cleaning/Cleaning.ipynb`. All scripts use seed 42, so every run gives the same files.

## Team

| Member | Name | Checkpoint 1 | Later |
|:---:|:---|:---|:---|
| 1 | Ngoc | Business understanding + weather data | Evaluation, reorder quantities, final report |
| 2 | Duong | Category sales and promotions + data dictionary | Data pipeline, monitoring data |
| 3 | Hai | Suppliers, stock simulation, final merge + repo setup | API, dashboard, deployment, monitoring |
| 4 | Duc | EDA + realism check | Dashboard charts, insight slides |
| 5 | Hieu | Data quality + cleaning | Feature engineering, models |

Tasks, file names and fixed settings: [docs/WORK_SPLIT.md](docs/WORK_SPLIT.md). Column definitions: [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md).
