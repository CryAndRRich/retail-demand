import pandas as pd
import pytest
from pathlib import Path
from uuid import uuid4
from cleaning.config import SYN

def pytest_configure(config):
    # Avoid machine-specific TEMP ACLs; each test run owns a new scratch folder.
    parent = Path(__file__).resolve().parents[1] / '.test_tmp'
    parent.mkdir(parents=True, exist_ok=True)
    config.option.basetemp = str(parent / uuid4().hex)

@pytest.fixture
def master():
    return pd.read_csv(SYN / 'category_master.csv')

@pytest.fixture
def sales():
    return pd.DataFrame({'store': [1]*4, 'category_id': ['baby_care']*4,
        'date': pd.to_datetime(['2014-01-01','2014-01-02','2014-01-04','2014-01-05']),
        'open':[1,1,0,1], 'promo':[1,1,0,0], 'discount_pct':[12.,18.,0.,0.],
        'demand_eur':[60,120,0,0], 'units_demand':[10,20,0,0],
        'stock_start':[100,90,70,70], 'units_delivered':[0]*4, 'units_sold':[10,20,0,0],
        'stock_end':[90,70,70,70], 'is_stockout':[0]*4, 'state':['HE']*4,
        'temp_c':[10.]*4, 'rain_mm':[0.]*4, 'is_rainy':[0]*4})
