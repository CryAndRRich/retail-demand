import pandas as pd
import pytest
from cleaning.config import RAW
from cleaning.part_a_cleaning import normalize_holidays, clean_sales, missing_date_gaps, clean_store, impute_test_open
from cleaning.quality_checks import snake_case, dates, join_metadata, unique

@pytest.mark.parametrize('source,target', [('StateHoliday','state_holiday'),('DayOfWeek','day_of_week'),('CompetitionOpenSinceYear','competition_open_since_year'),('Promo2SinceWeek','promo2_since_week')])
def test_snake_case(source,target):
    assert snake_case(source) == target

def test_holidays():
    assert normalize_holidays(pd.Series([0,'0','a',' b ','C'])).tolist() == ['0','0','a','b','c']
    with pytest.raises(ValueError):
        normalize_holidays(pd.Series(['invalid']))

def test_dates():
    assert dates(pd.Series(['2014-01-02'])).iloc[0] == pd.Timestamp('2014-01-02')
    with pytest.raises(ValueError):
        dates(pd.Series(['2014-02-30']))

def test_closed_and_open_zero():
    raw = pd.DataFrame({'Store':[1,1], 'Date':['2014-01-01','2014-01-02'], 'DayOfWeek':[3,4], 'Open':[0,1], 'Sales':[0,0], 'StateHoliday':[0,0]})
    cleaned = clean_sales(raw)
    assert len(cleaned) == 2
    assert cleaned.demand_not_observed.tolist() == [True,False]
    assert cleaned.eligible_for_demand_training.tolist() == [False,True]
    assert cleaned.open_zero_sales.tolist() == [False,True]
    raw.loc[0,'DayOfWeek'] = 1
    with pytest.raises(ValueError, match='DayOfWeek'):
        clean_sales(raw)

def test_missing_date_scopes():
    df = pd.DataFrame({'store':[1,1,2], 'date':pd.to_datetime(['2014-01-01','2014-01-04','2014-01-01'])})
    gap = missing_date_gaps(df,'2014-01-01','2014-01-04','full')
    assert gap.missing_days.sum() == 5
    assert gap.loc[gap.store.eq(1),'missing_days'].item() == 2
    assert gap.loc[gap.store.eq(1),'start_date'].item() == '2014-01-02'

@pytest.fixture
def stores():
    return pd.read_csv(RAW / 'store.csv')

def test_distance_unique_store_median(stores):
    clean, median = clean_store(stores)
    assert median == stores.CompetitionDistance.median()
    assert clean.competition_distance_imputed.sum() == 3
    assert clean.loc[clean.competition_distance_imputed,'competition_distance'].eq(median).all()

def test_competition_year_and_unknown(stores):
    clean,_ = clean_store(stores)
    assert clean.competition_year_anomaly.sum() == 2
    assert clean.loc[clean.competition_year_anomaly,'competition_open_since_year'].isna().all()
    assert set(clean.loc[clean.competition_year_anomaly,'competition_open_since_year_original']) == {1900,1961}
    assert clean.competition_open_unknown.sum() == 356

def test_promo_structural_missingness(stores):
    clean,_ = clean_store(stores)
    structural = clean.loc[clean.promo2.eq(0)]
    assert len(structural) == 544
    assert structural[['promo2_since_week','promo2_since_year','promo_interval']].isna().all().all()
    assert not structural.promo2_applicable.any()
    assert not clean.promo2_information_invalid.any()

def test_promo_interval(stores):
    clean,_ = clean_store(stores)
    assert not clean.promo_interval.str.contains('Sept',na=False).any()
    assert clean.promo_interval.str.contains('Sep',na=False).sum() == 106

def test_test_open_historical_and_fallback():
    train = pd.DataFrame({'store':[622,622], 'day_of_week':[1,1], 'state_holiday':['0','0'], 'open':[1,1]})
    test = pd.DataFrame({'id':[5,9], 'store':[622,9999], 'date':pd.to_datetime(['2015-08-03','2015-08-02']), 'day_of_week':[1,7], 'state_holiday':['0','0'], 'open':[None,None]})
    clean,audit = impute_test_open(test,train)
    assert clean.open.tolist() == [1,0]
    assert clean.id.tolist() == [5,9]
    assert clean.open_imputed.all() and len(audit) == 2

def test_join_cardinality():
    df = pd.DataFrame({'store':[1,1,2]})
    meta = pd.DataFrame({'store':[1,2], 'state':['HE','TH']})
    assert len(join_metadata(df,meta)) == 3
    with pytest.raises(ValueError):
        join_metadata(df,pd.concat([meta,meta]))
    with pytest.raises(ValueError):
        join_metadata(df,meta.iloc[:1])

def test_duplicate_keys():
    with pytest.raises(ValueError):
        unique(pd.DataFrame({'store':[1,1]}),['store'])
