import numpy as np
import pandas as pd
import pytest
from cleaning.config import KEY, SALES, INVENTORY
from cleaning.part_b_cleaning import (remove_duplicate_rows, normalize_category_labels, quarantine_conflicts,
    handle_missing_days, impute_missing_discounts, repair_negative_units, handle_stockout_days,
    validate_synthetic_data, clean_partition, reconcile)
from cleaning.mock_generator import inject_errors, simulate_inventory
from cleaning.run_part_b import select_mode
from cleaning.audit import parquet_roundtrip

def test_exact_duplicates(sales):
    clean,audit = remove_duplicate_rows(pd.concat([sales,sales.iloc[:1]],ignore_index=True))
    assert len(clean) == 4 and len(audit) == 1

def test_category_format(sales,master):
    sales.category_id = ['Baby Care','baby care ','BABY_CARE','baby-care']
    clean,audit = normalize_category_labels(sales,master)
    assert set(clean.category_id) == {'baby_care'} and len(audit) == 4

def test_unknown_category(sales,master):
    sales.loc[0,'category_id'] = 'baby_food'
    clean,_ = normalize_category_labels(sales,master)
    clean,q = quarantine_conflicts(clean,master)
    assert len(q) == 1 and len(clean) == 3
    assert q.quarantine_reason.item() == 'unknown_category'

def test_duplicates_after_normalization(sales,master):
    extra = sales.iloc[:1].copy()
    extra.category_id = 'Baby Care'
    normalized,_ = normalize_category_labels(pd.concat([sales,extra]),master)
    clean,audit = remove_duplicate_rows(normalized)
    assert len(clean) == 4 and len(audit) == 1

def test_conflicting_keys_quarantined(sales,master):
    extra = sales.iloc[:1].copy()
    extra.units_sold = 9
    clean,q = quarantine_conflicts(pd.concat([sales,extra]),master)
    assert len(q) == 2 and len(clean) == 3

def test_expected_keys_natural_gaps(sales):
    clean,audit = handle_missing_days(sales.iloc[1:],sales[SALES])
    assert len(audit) == 1 and len(clean) == 4
    assert pd.Timestamp('2014-01-03') not in set(clean.date)
    assert clean.record_incomplete.sum() == 1
    assert not audit.repaired.any()

def test_recover_missing_from_verified_sources(sales):
    states = sales[['store','state']].drop_duplicates()
    weather = sales[['state','date','temp_c','rain_mm','is_rainy']]
    clean,audit = handle_missing_days(sales.iloc[1:],sales[SALES],inventory=sales[KEY+INVENTORY],weather=weather,states=states)
    assert audit.repaired.all() and not clean.record_incomplete.any()
    assert clean.loc[clean.record_restored,'units_sold'].item() == 10

def test_missing_inventory_demand_disagreement(sales):
    inv = sales[KEY+INVENTORY+['units_demand']].copy()
    inv.loc[0,'units_demand'] = 999
    clean,audit = handle_missing_days(sales.iloc[1:],sales[SALES],inventory=inv)
    assert clean.loc[clean.record_restored,INVENTORY].isna().all().all()
    assert not audit.repaired.any()

def test_promo_only_median(sales,master):
    sales.loc[0,'discount_pct'] = np.nan
    clean,audit = impute_missing_discounts(sales,master)
    assert clean.loc[0,'discount_pct'] == 18
    assert len(audit) == 1

@pytest.mark.parametrize('category,expected',[('baby_care',15),('hair_body_care',25),('health_vitamins',7.5)])
def test_discount_fallback_percentage_units(sales,master,category,expected):
    sales.category_id = category
    sales.loc[sales.promo.eq(1),'discount_pct'] = np.nan
    clean,_ = impute_missing_discounts(sales,master)
    assert clean.loc[0,'discount_pct'] == expected

def test_nonpromo_missing_discount(sales,master):
    sales.loc[2,'discount_pct'] = np.nan
    clean,_ = impute_missing_discounts(sales,master)
    assert clean.loc[2,'discount_pct'] == 0

def test_negative_units_recovery(sales):
    sales.loc[0,'units_sold'] = -10
    clean,audit = repair_negative_units(sales)
    assert clean.loc[0,'units_sold'] == 10 and audit.repaired.all()

def test_unreliable_negative_not_clipped(sales):
    sales.loc[0,['units_sold','stock_end']] = [-10,999]
    clean,audit = repair_negative_units(sales)
    assert clean.loc[0,'units_sold'] == -10 and not audit.repaired.any()

def test_stockout_and_separate_targets(sales,master):
    sales.loc[0,['stock_start','stock_end','units_sold','is_stockout']] = [5,0,5,1]
    clean = handle_stockout_days(sales.assign(record_incomplete=False))
    assert clean.loc[0,'exclude_from_demand_training']
    assert clean.loc[0,'eligible_for_units_demand_training']
    assert clean.loc[2,'exclude_from_demand_training']
    assert not clean.loc[2,'eligible_for_units_demand_training']
    assert clean.loc[3,'genuine_zero_demand']
    assert not any(validate_synthetic_data(clean,master).values())

@pytest.mark.parametrize('column,value,check',[('stock_end',0,'inventory_balance'),('units_sold',101,'sales_above_available'),('is_stockout',1,'stockout_semantics'),('discount_pct',.1,'invalid_discount'),('open',2,'binary_open'),('units_sold',1.5,'fractional_units_sold'),('rain_mm',-1,'negative_rain_mm')])
def test_validation_catches_corruption(sales,master,column,value,check):
    sales[column] = sales[column].astype(float)
    sales.loc[0,column] = value
    assert validate_synthetic_data(sales,master)[check] > 0

def test_incomplete_excluded(sales):
    sales.loc[0,'units_sold'] = np.nan
    clean = handle_stockout_days(sales.assign(record_incomplete=[True,False,False,False]))
    assert clean.loc[0,'exclude_from_demand_training'] and not clean.loc[0,'eligible_for_units_demand_training']

def test_simulation_reproducibility_and_balance(sales,master):
    a,b = simulate_inventory(sales[SALES],master),simulate_inventory(sales[SALES],master)
    pd.testing.assert_frame_equal(a,b)
    assert (a.stock_start + a.units_delivered - a.units_sold).equals(a.stock_end)
    assert a.units_sold.le(a.stock_start+a.units_delivered).all()

def test_injection_reproducibility(sales):
    many = pd.concat([sales.assign(store=i) for i in range(1,21)],ignore_index=True)
    counts = dict(duplicate_row=2,category_label=3,missing_day=2,missing_discount=3,negative_units=2)
    a,al,am = inject_errors(many,counts)
    b,bl,bm = inject_errors(many,counts)
    pd.testing.assert_frame_equal(a,b)
    pd.testing.assert_frame_equal(am,bm)
    assert set(al) == {'error_type','rows_affected','description'}
    assert set(a) == set(sales)

def test_mode_selection(tmp_path):
    a,b = tmp_path/'raw.parquet',tmp_path/'errors.csv'
    assert select_mode('auto',a,b) == 'mock'
    with pytest.raises(FileNotFoundError):
        select_mode('real',a,b)
    a.touch()
    with pytest.raises(FileNotFoundError,match='Incomplete'):
        select_mode('auto',a,b)
    assert select_mode('mock',a,b) == 'mock'
    b.touch()
    assert select_mode('auto',a,b) == 'real'

def test_end_to_end_small_fixture(sales,master,tmp_path):
    reference = pd.concat([sales.assign(store=i) for i in range(1,21)],ignore_index=True)
    counts = dict(duplicate_row=2,category_label=3,missing_day=2,missing_discount=3,negative_units=2)
    raw,expected_log,_ = inject_errors(reference,counts)
    states = reference[['store','state']].drop_duplicates()
    weather = reference[['state','date','temp_c','rain_mm','is_rainy']].drop_duplicates()
    clean,events,q,validation = clean_partition(raw,reference[SALES],master,states,reference[KEY+INVENTORY],weather)
    assert not any(validation.values()) and q.empty
    assert len(clean) == len(reference)
    result = reconcile(events,expected_log,q)
    assert result.status.eq('PASS').all() and result.unresolved_count.sum() == 0
    assert parquet_roundtrip(clean,tmp_path/'clean.parquet',KEY) == len(reference)

def test_unresolved_quarantine_pipeline(sales,master):
    raw = sales.copy()
    raw.loc[0,['units_sold','stock_end']] = [-10,999]
    clean,events,q,validation = clean_partition(raw,sales[SALES],master,sales[['store','state']].drop_duplicates())
    assert len(q) == 1 and len(clean) == 3
    assert not events.loc[events.error_type.eq('negative_units'),'repaired'].any()
    assert not any(validation.values())

def test_schema_mismatch_fails(sales,master):
    with pytest.raises(ValueError,match='schema'):
        clean_partition(sales.drop(columns='stock_start'),sales[SALES],master,sales[['store','state']].drop_duplicates())

def test_real_mode_multiple_partitions_with_fixture(sales,master,tmp_path,monkeypatch):
    """Exercise REAL orchestration on isolated test inputs, never official data."""
    import cleaning.run_part_b as runner
    source, rawdir, out = tmp_path/'synthetic',tmp_path/'raw',tmp_path/'processed'
    source.mkdir()
    rawdir.mkdir()
    master.to_csv(source/'category_master.csv',index=False)
    reference = pd.concat([sales.assign(store=i,upstream_note='preserve') for i in range(1,31)],ignore_index=True)
    counts = dict(duplicate_row=2,category_label=3,missing_day=2,missing_discount=3,negative_units=2)
    raw,log,_ = inject_errors(reference,counts)
    raw.to_parquet(source/'sales_synthetic_raw.parquet',index=False)
    log.to_csv(source/'injected_errors.csv',index=False)
    reference[SALES].to_parquet(source/'sales_category_daily.parquet',index=False)
    reference[KEY+INVENTORY].to_parquet(source/'inventory_daily.parquet',index=False)
    reference[['state','date','temp_c','rain_mm','is_rainy']].drop_duplicates().to_parquet(source/'weather_daily.parquet',index=False)
    reference[['store','state']].drop_duplicates().to_csv(rawdir/'store_states.csv',index=False)
    for name,value in [('ROOT',tmp_path),('SYN',source),('RAW',rawdir),('OUT',out)]:
        monkeypatch.setattr(runner,name,value)
    monkeypatch.setattr(runner,'audit_charts',lambda *args,**kwargs: None)
    monkeypatch.setattr(runner,'comparison',lambda *args,**kwargs: None)
    monkeypatch.setattr(runner,'generate',lambda: (_ for _ in ()).throw(AssertionError('REAL must not generate MOCK')))
    result = runner.run('real')
    clean = pd.read_parquet(out/'sales_clean.parquet')
    assert result['mode'] == 'REAL' and len(clean) == len(reference)
    assert not clean.duplicated(KEY).any()
    assert clean.loc[~clean.record_restored,'upstream_note'].eq('preserve').all()
    assert all(row['status'] == 'PASS' for row in result['reconciliation'])

def test_discount_exact_authoritative_recovery(sales,master):
    raw = sales.copy()
    raw.loc[0,'discount_pct'] = np.nan
    clean,audit = impute_missing_discounts(raw,master,expected=sales[SALES])
    assert clean.loc[0,'discount_pct'] == 12
    assert clean.loc[0,'discount_recovery_method'] == 'authoritative_upstream'
    assert audit.reason.item() == 'authoritative_upstream'

def test_discount_rejects_mismatched_source_context(sales,master):
    raw = sales.copy()
    raw.loc[0,'discount_pct'] = np.nan
    source = sales[SALES].copy()
    source.loc[0,'units_demand'] = 999
    clean,_ = impute_missing_discounts(raw,master,expected=source)
    assert clean.loc[0,'discount_pct'] == 18
    assert clean.loc[0,'discount_recovery_method'] != 'authoritative_upstream'

def test_negative_authoritative_inventory_recovery(sales):
    raw = sales.copy()
    raw.loc[0,'units_sold'] = -10
    clean,audit = repair_negative_units(raw,sales[KEY+INVENTORY+['units_demand']])
    assert clean.loc[0,'units_sold'] == 10
    assert audit.reason.item() == 'authoritative_inventory_cross_checked'

def test_negative_inventory_disagreement_blocks_repair(sales):
    raw = sales.copy()
    raw.loc[0,'units_sold'] = -10
    inv = sales[KEY+INVENTORY].copy()
    inv.loc[0,'units_sold'] = 9
    clean,audit = repair_negative_units(raw,inv)
    assert clean.loc[0,'units_sold'] == -10
    assert not audit.repaired.any()

def test_weather_refresh_keeps_originals(sales):
    from cleaning.part_b_cleaning import align_authoritative_weather
    raw = sales.assign(record_restored=False)
    weather = sales[['state','date','temp_c','rain_mm','is_rainy']].copy()
    weather.temp_c = 11.
    clean = align_authoritative_weather(raw,weather)
    assert clean.weather_refreshed.all()
    assert clean.temp_c.eq(11).all()
    assert clean.temp_c_upstream_original.eq(10).all()
    assert raw.temp_c.eq(10).all()

def test_weather_duplicate_source_fails(sales):
    from cleaning.part_b_cleaning import align_authoritative_weather
    weather = sales[['state','date','temp_c','rain_mm','is_rainy']]
    with pytest.raises(ValueError,match='business key'):
        align_authoritative_weather(sales.assign(record_restored=False),pd.concat([weather,weather]))

def test_partial_recovery_reconciliation(sales):
    _,events = handle_missing_days(sales.iloc[1:],sales[SALES])
    log = pd.DataFrame({'error_type':['duplicate_row','category_label','missing_day','missing_discount','negative_units'],
                        'rows_affected':[0,0,1,0,0],'description':['fixture']*5})
    result = reconcile(events,log,sales.iloc[:0]).set_index('error_type')
    assert result.loc['missing_day','partially_repaired_count'] == 1
    assert result.loc['missing_day','repaired_count'] == 0
    assert result.loc['missing_day','repair_rate'] == 0
    assert result.loc['missing_day','status'] != 'PASS'

def test_streaming_median_exact_even_sample(master,tmp_path):
    from cleaning.real_validation import streaming_discount_medians
    path = tmp_path/'discounts.parquet'
    pd.DataFrame({'category_id':['Baby Care','baby_care','baby_care','baby_care'],
                  'promo':[1,1,0,1],'discount_pct':[12.,18.,0.,999.]}).to_parquet(path,index=False)
    medians = streaming_discount_medians(path,master)
    assert medians['baby_care'] == 15.
    assert medians['health_vitamins'] == 7.5

def test_mock_inventory_respects_closed_day_delivery_contract(master):
    days = pd.date_range('2014-01-01',periods=140)
    open_ = (days.dayofweek != 6).astype(int)
    sales = pd.DataFrame({'store':1,'category_id':'health_vitamins','date':days,'open':open_,
                         'promo':0,'discount_pct':0.,'units_demand':100*open_,'demand_eur':800*open_})
    inventory = simulate_inventory(sales,master)
    assert inventory.loc[inventory.open.eq(0),'units_delivered'].eq(0).all()
    assert inventory.units_delivered.sum() > 0
    assert inventory.stock_start.iloc[1:].reset_index(drop=True).equals(inventory.stock_end.iloc[:-1].reset_index(drop=True))
