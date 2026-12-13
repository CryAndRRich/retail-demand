"""Full Rossmann cleaning; no observations or unknown targets are invented."""
import time
import numpy as np
import pandas as pd

from .config import RAW, OUT, ROOT
from .audit import Audit, dump, parquet_roundtrip
from .quality_checks import normalize_columns, dates, unique, join_metadata, profile, snake_case
from .visualization import audit_charts, comparison


def normalize_holidays(values):
    result = values.astype('string').str.strip().str.lower().replace({'0.0': '0'})
    if not result.isin(['0', 'a', 'b', 'c']).all():
        raise ValueError('Invalid StateHoliday label')
    return result


def clean_sales(df):
    df = normalize_columns(df).copy()
    df['date'] = dates(df.date)
    df['state_holiday'] = normalize_holidays(df.state_holiday)
    unique(df, ['store', 'date'])
    if not df.day_of_week.eq(df.date.dt.dayofweek + 1).all():
        raise ValueError('DayOfWeek disagrees with Date')
    if 'sales' in df:
        df['demand_not_observed'] = df.open.eq(0)
        df['open_zero_sales'] = df.open.eq(1) & df.sales.eq(0)
        df['eligible_for_demand_training'] = df.open.eq(1) & df.sales.ge(0) & df.sales.notna()
    return df


def missing_date_gaps(df, start, end, scope):
    calendar = pd.date_range(start, end)
    rows = []
    for store, group in df.groupby('store', observed=True):
        absent = calendar.difference(pd.DatetimeIndex(group.date))
        if not len(absent):
            continue
        breaks = np.r_[True, np.diff(absent.values).astype('timedelta64[D]').astype(int) > 1]
        for block in np.split(absent, np.where(breaks)[0][1:]):
            rows.append({'scope': scope, 'store': store, 'start_date': block[0].strftime('%Y-%m-%d'),
                         'end_date': block[-1].strftime('%Y-%m-%d'), 'missing_days': len(block),
                         'classification': 'historical_unobserved; no zero fill'})
    return pd.DataFrame(rows, columns=['scope', 'store', 'start_date', 'end_date', 'missing_days', 'classification'])


def clean_store(df):
    df = normalize_columns(df).copy()
    unique(df, ['store'])
    df['competition_distance_imputed'] = df.competition_distance.isna()
    median = float(df.competition_distance.median())
    df['competition_distance'] = df.competition_distance.fillna(median)
    df['competition_open_since_year_original'] = df.competition_open_since_year.astype('Int64')
    df['competition_open_since_month_original'] = df.competition_open_since_month.astype('Int64')
    df['competition_year_anomaly'] = df.competition_open_since_year.isin([1900, 1961])
    df['competition_open_invalid'] = ((df.competition_open_since_month.notna() & ~df.competition_open_since_month.between(1, 12)) |
                                      (df.competition_open_since_year.notna() & ~df.competition_open_since_year.between(1900, 2100)) |
                                      (df.competition_open_since_month.isna() ^ df.competition_open_since_year.isna()))
    bad = df.competition_year_anomaly | df.competition_open_invalid
    df.loc[bad, ['competition_open_since_month', 'competition_open_since_year']] = np.nan
    df['competition_open_unknown'] = df.competition_open_since_year.isna() | df.competition_open_since_month.isna()
    df['promo2_applicable'] = df.promo2.eq(1)
    df['promo_interval'] = df.promo_interval.astype('string').str.replace('Sept', 'Sep', regex=False)
    months = {'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'}
    valid_interval = df.promo_interval.map(lambda x: set(x.split(',')).issubset(months) if pd.notna(x) else False)
    df['promo2_information_invalid'] = (df.promo2.eq(1) & (~df.promo2_since_week.between(1, 53) | ~df.promo2_since_year.between(1900, 2100) | ~valid_interval)) | (df.promo2.eq(0) & df[['promo2_since_week', 'promo2_since_year', 'promo_interval']].notna().any(axis=1))
    for col in ['competition_open_since_month', 'competition_open_since_year', 'promo2_since_week', 'promo2_since_year']:
        df[col] = df[col].astype('Int64')
    return df, median


def impute_test_open(test, train):
    test = test.copy()
    test['open_imputed'] = test.open.isna()
    test['open_imputation_method'] = 'observed'
    audit = []
    # Only missing test rows; majority vote uses training observations, never future targets.
    for i in test.index[test.open_imputed]:
        row = test.loc[i]
        candidates = train.loc[train.store.eq(row.store)]
        value, method, support = None, '', 0
        for columns in [['day_of_week', 'state_holiday'], ['day_of_week']]:
            subset = candidates
            for col in columns:
                subset = subset.loc[subset[col].eq(row[col])]
            if len(subset):
                value = int(subset.open.mean() > .5)
                method, support = 'historical_store_' + '_'.join(columns), len(subset)
                break
        if value is None:
            value = int(row.day_of_week != 7 and row.state_holiday == '0')
            method = 'fallback_closed_sunday_or_state_holiday'
        test.loc[i, ['open', 'open_imputation_method']] = [value, method]
        audit.append({'id': row.id, 'store': row.store, 'date': row.date, 'inferred_open': value, 'method': method, 'historical_support': support})
    test['open'] = test.open.astype('int8')
    return test, pd.DataFrame(audit)


def validate_a(df, training=True):
    checks = {'duplicate_keys': int(df.duplicated(['store', 'date']).sum()), 'invalid_dates': int(df.date.isna().sum()),
              'day_of_week': int(df.day_of_week.ne(df.date.dt.dayofweek + 1).sum()),
              'holiday_labels': int((~df.state_holiday.isin(['0', 'a', 'b', 'c'])).sum())}
    for col in ['open', 'promo', 'school_holiday', 'promo2']:
        if col in df:
            checks[f'invalid_{col}'] = int((~df[col].isin([0, 1])).sum())
    for col, allowed in [('store_type', list('abcd')), ('assortment', list('abc'))]:
        if col in df:
            checks[f'invalid_{col}'] = int((~df[col].isin(allowed)).sum())
    if 'competition_distance' in df:
        checks['invalid_distance'] = int((df.competition_distance.isna() | df.competition_distance.lt(0)).sum())
        checks['invalid_promo2_information'] = int(df.promo2_information_invalid.sum())
    if training:
        for col in ['sales', 'customers']:
            checks[f'invalid_{col}'] = int((df[col].isna() | df[col].lt(0)).sum())
        checks['closed_positive_sales'] = int((df.open.eq(0) & df.sales.ne(0)).sum())
        checks['incorrect_eligibility'] = int(df.eligible_for_demand_training.ne(df.open.eq(1) & df.sales.ge(0)).sum())
    return checks


def run():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    fig = ROOT / 'cleaning/figures/part_a'
    print('Part A: reading full Rossmann inputs', flush=True)
    inputs = {n: pd.read_csv(RAW / f'{n}.csv', low_memory=False) for n in ['train', 'test', 'store', 'store_states', 'sample_submission']}
    keys = {'train': ['Store', 'Date'], 'test': ['Store', 'Date'], 'store': ['Store'], 'store_states': ['Store'], 'sample_submission': ['Id']}
    profiles = [r for n, df in inputs.items() for r in profile(df, n, keys[n])]
    pd.DataFrame(profiles).to_csv(OUT / 'part_a_initial_profile.csv', index=False)
    counts = {n: len(df) for n, df in inputs.items()}
    expected = dict(train=1017209, test=41088, store=1115, store_states=1115, sample_submission=41088)
    if counts != expected:
        raise ValueError(f'Input counts differ from project specification: {counts}')
    if not inputs['test'].Id.equals(inputs['sample_submission'].Id):
        raise ValueError('Submission IDs differ from test IDs')
    raw_store = normalize_columns(inputs['store'])
    train, test = clean_sales(inputs['train']), clean_sales(inputs['test'])
    before_checks = {'train': validate_a(train), 'test': validate_a(test, False)}
    duplicate_before = sum(int(frame.duplicated(keys[name]).sum()) for name, frame in inputs.items())
    orphan_before = int((~train.store.isin(raw_store.store)).sum() + (~test.store.isin(raw_store.store)).sum())
    missing_required_before = int(raw_store.competition_distance.isna().sum() + test.open.isna().sum())
    test_open_missing_before = int(test.open.isna().sum())
    for frame, lower, upper in [(train, '2013-01-01', '2015-07-31'), (test, '2015-08-01', '2015-09-17')]:
        if not frame.date.between(lower, upper).all():
            raise ValueError('Dates outside documented historical/test coverage')
    quantiles = train.sales.quantile([.25, .75])
    high_threshold = float(quantiles.loc[.75] + 1.5 * (quantiles.loc[.75] - quantiles.loc[.25]))
    potential_outliers = int(train.sales.gt(high_threshold).sum())
    dump(OUT / 'rossmann_potential_anomalies.json', {'sales_iqr_upper_threshold': high_threshold, 'high_sales_rows': potential_outliers,
         'decision':'Retain high sales; a global IQR threshold ignores store size, promotions and holidays and is not evidence of corruption.',
         'top_sales_observations':train.nlargest(10,'sales')[['store','date','sales','promo','state_holiday']].to_dict('records')})
    store, median = clean_store(inputs['store'])
    states = normalize_columns(inputs['store_states'])
    unique(states, ['store'])
    store = join_metadata(store, states)
    test, open_audit = impute_test_open(test, train)
    open_audit.to_csv(OUT / 'rossmann_test_open_audit.csv', index=False)
    gaps = pd.concat([missing_date_gaps(train, '2014-07-01', '2014-12-31', 'specified_2014_h2'),
                      missing_date_gaps(train, '2013-01-01', '2015-07-31', 'full_history')], ignore_index=True)
    gaps.to_csv(OUT / 'rossmann_missing_date_gaps.csv', index=False)
    store.loc[store.competition_year_anomaly | store.competition_distance_imputed | store.competition_open_invalid].to_csv(OUT / 'rossmann_store_audit.csv', index=False)
    log = Audit()
    naming_sources = ['train', 'test', 'store', 'store_states']
    non_snake_names = sum(col != snake_case(col) for name in naming_sources for col in inputs[name].columns)
    log.add('A01', 'StateHoliday and source column names', 'Validate string holiday labels 0/a/b/c; convert CamelCase to snake_case in train/test/store/state tables', sum(len(inputs[name]) for name in naming_sources),
            {'holiday_dtype':str(inputs['train'].StateHoliday.dtype), 'non_snake_source_columns':non_snake_names},
            {'holiday_dtype':'string', 'non_snake_source_columns':0},
            'Affected count is source-row occurrences across four tables. CSV type inference is parser-dependent; 131072 is not a reproducible corruption count.',
            ([len(train) + len(test), non_snake_names], [0, 0], ['Holiday rows without explicit StringDtype', 'Source columns not in snake_case']))
    log.add('A02', 'Date parsing', 'Parse exact ISO dates; reject invalid dates', len(train) + len(test), 'text', 'datetime64', 'Date semantics and weekday validation', ([len(train) + len(test)], [0], ['Dates stored as text']))
    closed = int(train.demand_not_observed.sum())
    zero = int(train.open_zero_sales.sum())
    log.add('A03', 'Closed days with zero sales', 'Preserve rows; mark demand unobserved and training ineligible', closed, closed, closed, 'Sales during closure do not measure demand', ([closed], [0], ['Closed rows eligible without filtering / after filtering']))
    log.add('A04', 'Open days with zero sales', 'Preserve as potentially valid zero sales', zero, zero, zero, 'No evidence supports replacing or deleting observations')
    g = gaps.groupby('scope').missing_days.sum().to_dict()
    log.add('A05', 'Missing dates: two independent scopes', 'Audit intervals; do not fill sales', int(g.get('full_history', 0)), g, g, 'Natural gaps remain unobserved', ([g.get('specified_2014_h2', 0), g.get('full_history', 0)], [g.get('specified_2014_h2', 0), g.get('full_history', 0)], ['2014 Jul-Dec missing days', 'Full history missing days']))
    n = int(store.competition_distance_imputed.sum())
    log.add('A06', 'Missing competition distance (stores)', 'Median across unique stores; add flag', n, n, 0, f'Median={median} metres; avoids sales-row weighting')
    n = int(raw_store.competition_open_since_year.isna().sum())
    log.add('A07', 'Unknown competition opening dates (stores)', 'Keep nullable month/year and unknown flag', n, n, n, 'Missing knowledge cannot be inferred reliably')
    n = int(store.competition_year_anomaly.sum())
    log.add('A08', 'Suspicious competition years (stores)', '1900/1961 -> unknown month and year; preserve originals', n, n, 0, 'WORK_SPLIT marks these suspicious; no reliable correction available')
    n = int(store.promo2.eq(0).sum())
    log.add('A09', 'Promo2 structural missingness (stores)', 'Preserve not-applicable values and applicability flag', n, n, n, 'Non-participants do not have a promotion start date')
    n = int(raw_store.promo_interval.astype('string').str.contains('Sept', na=False).sum())
    log.add('A10', 'PromoInterval spelling (stores)', 'Sept -> Sep; validate month tokens', n, n, 0, 'Equivalent month abbreviation; same schedule')
    n = int(test.open_imputed.sum())
    log.add('A11', 'Missing test Open', 'Historical store weekday/holiday majority; deterministic fallback', n, n, 0, 'Uses training opening patterns, never future Sales')
    train = join_metadata(train, store)
    test = join_metadata(test, store)
    validation = {'train': validate_a(train), 'test': validate_a(test, False)}
    if any(v for result in validation.values() for v in result.values()):
        raise ValueError(f'Part A validation failed: {validation}')
    log.add('A12', 'Duplicate, domain and integrity checks', 'Unique keys and validated many-to-one joins; fail on invalid values', 0, 0, 0, 'Joins preserve row count; no duplicate or invalid observations found')
    log.frame().to_csv(OUT / 'cleaning_log.csv', index=False)
    log.frame().to_csv(OUT / 'cleaning_log_part_a.csv', index=False)
    dimension_rows = [
        ('accuracy', 'Agreement with reality', 'Closed positive sales; weekday proxy', before_checks['train']['closed_positive_sales'] + before_checks['train']['day_of_week'], validation['train']['closed_positive_sales'] + validation['train']['day_of_week'], 'not-verifiable', 'Internal checks pass; no external ground truth.'),
        ('completeness', 'Required information is present', 'Distance missing stores + Open missing test rows', missing_required_before, int(store.competition_distance.isna().sum() + test.open.isna().sum()), 'partial', f'Unknown competition dates and {g.get("full_history", 0)} missing store-days remain.'),
        ('consistency', 'Representations and rules agree', 'Sept labels + suspicious opening years', int(raw_store.promo_interval.astype('string').str.contains('Sept', na=False).sum()) + int(store.competition_year_anomaly.sum()), 0, 'pass', 'Structural Promo2 absence is intentionally preserved.'),
        ('timeliness', 'Coverage and availability fit purpose', 'Full historical missing store-days', g.get('full_history', 0), g.get('full_history', 0), 'partial', 'Historical window 2013-01-01 to 2015-07-31; ingestion latency/freshness not verifiable.'),
        ('validity', 'Values satisfy declared domains', 'Missing required test Open', test_open_missing_before, int(test.open.isna().sum()), 'pass', 'Historical training/test windows checked; unknown metadata remains nullable.'),
        ('uniqueness', 'One record per business key', 'Input duplicate keys', duplicate_before, validation['train']['duplicate_keys'] + validation['test']['duplicate_keys'], 'pass', 'No observations removed.'),
        ('integrity', 'Relationships preserve keys and grain', 'Orphan stores and join row inflation', orphan_before, len(train) - len(inputs['train']) + len(test) - len(inputs['test']), 'pass', 'Store/state joins validated many-to-one.')]
    dims = pd.DataFrame(dimension_rows, columns=['dimension', 'definition', 'checks', 'before', 'after', 'status', 'limitations'])
    dims.to_csv(OUT / 'part_a_seven_dimensions.csv', index=False)
    for name, df in [('rossmann_clean', train), ('rossmann_test_clean', test), ('rossmann_store_clean', store)]:
        parquet_roundtrip(df, OUT / f'{name}.parquet', ['store', 'date'] if 'date' in df else ['store'])
    summary = {'input_rows': counts, 'output_rows': {'train': len(train), 'test': len(test), 'store': len(store)},
               'closed_zero_sales': closed, 'open_zero_sales': zero, 'competition_distance_median': median,
               'distance_imputed_stores': store.loc[store.competition_distance_imputed, 'store'].tolist(),
               'anomalous_competition_stores': store.loc[store.competition_year_anomaly, 'store'].tolist(),
               'unknown_competition_stores_after': int(store.competition_open_unknown.sum()),
               'test_open_imputed': int(test.open_imputed.sum()), 'gaps': {scope: {'stores': int(d.store.nunique()), 'days': int(d.missing_days.sum())} for scope, d in gaps.groupby('scope')},
               'train_date_range': [str(train.date.min().date()), str(train.date.max().date())],
               'test_date_range': [str(test.date.min().date()), str(test.date.max().date())],
               'store_coverage': {'train': int(train.store.nunique()), 'test': int(test.store.nunique()), 'states': int(states.state.nunique())},
               'validation_before': before_checks, 'validation': validation, 'potential_high_sales_outliers_retained': potential_outliers, 'duration_seconds': time.perf_counter() - start}
    dump(OUT / 'part_a_quality_summary.json', summary)
    pd.DataFrame([{'dataset': name, 'check': k, 'violations': v} for name, result in validation.items() for k, v in result.items()]).to_csv(OUT / 'part_a_quality_summary.csv', index=False)
    audit_charts(log, fig)
    comparison(fig / 'A00_missing_values.png', 'Initial and final missing values: comparable source fields', [inputs['store'].isna().sum().sum(), inputs['test'].isna().sum().sum()], [store[list(raw_store.columns)].isna().sum().sum(), test[list(normalize_columns(inputs['test']).columns)].isna().sum().sum()], ['Store metadata (includes not-applicable)', 'Test source fields'])
    comparison(fig / 'A13_seven_dimensions.png', 'Seven dimensions: measured issues (accuracy/freshness not proven)', dims.before, dims.after, dims.dimension.tolist())
    comparison(fig / 'A14_final_validation.png', 'Final validation: retained observations and invalid keys', [len(inputs['train']), 0], [len(train), validation['train']['duplicate_keys']], ['Train observations', 'Duplicate keys'])
    summary['duration_seconds'] = time.perf_counter() - start
    dump(OUT / 'part_a_quality_summary.json', summary)
    print(f'Part A complete: {len(train):,} training rows; {summary["gaps"]}', flush=True)
    return summary
