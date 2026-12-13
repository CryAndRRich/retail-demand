from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
SYN = ROOT / 'data/synthetic'
OUT = ROOT / 'data/processed'
REPORT = ROOT / 'cleaning/reports'
SEED = 42
KEY = ['store', 'category_id', 'date']
SALES = ['store', 'date', 'open', 'category_id', 'promo', 'discount_pct', 'demand_eur', 'units_demand']
INVENTORY = ['stock_start', 'units_delivered', 'units_sold', 'stock_end', 'is_stockout']
WEATHER = ['state', 'temp_c', 'rain_mm', 'is_rainy']
RANGES = {'high': (20, 30), 'medium': (10, 20), 'low': (5, 10)}
