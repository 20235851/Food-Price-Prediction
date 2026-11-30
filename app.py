from pathlib import Path
import pandas as pd
from flask import Flask, jsonify, render_template, abort, send_from_directory

BASE = Path(__file__).resolve().parent
REPORTS = BASE / 'reports'
app = Flask(__name__)
FILES = {
    'forecast': 'all_products_24_month_forecasts.csv',
    'ranking': 'all_products_model_ranking.csv',
    'validation': 'all_products_rolling_validation.csv',
    'history': 'all_products_monthly_history.csv',
    'status': 'all_products_run_status.csv',
}

def load(key):
    path = REPORTS / FILES[key]
    if not path.exists(): return None
    try: return pd.read_csv(path)
    except Exception: return None

def rows(df):
    if df is None: return []
    return df.astype(object).where(pd.notna(df), None).to_dict('records')

def product_col(df):
    if df is None: return None
    aliases = {'product','product_name','commodity','item','product_code'}
    return next((c for c in df.columns if str(c).strip().lower().replace(' ','_') in aliases), None)

@app.get('/')
def home(): return render_template('index.html', page='overview', title='Overview')

@app.get('/<page>')
def page(page):
    titles = {'analysis':'Price Analysis','forecast':'Price Forecast','performance':'Model Performance','comparison':'Product Comparison','reports':'Reports'}
    if page not in titles: abort(404)
    return render_template('index.html', page=page, title=titles[page])

@app.get('/api/dashboard')
def api_dashboard():
    data = {k: load(k) for k in FILES}
    products = set()
    for df in data.values():
        c = product_col(df)
        if c: products.update(df[c].dropna().astype(str))
    return jsonify({'available': any(v is not None for v in data.values()),
        'products': sorted(products, key=str.lower),
        **{k: rows(v) for k,v in data.items()},
        'files': {k: (REPORTS / name).exists() for k,name in FILES.items()}})

@app.get('/download/<filename>')
def download(filename):
    if filename not in FILES.values() or not (REPORTS / filename).is_file(): abort(404)
    return send_from_directory(REPORTS, filename, as_attachment=True)

if __name__ == '__main__': app.run(host='127.0.0.1', port=5000, debug=True)
