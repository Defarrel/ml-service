import warnings
import pickle
import joblib
import pandas as pd
from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
import yfinance as yf
import pytz

# Impor fungsi dari file terpisah yang baru dibuat
from data_processor import fetch_yfinance_data, calculate_live_features

warnings.filterwarnings("ignore")

app = FastAPI(title="API AI Saham Hybrid", version="1.0.0")

# Konstanta Fitur
feature_cols_numeric = [
    "return", "log_return", "volatility_20d", "momentum_10d", "atr_14d",
    "ma_5", "ma_10", "ma_20", "ma_50", "rsi_14", "macd_line", "macd_signal", 
    "macd_hist", "buy_pressure", "sell_pressure", "trend_strength_5_20", 
    "trend_strength_10_50", "price_to_ma20", "price_to_ma50", "vol_regime", 
    "momentum_confirmed", "volume_ratio", "high_low_range", "close_position",
    "return_5d", "return_20d", "bb_position", "rsi_momentum", "macd_volume"
]

anomaly_base_features = [
    "return", "log_return", "volatility_20d", "momentum_10d", "atr_14d",
    "buy_pressure", "sell_pressure", "volume_ratio", "momentum_confirmed"
]

# Load Models
try:
    with open("models/hybrid_models.pkl", "rb") as f:
        hybrid_models = pickle.load(f)
    tickers_list = sorted(list(hybrid_models.keys()))
except Exception:
    hybrid_models, tickers_list = {}, []

try:
    df_results = pd.DataFrame(joblib.load('models/training_results.pkl'))
    metric_lookup = {row['Ticker']: {"Prec": row.get("Dir_Prec", 0), "F1": row.get("Dir_F1", 0)} for _, row in df_results.iterrows()}
except Exception:
    df_results, metric_lookup = pd.DataFrame(), {}


# Schemas
class StockRequest(BaseModel):
    ticker: str
    period: str = "2y"

class WatchlistRequest(BaseModel):
    tickers: List[str]
    period: str = "2y"


# Routes
@app.get("/")
def read_root():
    return {"status": "success", "message": "ML Service Active"}

@app.get("/tickers")
def get_available_tickers():
    return {"status": "success", "count": len(tickers_list), "tickers": tickers_list}

@app.get("/ihsg")
def get_ihsg_live():
    try:
        ihsg = yf.Ticker("^JKSE")
        
        # 1. Ambil data intraday untuk chart
        ihsg_data = ihsg.history(period="1d", interval="30m")
        if ihsg_data.empty:
            return {"status": "error", "message": "Market tutup / Data kosong"}

        price = float(ihsg_data["Close"].iloc[-1])
        latest_date = ihsg_data.index[-1].date() # Cari tahu ini tanggal berapa

        # 2. CARA TERAKURAT MENCARI PREV_CLOSE (Sama persis dengan Google Finance)
        try:
            # Cara 1: Gunakan data asli bawaan bursa dari fast_info (Sangat akurat)
            prev_close = float(ihsg.fast_info.previous_close)
        except Exception:
            # Cara 2 (Fallback): Tarik 10 hari, saring HANYA tanggal sebelum 'latest_date'
            daily = ihsg.history(period="10d", interval="1d")
            daily_past = daily[daily.index.date < latest_date] 
            prev_close = float(daily_past["Close"].iloc[-1])

        # Hitung selisih poin dan persentase
        change = price - prev_close
        pct = (change / prev_close) * 100

        # =========================
        # LAST UPDATE TIME (WIB)
        # =========================
        last_time = ihsg_data.index[-1]
        try:
            last_time = last_time.tz_convert("Asia/Jakarta")
        except Exception:
            pass
        last_time_str = last_time.strftime("%H:%M WIB")

        # Susun data untuk Chart Frontend
        chart_data = []
        for index, row in ihsg_data.iterrows():
            try:
                idx_wib = index.tz_convert("Asia/Jakarta")
            except Exception:
                idx_wib = index
                
            chart_data.append({
                "time": idx_wib.strftime('%H:%M'),
                "price": round(float(row['Close']), 2)
            })

        return {
            "status": "success",
            "latest_price": round(price, 2),
            "change_point": round(change, 2),   # Selisih poin asli
            "change_pct": round(pct, 2),        # Persentase yang sekarang pasti cocok dengan Google
            "last_update": last_time_str,
            "data": chart_data
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.get("/report/{ticker}")
def get_model_report(ticker: str):
    if df_results.empty:
        raise HTTPException(status_code=500, detail="Data laporan tidak tersedia.")
    
    stock_data = df_results[df_results['Ticker'] == ticker.upper()]
    if stock_data.empty:
        raise HTTPException(status_code=404, detail="Data tidak ditemukan.")
    
    record = stock_data.iloc[0].to_dict()
    record.pop('Regime_CM', None)
    record.pop('Dir_CM', None)
    return {"status": "success", "ticker": ticker.upper(), "metrics": record}

@app.post("/predict")
def predict_stock(request: StockRequest):
    ticker = request.ticker.upper()
    if not hybrid_models or ticker not in hybrid_models:
        raise HTTPException(status_code=404, detail="Model tidak ditemukan.")
    
    try:
        df_raw = fetch_yfinance_data(ticker, request.period)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    df = calculate_live_features(df_raw)
    scaled_df = pd.DataFrame(StandardScaler().fit_transform(df[feature_cols_numeric]), columns=[f"{c}_scaled" for c in feature_cols_numeric], index=df.index)
    df = pd.concat([df, scaled_df], axis=1)

    X_if = df[[f"{c}_scaled" for c in anomaly_base_features]]
    df["anomaly_score"] = 0.5 * pd.Series(-IsolationForest(n_estimators=200, contamination=0.05, random_state=42).fit(X_if).score_samples(X_if)).rank(pct=True) + \
                          0.5 * pd.Series(NearestNeighbors(n_neighbors=5).fit(X_if).kneighbors(X_if)[0].mean(axis=1)).rank(pct=True)

    last = df.iloc[[-1]].copy()
    last["ticker_encoded"] = tickers_list.index(ticker)
    X_pred = last[[f"{c}_scaled" for c in feature_cols_numeric] + ["ticker_encoded", "anomaly_score"]]

    p_regime = hybrid_models[ticker]["regime_model"].predict_proba(X_pred)[:, 1][0]
    p_dir = hybrid_models[ticker]["direction_model"].predict_proba(X_pred)[:, 1][0]

    p_up, p_down, p_side = float(p_regime * p_dir), float(p_regime * (1 - p_dir)), float(1 - p_regime)
    pred_label = "Strong Up" if p_up > max(p_down, p_side) else ("Strong Down" if p_down > max(p_up, p_side) else "Sideways")

    return {
        "status": "success", "ticker": ticker, "latest_price": float(df["Close"].iloc[-1]),
        "prediction": pred_label, "probabilities": {"up": p_up, "down": p_down, "sideways": p_side},
        "metrics": {"precision": float(metric_lookup.get(ticker, {}).get("Prec", 0)), "f1": float(metric_lookup.get(ticker, {}).get("F1", 0))} # DIBUNGKUS FLOAT
    }

@app.post("/watchlist")
def scan_watchlist(request: WatchlistRequest):
    results = []
    
    for ticker in request.tickers:
        ticker = ticker.upper()
        search_ticker = ticker if ticker.endswith(".JK") else f"{ticker}.JK"
        
        if not hybrid_models or search_ticker not in hybrid_models:
            results.append({"ticker": search_ticker, "status": "error", "message": "Model tidak tersedia"})
            continue
            
        try:
            df_raw = fetch_yfinance_data(search_ticker, request.period)
            df = calculate_live_features(df_raw)
            
            scaled_df = pd.DataFrame(StandardScaler().fit_transform(df[feature_cols_numeric]), columns=[f"{c}_scaled" for c in feature_cols_numeric], index=df.index)
            df = pd.concat([df, scaled_df], axis=1)

            X_if = df[[f"{c}_scaled" for c in anomaly_base_features]]
            df["anomaly_score"] = 0.5 * pd.Series(-IsolationForest(n_estimators=100, contamination=0.05).fit(X_if).score_samples(X_if)).rank(pct=True) + \
                                  0.5 * pd.Series(NearestNeighbors(n_neighbors=5).fit(X_if).kneighbors(X_if)[0].mean(axis=1)).rank(pct=True)

            last = df.iloc[[-1]].copy()
            last["ticker_encoded"] = tickers_list.index(search_ticker)
            X_pred = last[[f"{c}_scaled" for c in feature_cols_numeric] + ["ticker_encoded", "anomaly_score"]]

            p_regime = hybrid_models[search_ticker]["regime_model"].predict_proba(X_pred)[:, 1][0]
            p_dir = hybrid_models[search_ticker]["direction_model"].predict_proba(X_pred)[:, 1][0]
            
            # DIBUNGKUS FLOAT DI SINI
            p_up, p_down = float(p_regime * p_dir), float(p_regime * (1 - p_dir))

            pred_label = "Strong Up" if p_up > p_down and p_up > (1 - p_regime) else ("Strong Down" if p_down > p_up and p_down > (1 - p_regime) else "Sideways")
            try: pct_today = float((df_raw.iloc[-1]["Close"] - df_raw.iloc[-2]["Close"]) / df_raw.iloc[-2]["Close"] * 100)
            except: pct_today = 0.0

            results.append({
                "ticker": search_ticker, "status": "success", "prediction": pred_label,
                "close": round(float(last["Close"].iloc[-1]), 2), 
                "rsi_14": round(float(last["rsi_14"].iloc[-1]), 2),
                "vol_ratio": round(float(last["volume_ratio"].iloc[-1]), 2), 
                "p_strong_up": round(float(p_up), 4), # DIBUNGKUS FLOAT
                "model_prec": round(float(metric_lookup.get(search_ticker, {}).get("Prec", 0)), 4), # DIBUNGKUS FLOAT
                "change_today_pct": round(float(pct_today), 2),
                "anomaly_score": round(float(last["anomaly_score"].iloc[-1]), 2),
            })
        except Exception as e:
            results.append({"ticker": search_ticker, "status": "error", "message": str(e)})

    return {"status": "success", "total": len(request.tickers), "data": results}

@app.get("/reports")
def get_all_reports():
    if df_results.empty:
        return {"status": "error", "message": "Data laporan tidak tersedia."}
    
    # Hapus kolom matrix confusion agar respon API tidak error/berat
    df_clean = df_results.drop(columns=['Regime_CM', 'Dir_CM'], errors='ignore')
    return {"status": "success", "data": df_clean.to_dict(orient="records")}