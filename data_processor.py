import yfinance as yf
import pandas as pd
import numpy as np

def fetch_yfinance_data(ticker: str, period: str):
    """Fungsi khusus mengambil data dari Yahoo Finance"""
    df_raw = yf.download(ticker, period=period, progress=False)
    if len(df_raw) < 60:
        raise ValueError(f"Data {ticker} terlalu sedikit (< 60 baris)")
    return df_raw.reset_index()


def calculate_live_features(df):
    """Fungsi menghitung indikator teknikal"""
    df = df.copy()
    
    # Hapus MultiIndex dari YFinance agar tidak error
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # 1. Return & Volatility
    df["return"] = df["Close"].pct_change()
    df["log_return"] = np.log(1 + df["return"])
    df["volatility_20d"] = df["return"].rolling(20).std()
    df["momentum_10d"] = df["Close"] / df["Close"].shift(10) - 1

    # 2. ATR 14 Days
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"] - df["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    df["atr_14d"] = tr.rolling(14).mean() / df["Close"]

    # 3. Moving Averages
    for w in [5, 10, 20, 50]:
        df[f"ma_{w}"] = df["Close"].rolling(w).mean()

    # 4. RSI 14
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + (gain / loss)))

    # 5. MACD
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["macd_line"] = ema12 - ema26
    df["macd_signal"] = df["macd_line"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd_line"] - df["macd_signal"]

    # 6. Pressure
    df["buy_pressure"] = ((df["Close"] - df["Low"]) / (df["High"] - df["Low"])).fillna(0.5)
    df["sell_pressure"] = ((df["High"] - df["Close"]) / (df["High"] - df["Low"])).fillna(0.5)

    # 7. Trend Strength 
    df["trend_strength_5_20"] = (df["ma_5"] - df["ma_20"]) / df["atr_14d"]
    df["trend_strength_10_50"] = (df["ma_10"] - df["ma_50"]) / df["atr_14d"]

    # 8. Price to MA
    df["price_to_ma20"] = (df["Close"] - df["ma_20"]) / df["ma_20"]
    df["price_to_ma50"] = (df["Close"] - df["ma_50"]) / df["ma_50"]

    # 9. Volume & Regime
    df["vol_regime"] = (df["volatility_20d"] > df["volatility_20d"].rolling(60).median()).astype(int)
    df["momentum_confirmed"] = ((df["rsi_14"] - 50) / 50) * np.sign(df["momentum_10d"])
    
    df["volume_ma_20"] = df["Volume"].rolling(20).mean()
    df["volume_ratio"] = df["Volume"] / df["volume_ma_20"]

    # 10. High Low Range & Position
    df["high_low_range"] = (df["High"] - df["Low"]) / df["Close"]
    df["close_position"] = ((df["Close"] - df["Low"]) / (df["High"] - df["Low"])).fillna(0.5)

    # 11. Returns & BB
    df["return_5d"] = df["Close"].pct_change(5)
    df["return_20d"] = df["Close"].pct_change(20)

    bb_std = df["Close"].rolling(20).std()
    df["bb_position"] = ((df["Close"] - (df["ma_20"] - 2 * bb_std)) / (4 * bb_std)).fillna(0.5)

    # 12. Momentum & MACD Volume
    df["rsi_momentum"] = df["rsi_14"] * df["momentum_10d"]
    df["macd_volume"] = df["macd_hist"] * df["volume_ratio"]

    # Hapus baris NaN akibat pergeseran (rolling/shift)
    return df.dropna().reset_index(drop=True)