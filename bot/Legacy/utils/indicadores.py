
import pandas as pd
import numpy as np
from ta.volatility import AverageTrueRange
from ta.momentum import RSIIndicator
from ta.trend import MACD

def extrair_indicadores(ticks):
    if len(ticks) < 10:
        return None

    df = pd.DataFrame(ticks, columns=["close"])
    df["high"] = df["close"] + 0.01
    df["low"] = df["close"] - 0.01

    df["ema_3"] = df["close"].ewm(span=3).mean()
    df["ema_5"] = df["close"].ewm(span=5).mean()

    macd = MACD(close=df["close"])
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()

    rsi = RSIIndicator(close=df["close"], window=6)
    df["rsi_6"] = rsi.rsi()

    df["var"] = df["close"].pct_change().rolling(window=5).std()
    atr = AverageTrueRange(high=df["high"], low=df["low"], close=df["close"], window=3)
    df["atr_3"] = atr.average_true_range()

    df["preco_norm"] = (df["close"] - df["close"].rolling(10).mean()) / df["close"].rolling(10).std()

    df["delta_1"] = df["close"].diff(1)
    df["delta_2"] = df["close"].diff(2)
    df["mom_3"] = df["close"] - df["close"].shift(3)
    df["ret_3"] = df["close"].pct_change(periods=3)

    df["equals_1"] = (df["close"].diff(1) == 0).astype(int)
    df["equals_2"] = (df["close"].diff(2) == 0).astype(int)

    linha = df.iloc[-1].dropna()
    if linha.isnull().any() or not np.isfinite(linha).all():
        return None

    return linha
