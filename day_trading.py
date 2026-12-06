import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go


# 단타 데이터 수집 및 지표 계산
@st.cache_data(ttl=60, show_spinner=False)
def load_indicators(ticker, interval, kind, period=None):

    period = period or ("5d" if interval == "1m" else "30d")

    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        prepost=False
    )

    if df.empty:
        raise ValueError("주가 데이터를 가져올 수 없습니다.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[
        ["Open", "High", "Low", "Close", "Volume"]
    ].dropna().sort_index().copy()

    timezone = (
        "Asia/Seoul" if kind == "한국"
        else "UTC" if kind == "코인"
        else "America/New_York"
    )

    if df.index.tz is None:
        df.index = df.index.tz_localize(timezone)

    df.index = df.index.tz_convert(timezone)

    # 아직 완료되지 않은 캔들 제외
    minutes = int(interval.replace("m", ""))

    now = pd.Timestamp.now(tz=timezone)

    df = df[
        df.index + pd.Timedelta(minutes=minutes) <= now
    ].copy()

    if len(df) < 80:
        raise ValueError("분봉 데이터가 부족합니다.")

    # 이동평균선
    df["EMA5"] = df.Close.ewm(
        span=5, adjust=False
    ).mean()

    df["EMA20"] = df.Close.ewm(
        span=20, adjust=False
    ).mean()

    df["EMA60"] = df.Close.ewm(
        span=60, adjust=False
    ).mean()

    # RSI
    delta = df.Close.diff()

    gain = delta.clip(lower=0).ewm(
        alpha=1/14, adjust=False
    ).mean()

    loss = (-delta.clip(upper=0)).ewm(
        alpha=1/14, adjust=False
    ).mean()

    df["RSI"] = (
        100 * gain / (gain + loss)
    ).fillna(50)

    # MACD
    ema12 = df.Close.ewm(
        span=12, adjust=False
    ).mean()

    ema26 = df.Close.ewm(
        span=26, adjust=False
    ).mean()

    df["MACD"] = ema12 - ema26

    df["Signal"] = df.MACD.ewm(
        span=9, adjust=False
    ).mean()
 # 볼린저밴드
    df["BB_MID"] = df.Close.rolling(20).mean()

    std = df.Close.rolling(20).std()
