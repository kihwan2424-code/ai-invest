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

    df["BB_UPPER"] = df.BB_MID + 2 * std
    df["BB_LOWER"] = df.BB_MID - 2 * std

    # 거래일별 VWAP
    typical = (
        df.High + df.Low + df.Close
    ) / 3

    session = df.index.normalize()

    cumulative_volume = (
        df.Volume.groupby(session).cumsum()
    )

    df["VWAP"] = (
        (typical * df.Volume)
        .groupby(session).cumsum()
        / cumulative_volume.replace(0, np.nan)
    )

    # ATR
    previous_close = df.Close.shift(1)

    tr = pd.concat([
        df.High - df.Low,
        (df.High - previous_close).abs(),
        (df.Low - previous_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.ewm(
        alpha=1/14, adjust=False
    ).mean()

    # 거래량 변화
    df["Volume_Ratio"] = (
        df.Volume /
        df.Volume.shift(1).rolling(20).mean()
    )

    # 지지선 및 저항선
    df["Support"] = (
        df.Low.shift(1).rolling(20).min()
    )

    df["Resistance"] = (
        df.High.shift(1).rolling(20).max()
    )

    df = df.replace(
        [np.inf, -np.inf], np.nan
    )

    return df


def score_bar(latest, previous):
    required = [
        "EMA5", "EMA20", "EMA60",
        "RSI", "MACD", "Signal",
        "VWAP", "ATR", "Volume_Ratio",
        "BB_UPPER", "Support", "Resistance"
    ]

    if latest[required].isna().any():
        return None, []

    price = float(latest.Close)
    atr = float(latest.ATR)

    if price <= 0 or atr <= 0:
        return None, []

    score = 0
    reasons = []

    # EMA 추세: 25점
    if latest.EMA5 > latest.EMA20 > latest.EMA60:
        score += 25
        reasons.append("단기·중기 이동평균선 정배열 (+25)")
    elif latest.EMA5 > latest.EMA20:
        score += 12
        reasons.append("단기 이동평균선 상승 (+12)")
    else:
        reasons.append("이동평균선 상승 조건 미충족")

    # RSI: 15점
    if 45 <= latest.RSI <= 65:
        score += 15
        reasons.append("RSI 상승 여력 구간 (+15)")
    elif 35 <= latest.RSI < 45:
        score += 5
        reasons.append("RSI 중립 이하 구간 (+5)")
    elif latest.RSI > 70:
        reasons.append("RSI 과매수 주의")
    else:
        reasons.append("RSI 진입 조건 미충족")

    # MACD: 20점
    if latest.MACD > latest.Signal:
        score += 20
        reasons.append("MACD 상승 모멘텀 (+20)")
    else:
        reasons.append("MACD 하락 모멘텀")

    # VWAP: 15점
    if price > latest.VWAP:
        score += 15
        reasons.append("VWAP 상단 유지 (+15)")
    else:
        reasons.append("VWAP 하단 위치")

    # 거래량: 15점
    if (
        latest.Volume_Ratio >= 1.5
        and latest.Close > previous.Close
    ):
        score += 15
        reasons.append("상승과 거래량 증가 동반 (+15)")
    elif (
        latest.Volume_Ratio >= 1
        and latest.Close > previous.Close
