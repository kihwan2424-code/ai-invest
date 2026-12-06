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
    ):
        score += 7
        reasons.append("상승 거래량 조건 충족 (+7)")
    else:
        reasons.append("상승 거래량 조건 미충족")

    # 저항선 돌파: 10점
    if price > latest.Resistance:
        score += 10
        reasons.append("최근 저항선 돌파 (+10)")
    else:
        reasons.append("최근 저항선 돌파 미확인")

    # 과열 시 감점
    if latest.RSI > 75:
        score -= 15
        reasons.append("RSI 과열 감점 (-15)")

    if price > latest.BB_UPPER:
        score -= 10
        reasons.append("볼린저밴드 상단 과열 주의 (-10)")

    score = int(np.clip(score, 0, 100))

    return score, reasons


@st.cache_data(ttl=60, show_spinner=False)
def analyze_day(ticker, interval, kind):
    df = load_indicators(ticker, interval, kind)
    minutes = int(interval.replace("m", ""))
    now = pd.Timestamp.now(tz=df.index.tz)
    latest = df.iloc[-1]
    score, reasons = score_bar(latest, df.iloc[-2])
    if score is None:
        raise ValueError("최근 기술적 지표 데이터가 부족합니다.")
    price = float(latest.Close)
    atr = float(latest.ATR)
    # 매매 후보 신호
    if score >= 80:
        signal = "강한 매수 후보"
    elif score >= 65:
        signal = "매수 후보"
    elif score >= 40:
        signal = "관망"
    elif score >= 20:
        signal = "보유 시 매도 검토"
    else:
        signal = "신규 진입 회피"

    # ATR 기반 가상 매매 시나리오
    risk = 1.5 * atr

    entry = price
    stop = max(0, price - risk)
    target = price + 2 * risk

    bar_end = (
        df.index[-1]
        + pd.Timedelta(minutes=minutes)
    )

    age = (
        now - bar_end
    ).total_seconds() / 60

    stale = age > max(15, minutes * 2)

    # 오래된 시세는 신규 진입 신호 제한
    if stale:
        signal = "시세 지연 · 진입 판단 보류"

    # 한국 시간으로 변환
    updated = bar_end.tz_convert(
        "Asia/Seoul"
    ).strftime("%Y-%m-%d %H:%M")

    return {
        "data": df,
        "price": price,
        "score": score,
        "signal": signal,
        "entry": entry,
        "target": target,
        "stop": stop,
        "rsi": float(latest.RSI),
        "macd": float(latest.MACD),
        "vwap": float(latest.VWAP),
        "atr": atr,
        "volume_ratio": float(latest.Volume_Ratio),
        "support": float(latest.Support),
        "resistance": float(latest.Resistance),
        "reasons": reasons,
        "updated": updated,
        "stale": stale
    }


# 단타 분석 화면
def show_day_trading(MARKETS):

    st.subheader("⚡ 단타 타이밍 분석")

    st.caption(
        "VISION ALPHA | DAY TRADING"
    )

    market = st.selectbox(
        "시장 선택",
        list(MARKETS),
        key="day_market"
    )

    name = st.selectbox(
        "종목 선택",
        list(MARKETS[market]),
        format_func=lambda x:
            f"{x} ({MARKETS[market][x]})",
        key="day_name"
    )

    default_kind = (
        "한국" if market == "한국 주식"
        else "코인" if market == "암호화폐"
        else "미국"
    )

    with st.expander("⚙️ 고급 설정"):

        custom = st.text_input(
            "티커 직접 입력",
            key="day_custom"
        )

        kind = st.selectbox(
            "거래소 유형",
            ["한국", "미국", "코인"],
            index=[
                "한국", "미국", "코인"
            ].index(default_kind),
            key=f"day_kind_{market}"
        )

    ticker = (
        custom.strip().upper()
        or MARKETS[market][name]
    )

    interval = st.selectbox(
        "분석 시간 단위",
        ["1m", "5m", "15m", "30m", "60m"],
        index=1,
        format_func=lambda x:
            x.replace("m", "분봉"),
        key="day_interval"
    )

    st.caption(f"선택 종목: {ticker}")

    key = (ticker, interval, kind)

    run = st.button(
        "⚡ 단타 타이밍 분석 시작",
        type="primary",
        use_container_width=True,
        key="day_run"
    )

    if run:
        try:
            with st.spinner("장중 데이터 분석 중..."):
                st.session_state["day_result"] = (
                    key,
                    analyze_day(*key)
                )
        except Exception as e:
            st.session_state.pop("day_result", None)
            st.error(str(e))

    result = st.session_state.get("day_result")

    if result is None or result[0] != key:
        st.info(
            "종목과 시간 단위를 선택하고 "
            "단타 분석을 시작하세요."
        )
        return

    r = result[1].copy()
    end = r["data"].index[-1] + pd.Timedelta(minutes=int(interval[:-1]))
    age = (pd.Timestamp.now(tz=end.tz) - end).total_seconds() / 60
    if age > max(15, int(interval[:-1]) * 2):
        r["stale"] = True
        r["signal"] = "시세 지연 · 진입 판단 보류"

    currency = "₩" if kind == "한국" else "$"

    def money(v):
        if v < 0.01:
            return f"{currency}{v:,.8f}"
        return f"{currency}{v:,.2f}"

    st.divider()

    st.subheader(f"{ticker} 단타 분석 결과")

    st.caption(
        f'최근 완료 분봉: {r["updated"]} (한국 시간)'
    )

    st.metric(
        "최근 완료 분봉 가격",
        money(r["price"])
    )

    # 매매 신호
    if r["stale"]:
        st.warning(r["signal"])
    elif r["score"] >= 65:
        st.success(r["signal"])
    elif r["score"] >= 40:
        st.warning(r["signal"])
    else:
        st.error(r["signal"])

    st.metric(
        "단타 진입 적합도",
        f'{r["score"]} / 100'
    )

    st.progress(r["score"] / 100)

    st.caption(
        "기술적 지표 기반 점수이며 "
        "수익 확률을 의미하지 않습니다."
    )

    # 진입 가격 및 청산 가격
    if not r["stale"] and r["score"] >= 65:

        st.subheader("가상 매매 시나리오")

        st.metric(
            "진입 참고 가격",
            money(r["entry"])
        )

        a, b = st.columns(2)

        a.metric(
            "목표 가격",
            money(r["target"]),
            f'{r["target"]/r["entry"]-1:+.2%}'
        )

        b.metric(
            "손절 기준 가격",
            money(r["stop"]),
            f'{r["stop"]/r["entry"]-1:+.2%}'
        )

        ratio = (
            (r["target"] - r["entry"])
            / (r["entry"] - r["stop"])
        )

        st.metric(
            "가상 손익비",
            f"1 : {ratio:.1f}"
        )

    else:
        st.info(
            "신규 진입 후보 조건이 충족되지 않아 "
            "목표가와 손절가 표시를 보류합니다."
        )

    # 캔들 차트
    st.subheader("단타 캔들 차트")

    df = r["data"].tail(80).copy()

    df.index = df.index.tz_convert(
        "Asia/Seoul"
    )

    labels = df.index.strftime(
        "%m/%d %H:%M"
    )

    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=labels,
        open=df.Open,
        high=df.High,
        low=df.Low,
        close=df.Close,
        name="주가",
        increasing_line_color="#4ADE80",
        decreasing_line_color="#F87171"
    ))

    for column, color in [
        ("EMA5", "#D4AF37"),
        ("EMA20", "#60A5FA"),
        ("EMA60", "#C084FC"),
        ("VWAP", "#F5F7FA"),
        ("BB_UPPER", "#64748B"),
        ("BB_LOWER", "#64748B")
    ]:
        fig.add_scatter(
            x=labels,
            y=df[column],
            mode="lines",
            name=column,
            line=dict(color=color, width=1.3)
        )

    if not r["stale"] and r["score"] >= 65:

        fig.add_hline(
            y=r["target"],
            line_dash="dash",
            line_color="#4ADE80",
            annotation_text="목표가"
        )

        fig.add_hline(
            y=r["stop"],
            line_dash="dash",
            line_color="#F87171",
            annotation_text="손절가"
        )

    fig.update_layout(
        template="plotly_dark",
        height=380,
        paper_bgcolor="#0B111D",
        plot_bgcolor="#0B111D",
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(
            orientation="h",
            y=-0.25
        )
    )

    fig.update_xaxes(
        type="category",
        nticks=5
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    # 기술적 지표
    with st.expander("📊 기술적 지표 상세 분석"):

        a, b = st.columns(2)

        a.metric(
            "RSI",
            f'{r["rsi"]:.1f}'
        )

        b.metric(
            "MACD",
            f'{r["macd"]:.6g}'
        )

        c, d = st.columns(2)

        c.metric(
            "VWAP",
            money(r["vwap"])
        )

        d.metric(
            "ATR",
            money(r["atr"])
        )

        e, f = st.columns(2)

        e.metric(
            "지지선",
            money(r["support"])
        )

        f.metric(
            "저항선",
            money(r["resistance"])
        )

        st.metric(
            "최근 20봉 대비 거래량",
            f'{r["volume_ratio"]:.2f}배'
        )

    # 신호 판단 근거
    st.subheader("매매 신호 판단 근거")

    for reason in r["reasons"]:
        st.write("• " + reason)

    st.caption(
        "무료 시세는 지연될 수 있습니다. "
        "본 기능은 백테스트되지 않은 규칙 기반 "
        "모의투자용 분석입니다. "
        "수수료, 슬리피지, 체결 가능성은 "
        "반영하지 않습니다."
    )
