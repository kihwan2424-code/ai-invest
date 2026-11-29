import streamlit as st
from day_trading import show_day_trading
from backtest import show_backtest
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import exchange_calendars as xc
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score

st.set_page_config(
    page_title="VISION ALPHA",
    page_icon="가로형 로고.png",
    layout="wide"
)
MARKETS = {
 '한국 주식': dict(zip(['삼성전자','SK하이닉스','현대자동차','LG에너지솔루션','NAVER','카카오'], ['005930.KS','000660.KS','005380.KS','373220.KS','035420.KS','035720.KS'])),
 '미국 주식': dict(zip(['애플','엔비디아','테슬라','마이크로소프트','아마존','구글','메타','AMD','브로드컴','팔란티어'], ['AAPL','NVDA','TSLA','MSFT','AMZN','GOOGL','META','AMD','AVGO','PLTR'])),
 'AI 물 관련주': dict(zip(['이콜랩','자일럼','버티브','베랄토','모딘','존슨콘트롤즈','트레인 테크놀로지스','펜테어'], ['ECL','XYL','VRT','VLTO','MOD','JCI','TT','PNR'])),
 '레버리지 ETF': {t:t for t in ['TQQQ','SQQQ','QLD','SOXL','SOXS','UPRO','SPXU','TSLL','NVDL','AMDL']},
 '암호화폐': {'비트코인':'BTC-USD','이더리움':'ETH-USD','시바이누':'SHIB-USD','도지코인':'DOGE-USD'}
}

@st.cache_data(ttl=900, show_spinner=False)
def analyze(ticker, years, target, kind):
    now = pd.Timestamp.now(tz='UTC')
    data = yf.download(ticker, period=f'{years}y', interval='1d', auto_adjust=True, progress=False)
    if data.empty: raise ValueError('가격 데이터가 없습니다.')
    if isinstance(data.columns, pd.MultiIndex): data.columns = data.columns.get_level_values(0)
    df = data[['Open','High','Low','Close','Volume']].dropna().sort_index().copy()
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    if kind == '코인':
        df = df[df.index < now.tz_localize(None).normalize()]
        expected = now.tz_localize(None).normalize() - pd.Timedelta(days=1)
        next_date = expected + pd.Timedelta(days=1)
    else:
        cal = xc.get_calendar('XKRX' if kind == '한국' else 'XNYS')
        sessions = cal.sessions_in_range((now-pd.Timedelta(days=20)).date(), (now+pd.Timedelta(days=20)).date())
        done = [s for s in sessions if cal.session_close(s) <= now]
        expected = pd.Timestamp(done[-1]).tz_localize(None)
        df = df[df.index <= expected]
        next_date = pd.Timestamp(cal.next_session(done[-1])).tz_localize(None)
    if df.empty or df.index[-1] != expected: raise ValueError('최신 완료 일봉이 아직 제공되지 않았습니다. 잠시 후 다시 시도하세요.')
    for n in [1,2,5,10,20]: df[f'Return_{n}'] = df.Close.pct_change(n)
    for n in [5,20,60]: df[f'MA_{n}'] = df.Close / df.Close.rolling(n).mean()-1
    df['Volume_Change'] = df.Volume.pct_change()
    delta = df.Close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df['RSI'] = 100*gain/(gain+loss)
    df['Daily_Change'] = df.Close/df.Open-1
    df['Daily_Range'] = (df.High-df.Low)/df.Close
    df['Volatility'] = df.Return_1.rolling(10).std()
    df['Weekday'] = df.index.dayofweek
    features = list(df.columns[5:])
    df['Target'] = df[target].shift(-1)/df.Close-1
    df = df.replace([np.inf,-np.inf],np.nan)
    train = df.dropna(subset=features+['Target'])
    if len(train)<150: raise ValueError('학습 데이터가 부족합니다. 기간을 늘려주세요.')
    X,y = train[features],train.Target
    direction = (y>0).astype(int)
    split = int(len(X)*.8)
    reg = RandomForestRegressor(n_estimators=300,max_depth=8,min_samples_leaf=5,random_state=42,n_jobs=-1)
    clf = RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=5,random_state=42,n_jobs=-1)
    reg.fit(X.iloc[:split-1],y.iloc[:split-1])
    clf.fit(X.iloc[:split-1],direction.iloc[:split-1])
    test = y.iloc[split:]
    pred = reg.predict(X.iloc[split:])
    mae = mean_absolute_error(test,pred)
    baseline = mean_absolute_error(test,np.zeros(len(test)))
    accuracy = accuracy_score(direction.iloc[split:],clf.predict(X.iloc[split:]))
    majority = int(direction.iloc[:split-1].mean()>=.5)
    direction_base = float((direction.iloc[split:]==majority).mean())
    reg.fit(X,y); clf.fit(X,direction)
    latest = df[features].iloc[[-1]]
    if latest.isna().any().any(): raise ValueError('최근 지표에 결측값이 있습니다.')
    change = float(reg.predict(latest)[0])
    prob = float(dict(zip(clf.classes_,clf.predict_proba(latest)[0])).get(1,0))
    price = float(df.Close.iloc[-1])
    return dict(price=price, forecast=price*(1+change), change=change, probability=prob, mae=mae, baseline=baseline, accuracy=accuracy, direction_base=direction_base, date=str(df.index[-1].date()), next_date=str(next_date.date()), count=len(train), history=df.Close.tail(60))

st.markdown("""
<style>
    .block-container {
        max-width: 850px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    div[data-testid="stMetric"] {
        background-color: #162238;
        border: 1px solid #334155;
        padding: 16px;
        border-radius: 14px;
    }

    div[data-testid="stMetricValue"] {
        font-size: 26px;
    }

    div.stButton > button {
        background-color: #D4AF37;
        color: #0B111D;
        font-weight: bold;
        border-radius: 12px;
        min-height: 50px;
        border: none;
    }

    @media (max-width: 600px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 1.5rem;
        }

        div[data-testid="stMetricValue"] {
            font-size: 23px;
        }
    }
</style>
""", unsafe_allow_html=True)

# 메인 로고

# VISION ALPHA 모바일 UI
st.markdown("""
<style>
    .block-container {
        max-width: 850px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    div[data-testid="stMetric"] {
        background-color: #162238;
        border: 1px solid #334155;
        padding: 16px;
        border-radius: 14px;
    }

    div[data-testid="stMetricValue"] {
        font-size: 26px;
    }

    div.stButton > button {
        background-color: #D4AF37;
        color: #0B111D;
        font-weight: bold;
        border-radius: 12px;
        min-height: 50px;
        border: none;
    }

    @media (max-width: 600px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 1.5rem;
        }

        div[data-testid="stMetricValue"] {
            font-size: 23px;
        }
    }
</style>
""", unsafe_allow_html=True)

# 메인 로고
st.image("로고.png", use_container_width=True)

st.caption(
    "Random Forest 기반 주식 · ETF · 암호화폐 분석"
)

st.divider()

# 분석 모드 선택
mode = st.radio(
    "분석 모드",
    [
        "AI 주가 예측",
        "단타 타이밍 분석",
        "단타 백테스트"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

st.divider()

if mode == "단타 타이밍 분석":
    show_day_trading(MARKETS)
    st.stop()

if mode == "단타 백테스트":
    show_backtest(MARKETS)
    st.stop()

# 종목 선택
st.subheader("AI 시장 분석")

market = st.selectbox(
    "시장 선택",
    list(MARKETS)
)

name = st.selectbox(
    "종목 선택",
    list(MARKETS[market]),
    format_func=lambda x: f"{x} ({MARKETS[market][x]})"
)

years = st.radio(
    "학습 기간",
    [1, 3, 5],
    index=1,
    horizontal=True,
    format_func=lambda x: f"{x}년"
)

# 고급 설정
default_kind = (
    "한국" if market == "한국 주식"
    else "코인" if market == "암호화폐"
    else "미국"
)

with st.expander("⚙️ 고급 설정"):
    custom = st.text_input(
        "티커 직접 입력 (선택)"
    )

    kind = st.selectbox(
        "거래소 유형",
        ["한국", "미국", "코인"],
        index=["한국", "미국", "코인"].index(default_kind),
        key=f"kind_{market}"
    )

    st.caption(
        "티커를 직접 입력할 경우 거래소 유형도 확인하세요."
    )

ticker = custom.strip().upper() or MARKETS[market][name]

# 예측 대상
if kind == "코인":
    target = "Close"
    st.caption("암호화폐는 UTC 일봉 종가를 예측합니다.")
else:
    target = st.radio(
        "예측 대상",
        ["Open", "Close"],
        format_func=lambda x:
            "다음 거래일 시가"
            if x == "Open"
            else "다음 거래일 종가"
    )

st.caption(f"선택 종목: {ticker}")

run = st.button(
    "AI 분석 시작",
    type="primary",
    use_container_width=True
)

key = (ticker, years, target, kind)

# AI 분석 실행
if run:
    try:
        with st.spinner("데이터 수집 및 AI 학습 중..."):
            st.session_state["result"] = (
                key,
                analyze(*key)
            )
    except Exception as e:
        st.session_state.pop("result", None)
        st.error(str(e))

# 예측 결과
if (
    "result" in st.session_state
    and st.session_state["result"][0] == key
):
    r = st.session_state["result"][1]

    currency = "₩" if kind == "한국" else "$"

    def money(v):
        if v < .01:
            return f"{currency}{v:,.8f}"
        return f"{currency}{v:,.2f}"

    st.divider()
    st.subheader("AI 예측 결과")

    st.markdown(
        f"**{ticker} · "
        f"{'시가' if target == 'Open' else '종가'} 예측**"
    )

    st.caption(
        f'기준일: {r["date"]} → {r["next_date"]}'
    )

    # 예상 가격 카드
    st.metric(
        "AI 예상 가격",
        money(r["forecast"]),
        f'{r["change"]:+.2%}'
    )

    a, b = st.columns(2)

    a.metric(
        "최근 완료 종가",
        money(r["price"])
    )

    b.metric(
        "상승 확률 추정치",
        f'{r["probability"]:.1%}'
    )

    st.caption(
        f'학습 데이터: {r["count"]:,}개'
    )

    # 주가 그래프
    st.subheader("주가 예측 그래프")

    fig = go.Figure()

    fig.add_scatter(
        x=r["history"].index,
        y=r["history"],
        name="과거 종가",
        mode="lines",
        line=dict(
            color="#D4AF37",
            width=2.5
        )
    )

    forecast_color = (
        "#4ADE80"
        if r["change"] >= 0
        else "#F87171"
    )

    fig.add_scatter(
        x=[
            pd.Timestamp(r["date"]),
            pd.Timestamp(r["next_date"])
        ],
        y=[
            r["price"],
            r["forecast"]
        ],
        name="AI 예측",
        mode="lines+markers",
        line=dict(
            color=forecast_color,
            dash="dash",
            width=3
        ),
        marker=dict(size=8)
    )

    fig.update_layout(
        template="plotly_dark",
        height=320,
        paper_bgcolor="#0B111D",
        plot_bgcolor="#0B111D",
        font=dict(color="#F5F7FA"),
        margin=dict(
            l=10,
            r=10,
            t=15,
            b=10
        ),
        yaxis_title=currency,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=-0.2
        )
    )

    fig.update_xaxes(
        gridcolor="#263449"
    )

    fig.update_yaxes(
        gridcolor="#263449"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    # 모델 성능 경고
    if r["mae"] >= r["baseline"]:
        st.warning(
            "가격 유지 기준보다 오차가 크거나 같습니다. "
            "예측 활용에 주의하세요."
        )

    if r["accuracy"] <= r["direction_base"]:
        st.warning(
            "방향 정확도가 단순 다수 방향 기준을 "
            "넘지 못했습니다."
        )

    # 정확도 확인
    with st.expander("📊 AI 모델 정확도 확인"):
        a, b = st.columns(2)

        a.metric(
            "평균 절대 오차",
            f'{r["mae"]:.2%}'
        )

        b.metric(
            "가격 유지 오차",
            f'{r["baseline"]:.2%}'
        )

        c, d = st.columns(2)

        c.metric(
            "방향 정확도",
            f'{r["accuracy"]:.2%}'
        )

        d.metric(
            "다수 방향 기준",
            f'{r["direction_base"]:.2%}'
        )

    # CSV 다운로드
    row = {
        k: v
        for k, v in r.items()
        if k != "history"
    }

    row.update(
        ticker=ticker,
        target=target
    )

    st.download_button(
        "예측 결과 CSV 저장",
        pd.DataFrame([row])
        .to_csv(index=False)
        .encode("utf-8-sig"),
        file_name=f"{ticker}_prediction.csv",
        mime="text/csv",
        use_container_width=True
    )

else:
    st.info(
        "시장과 종목을 선택한 후 "
        "AI 분석 시작 버튼을 눌러주세요."
    )

st.divider()

st.caption(
    "VISION ALPHA | AI MARKET INTELLIGENCE"
)

st.caption(
    "투자 참고용 실험 모델입니다. "
    "확률은 보정되지 않았으며 "
    "뉴스·실시간 가격은 반영하지 않습니다. "
    "코인 날짜는 UTC 일봉 기준입니다."
)
