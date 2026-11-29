import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import exchange_calendars as xc
from day_trading import load_indicators, score_bar


def simulate(df, capital, threshold, stop_mult, target_mult, fee, slip, interval, kind, days):
    # All prices and capital use the same quote currency.
    minutes = int(interval[:-1])
    step = pd.Timedelta(minutes=minutes)
    now = pd.Timestamp.now(tz=df.index.tz)
    cal = None if kind == '코인' else xc.get_calendar('XKRX' if kind == '한국' else 'XNYS')
    cash = float(capital)
    trades, equity = [], []
    position = None
    cutoff = now - pd.Timedelta(days=days)
    closes = {}
    for i in range(80, len(df)):
        t = df.index[i]
        if t < cutoff:
            continue
        day = t.date()
        if day not in closes:
            if cal is None:
                closes[day] = t.normalize() + pd.Timedelta(days=1)
            else:
                session = pd.Timestamp(day)
                closes[day] = cal.session_close(session).tz_convert(df.index.tz) if cal.is_session(session) else None
        close_time = closes[day]
        if close_time is None or t >= close_time:
            continue
        bar = df.iloc[i]
        prev = df.iloc[i-1]
        end = min(t + step, close_time)
        last = end >= close_time
        # Never enter on a gap, across sessions, or on the last session bar.
        if position is None and not last and df.index[i-1].date() == day and t-df.index[i-1] == step:
            score, _ = score_bar(prev, df.iloc[i-2])
            if score is not None and score >= threshold:
                entry = float(bar.Open) * (1+slip)
                risk = float(prev.ATR) * stop_mult
                if entry > risk > 0 and cash > 0:
                    qty = cash / (entry * (1+fee))
                    position = (t, entry, qty, cash, entry-risk, entry+float(prev.ATR)*target_mult, score)
                    cash = 0.0
        if position is not None:
            entered, entry, qty, cost, stop, target, score = position
            raw, reason = None, None
            if bar.Open <= stop:
                raw, reason = float(bar.Open), '갭 손절'
            elif bar.Open >= target:
                raw, reason = target, '목표가'
            elif bar.Low <= stop:
                raw, reason = stop, '손절'
            elif bar.High >= target:
                raw, reason = target, '목표가'
            elif last:
                raw, reason = float(bar.Close), '장 마감'
            elif i == len(df)-1 or df.index[i+1].date() != day or df.index[i+1]-t > step:
                # Missing bars make a faithful intraday exit impossible.
                raise ValueError('보유 중 분봉 누락 또는 미완료 거래일이 있습니다. 완료 거래일만 선택해 다시 실행하세요.')
            if raw is not None:
                exit_price = raw*(1-slip)
                cash = qty*exit_price*(1-fee)
                trades.append({'매수 시간':entered.tz_convert('Asia/Seoul'), '청산 봉 시작':t.tz_convert('Asia/Seoul'), '매수가':entry, '매도가':exit_price, '진입 점수':score, '청산 사유':reason, '손익':cash-cost, '수익률(%)':100*(cash/cost-1)})
                position = None
        value = cash if position is None else position[2]*float(bar.Close)*(1-slip)*(1-fee)
        equity.append((end, value))
    if not equity:
        raise ValueError('검증 가능한 데이터가 없습니다.')
    curve = pd.Series([capital]+[v for _,v in equity], index=[equity[0][0]-step]+[t for t,_ in equity])
    return pd.DataFrame(trades), curve


def show_backtest(MARKETS):
    st.subheader('📊 단타 백테스트')
    market = st.selectbox('시장', list(MARKETS), key='bt_market')
    name = st.selectbox('종목', list(MARKETS[market]), key='bt_name')
    kind = '한국' if market == '한국 주식' else '코인' if market == '암호화폐' else '미국'
    ticker = MARKETS[market][name]
    interval = st.selectbox('분봉', ['1m','5m','15m','30m','60m'], index=1, key='bt_interval')
    days = st.selectbox('검증 기간 (달력 일수)', [3] if interval=='1m' else [7,14,30], key='bt_days')
    currency = 'KRW' if kind=='한국' else 'USD'
    capital = st.number_input(f'초기 투자금 ({currency})', min_value=1.0, value=1000000.0 if kind=='한국' else 1000.0, key=f'bt_cap_{kind}')
    threshold = st.slider('최소 진입 점수', 50, 100, 65, 5)
    stop = st.slider('손절 ATR 배수', .5, 3.0, 1.5, .5)
    target = st.slider('목표 ATR 배수', 1.0, 6.0, 3.0, .5)
    fee = st.number_input('편도 수수료 (%)', 0.0, 5.0, .1, .01)/100
    slip = st.number_input('편도 슬리피지 (%)', 0.0, 5.0, .05, .01)/100
    st.caption('완료 거래일만 사용 · 다음 봉 시가 진입 · 당일 청산 · 소수점 수량 및 전액 투자 가정')
    key = (ticker, interval, kind, days, capital, threshold, stop, target, fee, slip)
    if st.button('백테스트 실행', type='primary', use_container_width=True):
        try:
            with st.spinner('과거 매매 검증 중...'):
                df = load_indicators(ticker, interval, kind, '7d' if interval=='1m' else '60d')
                now = pd.Timestamp.now(tz=df.index.tz)
                # Exclude current local date, even if the market has closed.
                df = df[df.index.normalize() < now.normalize()]
                trades, curve = simulate(df, capital, threshold, stop, target, fee, slip, interval, kind, days)
                st.session_state['bt_result'] = (key, trades, curve)
        except Exception as e:
            st.session_state.pop('bt_result', None)
            st.error(str(e))
    result = st.session_state.get('bt_result')
    if not result or result[0]!=key:
        return
    _, trades, curve = result
    st.caption(f'실제 검증 범위: {curve.index[0]} ~ {curve.index[-1]}')
    st.metric('누적 수익률', f'{curve.iloc[-1]/capital-1:+.2%}')
    a,b=st.columns(2)
    a.metric('최종 자산', f'{curve.iloc[-1]:,.2f} {currency}')
    b.metric('최대 낙폭 (분봉 종가 기준)', f'{(curve/curve.cummax()-1).min():.2%}')
    a,b=st.columns(2)
    a.metric('총 거래', len(trades))
    b.metric('승률', f'{(trades["손익"]>0).mean():.1%}' if len(trades) else '—')
    if len(trades):
        gains=trades.loc[trades['손익']>0,'손익'].sum()
        losses=-trades.loc[trades['손익']<0,'손익'].sum()
        a,b=st.columns(2)
        a.metric('평균 거래 수익률', f'{trades["수익률(%)"].mean():+.2f}%')
        b.metric('Profit Factor', f'{gains/losses:.2f}' if losses else ('∞' if gains else '—'))
    fig=go.Figure(go.Scatter(x=curve.index.tz_convert('Asia/Seoul'), y=(curve/capital-1)*100, line=dict(color='#D4AF37')))
    fig.update_layout(template='plotly_dark', height=320, yaxis_title='수익률 (%)', margin=dict(l=10,r=10,t=15,b=10))
    st.plotly_chart(fig,use_container_width=True)
    if len(trades):
        st.dataframe(trades,use_container_width=True)
        st.download_button('매매 기록 CSV', trades.to_csv(index=False).encode('utf-8-sig'), 'backtest.csv','text/csv')
    else:
        st.info('조건을 충족한 완료 거래가 없습니다.')
    st.warning('과거 성과는 미래 수익을 보장하지 않습니다. 세금, 호가, 유동성, 실제 체결 및 분봉 내부 가격 순서는 완전히 반영되지 않습니다. 설정 최적화와 별도 검증이 필요합니다.')
