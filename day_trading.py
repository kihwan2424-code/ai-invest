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
