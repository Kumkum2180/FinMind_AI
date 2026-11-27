import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import date, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import plotly.express as px
import plotly.graph_objects as go
import os

st.set_page_config(page_title="FinMind AI", page_icon="📈", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem;}
[data-testid="stMetric"] {background: rgba(120,120,120,.08); padding: 14px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

st.title("📈 FinMind AI")
st.caption("AI-powered stock intelligence and personal finance workspace")
st.info("Educational tool only. Market data may be delayed. ML forecasts are experimental and are not investment advice.")

if "portfolio" not in st.session_state:
    st.session_state.portfolio = pd.DataFrame([
        {"symbol":"RELIANCE.NS","quantity":2,"buy_price":2800.0},
        {"symbol":"TCS.NS","quantity":1,"buy_price":3900.0},
    ])
if "expenses" not in st.session_state:
    st.session_state.expenses = pd.DataFrame([
        {"date":date.today()-timedelta(days=4),"category":"Food","amount":250.0,"note":"Lunch"},
        {"date":date.today()-timedelta(days=3),"category":"Transport","amount":120.0,"note":"Cab"},
        {"date":date.today()-timedelta(days=1),"category":"Shopping","amount":850.0,"note":"Personal"},
    ])

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Open module", ["Overview","Stock Explorer","My Portfolio","Expense Manager","AI Financial Assistant"])
    st.divider()
    st.caption("Market: Indian equities (Yahoo Finance symbols, e.g. RELIANCE.NS)")

def get_history(symbol, period="1y"):
    try:
        data = yf.Ticker(symbol).history(period=period, auto_adjust=True)
        if data is not None and not data.empty:
            return data.dropna()
    except Exception:
        pass
    return pd.DataFrame()

def money(x):
    return f"₹{x:,.2f}"

if page == "Overview":
    st.subheader("Your financial snapshot")
    expenses = st.session_state.expenses
    monthly = expenses[pd.to_datetime(expenses["date"]).dt.month == date.today().month]["amount"].sum() if not expenses.empty else 0
    invested = (st.session_state.portfolio["quantity"] * st.session_state.portfolio["buy_price"]).sum()
    a,b,c = st.columns(3)
    a.metric("Recorded investments", money(invested))
    b.metric("Expenses this month", money(monthly))
    c.metric("Expense entries", len(expenses))
    st.markdown("### Recent expenses")
    st.dataframe(expenses.sort_values("date", ascending=False), use_container_width=True, hide_index=True)
    st.markdown("### Start here")
    st.write("Use **Stock Explorer** to inspect a ticker, **My Portfolio** to track holdings, and **Expense Manager** to record spending.")

elif page == "Stock Explorer":
    st.subheader("Stock market intelligence")
    symbol = st.text_input("NSE/BSE Yahoo Finance symbol", "RELIANCE.NS").strip().upper()
    period = st.selectbox("Historical period", ["3mo","6mo","1y","2y","5y"], index=2)
    if st.button("Load stock data", type="primary"):
        st.session_state.last_symbol = symbol
        st.session_state.last_period = period
    symbol = st.session_state.get("last_symbol", symbol)
    period = st.session_state.get("last_period", period)
    data = get_history(symbol, period)
    if data.empty:
        st.warning("No live data returned. Check the symbol or internet connection. Try RELIANCE.NS, TCS.NS, INFY.NS or ^NSEI.")
    else:
        latest = float(data["Close"].iloc[-1])
        prev = float(data["Close"].iloc[-2]) if len(data)>1 else latest
        x,y,z = st.columns(3)
        x.metric("Latest close", money(latest), f"{latest-prev:+.2f}")
        y.metric("Period high", money(float(data["High"].max())))
        z.metric("Period low", money(float(data["Low"].min())))
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=data.index, open=data["Open"], high=data["High"], low=data["Low"], close=data["Close"], name=symbol))
        fig.update_layout(height=480, xaxis_rangeslider_visible=False, title=f"{symbol} price history")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("#### Technical indicators")
        close = data["Close"]
        data["SMA20"] = close.rolling(20).mean()
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = -delta.clip(upper=0).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100/(1+rs))
        rsi_now = float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else float("nan")
        q1,q2 = st.columns(2)
        q1.metric("RSI (14)", f"{rsi_now:.1f}" if np.isfinite(rsi_now) else "N/A")
        q2.metric("20-day SMA", money(float(data["SMA20"].iloc[-1])) if pd.notna(data["SMA20"].iloc[-1]) else "N/A")
        st.caption("RSI and moving averages are descriptive indicators, not standalone buy/sell signals.")
        st.markdown("#### Experimental 5-day ML forecast")
        if len(data) >= 70:
            frame = pd.DataFrame({"close":close})
            for lag in range(1,6):
                frame[f"lag{lag}"] = frame["close"].shift(lag)
            frame["target"] = frame["close"].shift(-1)
            frame = frame.dropna()
            X, y = frame[[f"lag{i}" for i in range(1,6)]], frame["target"]
            split = max(20, int(len(frame)*0.8))
            model = RandomForestRegressor(n_estimators=150, random_state=42, min_samples_leaf=2)
            model.fit(X.iloc[:split], y.iloc[:split])
            pred = model.predict(X.iloc[split:])
            mae = mean_absolute_error(y.iloc[split:], pred) if len(y.iloc[split:]) else float("nan")
            last = list(close.iloc[-5:][::-1])
            forecasts=[]
            for _ in range(5):
                nxt=float(model.predict(pd.DataFrame([last], columns=[f"lag{i}" for i in range(1,6)]))[0])
                forecasts.append(nxt)
                last=[nxt]+last[:4]
            st.write("Illustrative next-five-trading-session model outputs:")
            st.line_chart(pd.Series(forecasts, index=[f"Day {i}" for i in range(1,6)]))
            st.caption(f"Holdout MAE: {mae:.2f}. A simple lag-based model; not reliable for trading decisions.")
        else:
            st.caption("At least 70 observations are needed for the demo forecast.")

elif page == "My Portfolio":
    st.subheader("Portfolio tracker")
    p = st.session_state.portfolio.copy()
    with st.form("add_holding"):
        st.write("Add a holding")
        c1,c2,c3 = st.columns(3)
        symbol = c1.text_input("Ticker", "INFY.NS").upper().strip()
        qty = c2.number_input("Quantity", min_value=0.0, value=1.0, step=1.0)
        buy = c3.number_input("Average buy price (₹)", min_value=0.0, value=1500.0, step=10.0)
        submitted = st.form_submit_button("Add holding")
        if submitted and symbol and qty>0 and buy>0:
            st.session_state.portfolio = pd.concat([st.session_state.portfolio, pd.DataFrame([{"symbol":symbol,"quantity":qty,"buy_price":buy}])], ignore_index=True)
            st.rerun()
    p=st.session_state.portfolio
    if not p.empty:
        rows=[]
        for _,r in p.iterrows():
            hist=get_history(r["symbol"], "5d")
            current=float(hist["Close"].iloc[-1]) if not hist.empty else np.nan
            cost=float(r["quantity"])*float(r["buy_price"])
            value=float(r["quantity"])*current if np.isfinite(current) else np.nan
            rows.append({"Ticker":r["symbol"],"Quantity":r["quantity"],"Buy price":r["buy_price"],"Latest price":current,"Invested":cost,"Current value":value,"P/L":value-cost if np.isfinite(value) else np.nan})
        result=pd.DataFrame(rows)
        st.dataframe(result, use_container_width=True, hide_index=True)
        total_cost=result["Invested"].sum()
        total_value=result["Current value"].sum(min_count=1)
        a,b,c=st.columns(3)
        a.metric("Invested",money(total_cost))
        b.metric("Current value",money(total_value) if pd.notna(total_value) else "Unavailable")
        c.metric("Unrealized P/L",money(total_value-total_cost) if pd.notna(total_value) else "Unavailable")
        if st.button("Clear portfolio"):
            st.session_state.portfolio=pd.DataFrame(columns=["symbol","quantity","buy_price"])
            st.rerun()
    else:
        st.info("No holdings yet.")

elif page == "Expense Manager":
    st.subheader("Personal expense manager")
    with st.form("expense_form"):
        c1,c2,c3 = st.columns(3)
        d=c1.date_input("Date", date.today())
        category=c2.selectbox("Category", ["Food","Transport","Shopping","Education","Bills","Health","Entertainment","Other"])
        amount=c3.number_input("Amount (₹)", min_value=1.0, value=100.0, step=10.0)
        note=st.text_input("Note")
        if st.form_submit_button("Save expense"):
            st.session_state.expenses=pd.concat([st.session_state.expenses,pd.DataFrame([{"date":d,"category":category,"amount":amount,"note":note}])],ignore_index=True)
            st.rerun()
    exp=st.session_state.expenses
    if not exp.empty:
        st.dataframe(exp.sort_values("date",ascending=False),use_container_width=True,hide_index=True)
        st.metric("Total recorded expenses",money(exp["amount"].sum()))
        by=exp.groupby("category",as_index=False)["amount"].sum()
        st.plotly_chart(px.pie(by,names="category",values="amount",hole=.45,title="Spending by category"),use_container_width=True)
        st.download_button("Download expenses CSV",exp.to_csv(index=False),"finmind_expenses.csv","text/csv")
        if st.button("Clear expenses"):
            st.session_state.expenses=pd.DataFrame(columns=["date","category","amount","note"])
            st.rerun()

else:
    st.subheader("AI Financial Assistant")
    st.write("Ask about budgeting, investing concepts, diversification, or the data you enter in this app.")
    question=st.text_area("Your question",placeholder="How can I reduce my monthly expenses?")
    if st.button("Ask FinMind AI",type="primary"):
        if not question.strip():
            st.warning("Enter a question first.")
        elif os.getenv("GEMINI_API_KEY"):
            try:
                from google import genai
                client=genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
                prompt=f"""You are FinMind AI, an educational finance assistant. Be cautious, explain uncertainty, do not guarantee returns or give personalized buy/sell orders. User question: {question}"""
                response=client.models.generate_content(model="gemini-2.0-flash",contents=prompt)
                st.markdown(response.text)
            except Exception as e:
                st.error(f"AI request failed: {e}")
        else:
            st.warning("AI API key not configured. Add GEMINI_API_KEY to your environment to enable the live chatbot.")
            st.markdown("**Demo guidance:** Track income and expenses for at least one month, set a realistic savings target, keep emergency savings separate, and understand risk before investing.")
    st.caption("The chatbot is educational and does not provide regulated financial advice.")
