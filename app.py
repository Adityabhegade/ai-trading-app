import streamlit as st
import yfinance as yf
import pandas as pd
import ta
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="AI Trading App", layout="wide")

# =========================
# TELEGRAM
# =========================
BOT_TOKEN = "PASTE_TOKEN"
CHAT_ID = "PASTE_CHAT_ID"

def send_telegram(msg):
    try:
        url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

        requests.post(url, data={
            "chat_id": CHAT_ID,
            "text": msg
        })

    except:
        pass


# =========================
# SIDEBAR
# =========================
st.sidebar.title("📊 AI Trading Panel")

page = st.sidebar.radio(
    "Menu",
    [
        "📈 Live Trading",
        "💼 Portfolio",
        "📊 Long Term",
        "💰 Mutual Fund"
    ]
)


# =========================
# LIVE PRICE
# =========================
def get_price(ticker):

    data = yf.download(
        ticker,
        period="1d",
        interval="1m"
    )

    if data.empty:
        return None

    close = data["Close"]

    if isinstance(close, pd.DataFrame):
        close = close.squeeze()

    return float(close.iloc[-1])


# =========================
# MODEL
# =========================
def generate_trades(ticker):

    data = yf.download(
        ticker,
        period="1mo",
        interval="5m"
    )

    if data.empty or len(data) < 50:
        return pd.DataFrame(), 0

    # FIX MULTI INDEX
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    close = data["Close"]

    if isinstance(close, pd.DataFrame):
        close = close.squeeze()

    # =========================
    # INDICATORS
    # =========================
    data["RSI"] = ta.momentum.RSIIndicator(close).rsi()

    data["EMA20"] = close.ewm(span=20).mean()

    data["EMA50"] = close.ewm(span=50).mean()

    # =========================
    # TARGET
    # =========================
    data["Target"] = (
        close.shift(-3) > close
    ).astype(int)

    data = data.dropna()

    # =========================
    # FEATURES
    # =========================
    X = data[[
        "RSI",
        "EMA20",
        "EMA50"
    ]]

    y = data["Target"]

    # =========================
    # TRAIN TEST
    # =========================
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        shuffle=False
    )

    # =========================
    # MODEL
    # =========================
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(
        y_test,
        preds
    )

    trades = []

    # =========================
    # CREATE TRADES
    # =========================
    for i in range(-10, -1):

        row = data.iloc[i]

        price = float(row["Close"])

        features = [[
            row["RSI"],
            row["EMA20"],
            row["EMA50"]
        ]]

        pred = model.predict(features)[0]

        probs = model.predict_proba(features)[0]

        confidence = max(probs)

        # BUY
        if pred == 1:

            signal = "BUY 🟢"

            target = price * 1.005

            sl = price * 0.997

        # SELL
        else:

            signal = "SELL 🔴"

            target = price * 0.995

            sl = price * 1.003

        trades.append({
            "Stock": ticker,
            "Signal": signal,
            "Entry": round(price, 2),
            "Target": round(target, 2),
            "SL": round(sl, 2),
            "Accuracy (%)": round(confidence * 100, 2)
        })

    df = pd.DataFrame(trades)

    # TOP 5
    df = df.sort_values(
        by="Accuracy (%)",
        ascending=False
    ).head(5)

    df = df.reset_index(drop=True)

    return df, round(acc * 100, 2)


# =========================
# SESSION
# =========================
if "portfolio" not in st.session_state:
    st.session_state["portfolio"] = []


# =========================
# LIVE TRADING
# =========================
if page == "📈 Live Trading":

    st.title("🚀 AI Live Trading Dashboard")

    markets = {
        "NIFTY": "^NSEI",
        "BANKNIFTY": "^NSEBANK",
        "GOLD": "GC=F",
        "BTC": "BTC-USD"
    }

    market = st.selectbox(
        "Select Market",
        list(markets.keys())
    )

    ticker = markets[market]

    df, acc = generate_trades(ticker)

    st.metric(
        "📊 Model Accuracy",
        f"{acc}%"
    )

    if df.empty:

        st.warning("No trades available")

    else:

        st.subheader("🔥 Top 5 AI Trades")

        st.dataframe(
            df,
            use_container_width=True
        )

        idx = st.selectbox(
            "Select Trade",
            df.index
        )

        if st.button("➕ Add Trade"):

            trade = df.loc[idx].to_dict()

            st.session_state["portfolio"].append(trade)

            send_telegram(
                f"🚀 NEW TRADE\n\n"
                f"{trade}"
            )

            st.success("Trade Added Successfully")


# =========================
# PORTFOLIO
# =========================
elif page == "💼 Portfolio":

    st.title("💼 Portfolio Tracker")

    if not st.session_state["portfolio"]:

        st.info("No trades yet")

    else:

        total = 0

        for trade in st.session_state["portfolio"]:

            live = get_price(trade["Stock"])

            if live is None:
                continue

            # BUY
            if "BUY" in trade["Signal"]:

                pnl = live - trade["Entry"]

            # SELL
            else:

                pnl = trade["Entry"] - live

            total += pnl

            # STATUS
            status = "RUNNING"

            if "BUY" in trade["Signal"]:

                if live >= trade["Target"]:
                    status = "TARGET HIT 🎯"

                elif live <= trade["SL"]:
                    status = "STOPLOSS HIT ❌"

            else:

                if live <= trade["Target"]:
                    status = "TARGET HIT 🎯"

                elif live >= trade["SL"]:
                    status = "STOPLOSS HIT ❌"

            st.markdown(f"""
            ### 📊 {trade['Stock']}

            - Signal: {trade['Signal']}
            - Entry: {trade['Entry']}
            - Live: {round(live,2)}
            - Target: {trade['Target']}
            - Stoploss: {trade['SL']}
            - Accuracy: {trade['Accuracy (%)']}%
            - P&L: {round(pnl,2)}
            - Status: {status}
            """)

        st.success(
            f"💰 Total P&L: {round(total,2)}"
        )


# =========================
# LONG TERM
# =========================
elif page == "📊 Long Term":

    st.title("📈 Long Term Investment")

    long_term_stocks = [
        "RELIANCE.NS",
        "TCS.NS",
        "INFY.NS",
        "HDFCBANK.NS",
        "ICICIBANK.NS",
        "LT.NS",
        "SBIN.NS",
        "ITC.NS"
    ]

    stock = st.selectbox(
        "Select Long Term Stock",
        long_term_stocks
    )

    df, acc = generate_trades(stock)

    st.metric(
        "📊 Model Accuracy",
        f"{acc}%"
    )

    st.subheader("🔥 Top Long Term Trades")

    st.dataframe(
        df,
        use_container_width=True
    )


# =========================
# MUTUAL FUND
# =========================
elif page == "💰 Mutual Fund":

    st.title("💰 Mutual Fund Style Stocks")

    mf_stocks = [
        "HDFCBANK.NS",
        "ICICIBANK.NS",
        "INFY.NS",
        "TCS.NS",
        "RELIANCE.NS",
        "ITC.NS",
        "LT.NS"
    ]

    stock = st.selectbox(
        "Select Mutual Fund Stock",
        mf_stocks
    )

    df, acc = generate_trades(stock)

    st.metric(
        "📊 Model Accuracy",
        f"{acc}%"
    )

    st.subheader("🔥 Top Mutual Fund Trades")

    st.dataframe(
        df,
        use_container_width=True
    )