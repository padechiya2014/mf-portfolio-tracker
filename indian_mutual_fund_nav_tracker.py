import requests
import pandas as pd
import numpy as np
import streamlit as st
import sqlite3
from datetime import datetime, date
from io import BytesIO

st.set_page_config(page_title="Indian Mutual Fund Portfolio Tracker", layout="wide")

API_BASE = "https://api.mfapi.in"
TIMEOUT = 20
DB_FILE = "mf_tracker.db"


# ----------------------------
# Database helpers
# ----------------------------
def get_connection():
    return sqlite3.connect(DB_FILE, check_same_thread=False)


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS holdings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fund_code TEXT NOT NULL,
            fund_name TEXT NOT NULL,
            txn_type TEXT NOT NULL,
            txn_date TEXT NOT NULL,
            amount REAL NOT NULL,
            units REAL,
            nav_used REAL
        )
        """
    )
    conn.commit()
    conn.close()


init_db()


# ----------------------------
# API helpers
# ----------------------------
def search_schemes(query: str):
    if not query.strip():
        return []
    url = f"{API_BASE}/mf/search"
    r = requests.get(url, params={"q": query}, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    return data if isinstance(data, list) else []


@st.cache_data(ttl=12 * 60 * 60)
def get_scheme_history(scheme_code: str):
    url = f"{API_BASE}/mf/{scheme_code}"
    r = requests.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=12 * 60 * 60)
def get_nav_df(scheme_code: str) -> pd.DataFrame:
    raw = get_scheme_history(scheme_code)
    nav_items = raw.get("data", [])
    df = pd.DataFrame(nav_items)
    if df.empty:
        return df
    df = df.rename(columns={"date": "Date", "nav": "NAV"})
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")
    df["NAV"] = pd.to_numeric(df["NAV"], errors="coerce")
    df = df.dropna(subset=["Date", "NAV"]).sort_values("Date").reset_index(drop=True)
    return df


# ----------------------------
# Analytics helpers
# ----------------------------
def compute_monthly_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    monthly = df.set_index("Date").resample("ME").last().dropna().reset_index()
    monthly["Month"] = monthly["Date"].dt.strftime("%Y-%m")
    monthly["MoM Return %"] = (monthly["NAV"].pct_change() * 100).round(2)
    monthly["NAV"] = monthly["NAV"].round(4)
    return monthly[["Month", "Date", "NAV", "MoM Return %"]]


def compute_yearly_returns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    yearly = df.set_index("Date").resample("YE").last().dropna().reset_index()
    yearly["Year"] = yearly["Date"].dt.year
    yearly["Year-End NAV"] = yearly["NAV"].round(4)
    yearly["Yearly Return %"] = (yearly["NAV"].pct_change() * 100).round(2)
    return yearly[["Year", "Date", "Year-End NAV", "Yearly Return %"]]


def nearest_nav_on_or_after(nav_df: pd.DataFrame, txn_date: pd.Timestamp):
    filtered = nav_df[nav_df["Date"] >= txn_date]
    if filtered.empty:
        filtered = nav_df[nav_df["Date"] <= txn_date].tail(1)
    if filtered.empty:
        return None, None
    row = filtered.iloc[0]
    return float(row["NAV"]), pd.Timestamp(row["Date"])


def xnpv(rate, cashflows):
    if rate <= -1:
        return np.inf
    t0 = cashflows[0][0]
    return sum(cf / ((1 + rate) ** ((dt - t0).days / 365.0)) for dt, cf in cashflows)


def xirr(cashflows, guess=0.12):
    if len(cashflows) < 2:
        return None
    amounts = [cf for _, cf in cashflows]
    if not (any(x < 0 for x in amounts) and any(x > 0 for x in amounts)):
        return None

    low, high = -0.9999, 10.0
    f_low = xnpv(low, cashflows)
    f_high = xnpv(high, cashflows)

    expand_count = 0
    while f_low * f_high > 0 and expand_count < 20:
        high *= 2
        f_high = xnpv(high, cashflows)
        expand_count += 1
        if high > 1_000:
            return None

    if f_low * f_high > 0:
        return None

    for _ in range(200):
        mid = (low + high) / 2
        f_mid = xnpv(mid, cashflows)
        if abs(f_mid) < 1e-7:
            return round(mid * 100, 2)
        if f_low * f_mid < 0:
            high = mid
            f_high = f_mid
        else:
            low = mid
            f_low = f_mid
    return round(mid * 100, 2)


def get_all_transactions() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM holdings ORDER BY txn_date ASC, id ASC", conn)
    conn.close()
    if not df.empty:
        df["txn_date"] = pd.to_datetime(df["txn_date"])
    return df


def add_transaction(fund_code, fund_name, txn_type, txn_date, amount):
    nav_df = get_nav_df(fund_code)
    if nav_df.empty:
        raise ValueError("No NAV history available for selected fund.")
    nav_used, actual_nav_date = nearest_nav_on_or_after(nav_df, pd.Timestamp(txn_date))
    if nav_used is None:
        raise ValueError("Could not determine NAV for the transaction date.")

    units = amount / nav_used if txn_type in ["Lumpsum", "SIP"] else None

    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO holdings (fund_code, fund_name, txn_type, txn_date, amount, units, nav_used)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(fund_code),
            fund_name,
            txn_type,
            pd.Timestamp(txn_date).strftime("%Y-%m-%d"),
            float(amount),
            None if units is None else float(units),
            float(nav_used),
        ),
    )
    conn.commit()
    conn.close()
    return nav_used, actual_nav_date


def delete_transaction(txn_id: int):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM holdings WHERE id = ?", (txn_id,))
    conn.commit()
    conn.close()


def build_portfolio_summary(txns: pd.DataFrame):
    if txns.empty:
        return pd.DataFrame(), 0.0, 0.0, None

    rows = []
    portfolio_cashflows = []
    today = pd.Timestamp(date.today())

    for fund_code, group in txns.groupby("fund_code"):
        fund_name = group["fund_name"].iloc[0]
        invested = group["amount"].sum()
        units = group["units"].fillna(0).sum()
        nav_df = get_nav_df(str(fund_code))
        if nav_df.empty:
            latest_nav = np.nan
            current_value = np.nan
            fund_xirr = None
        else:
            latest_nav = float(nav_df.iloc[-1]["NAV"])
            current_value = units * latest_nav
            cashflows = [(pd.Timestamp(d), -float(a)) for d, a in zip(group["txn_date"], group["amount"])]
            cashflows.append((today, float(current_value)))
            fund_xirr = xirr(cashflows)
            portfolio_cashflows.extend([(pd.Timestamp(d), -float(a)) for d, a in zip(group["txn_date"], group["amount"])])

        abs_return = current_value - invested if pd.notna(current_value) else np.nan
        pct_return = (abs_return / invested * 100) if invested else np.nan

        rows.append(
            {
                "Fund Code": fund_code,
                "Fund Name": fund_name,
                "Invested Amount": round(invested, 2),
                "Units": round(units, 4),
                "Latest NAV": None if pd.isna(latest_nav) else round(latest_nav, 4),
                "Current Value": None if pd.isna(current_value) else round(current_value, 2),
                "Gain/Loss": None if pd.isna(abs_return) else round(abs_return, 2),
                "Return %": None if pd.isna(pct_return) else round(pct_return, 2),
                "XIRR %": fund_xirr,
            }
        )

    summary_df = pd.DataFrame(rows).sort_values("Current Value", ascending=False, na_position="last")
    total_invested = summary_df["Invested Amount"].sum()
    total_value = summary_df["Current Value"].fillna(0).sum()
    portfolio_cashflows.append((today, float(total_value)))
    portfolio_xirr = xirr(sorted(portfolio_cashflows, key=lambda x: x[0])) if total_value > 0 else None
    return summary_df, round(total_invested, 2), round(total_value, 2), portfolio_xirr


def build_monthly_portfolio_report(txns: pd.DataFrame):
    if txns.empty:
        return pd.DataFrame()

    txns = txns.copy()
    txns["Month"] = txns["txn_date"].dt.to_period("M").astype(str)
    invested_by_month = txns.groupby("Month", as_index=False)["amount"].sum().rename(columns={"amount": "Invested During Month"})

    cumulative_rows = []
    for month in invested_by_month["Month"]:
        month_end = pd.Period(month).end_time.normalize()
        value = 0.0
        for fund_code, group in txns[txns["txn_date"] <= month_end].groupby("fund_code"):
            units = group["units"].fillna(0).sum()
            nav_df = get_nav_df(str(fund_code))
            if nav_df.empty:
                continue
            month_nav_df = nav_df[nav_df["Date"] <= month_end]
            if month_nav_df.empty:
                continue
            nav = float(month_nav_df.iloc[-1]["NAV"])
            value += units * nav
        cumulative_rows.append({"Month": month, "Portfolio Value": round(value, 2)})

    value_df = pd.DataFrame(cumulative_rows)
    report = invested_by_month.merge(value_df, on="Month", how="left")
    report["Cumulative Invested"] = report["Invested During Month"].cumsum().round(2)
    report["Gain/Loss"] = (report["Portfolio Value"] - report["Cumulative Invested"]).round(2)
    report["Monthly Portfolio Return %"] = ((report["Portfolio Value"] / report["Cumulative Invested"] - 1) * 100).replace([np.inf, -np.inf], np.nan).round(2)
    return report


def build_excel(summary_df, txn_df, monthly_report_df, selected_nav_views):
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        summary_df.to_excel(writer, index=False, sheet_name="Portfolio Summary")
        txn_df.to_excel(writer, index=False, sheet_name="Transactions")
        monthly_report_df.to_excel(writer, index=False, sheet_name="Monthly Report")
        for sheet_name, df in selected_nav_views.items():
            safe_name = sheet_name[:31]
            df.to_excel(writer, index=False, sheet_name=safe_name)
    output.seek(0)
    return output.getvalue()


# ----------------------------
# UI
# ----------------------------
st.title("Indian Mutual Fund Portfolio Tracker")
st.caption("Track multiple funds, record SIP and lumpsum investments, calculate XIRR, and generate a monthly portfolio report.")

with st.sidebar:
    st.header("Add transaction")
    search_query = st.text_input("Search mutual fund scheme", placeholder="e.g. HDFC flexi cap")
    selected_code = None
    selected_name = None

    if search_query:
        try:
            matches = search_schemes(search_query)
            if matches:
                options = {
                    f"{item.get('schemeName', 'Unknown')} ({item.get('schemeCode', '')})": item
                    for item in matches[:30]
                }
                selected_label = st.selectbox("Pick a scheme", list(options.keys()))
                selected = options[selected_label]
                selected_code = str(selected.get("schemeCode"))
                selected_name = selected.get("schemeName")
            else:
                st.warning("No schemes found.")
        except Exception as exc:
            st.error(f"Scheme search failed: {exc}")

    txn_type = st.selectbox("Transaction type", ["Lumpsum", "SIP"])
    txn_date = st.date_input("Transaction date", value=date.today())
    amount = st.number_input("Amount invested (₹)", min_value=0.0, step=500.0)

    if st.button("Add investment", use_container_width=True):
        if not selected_code or not selected_name:
            st.error("Please search and select a mutual fund scheme first.")
        elif amount <= 0:
            st.error("Please enter an amount greater than zero.")
        else:
            try:
                nav_used, actual_nav_date = add_transaction(selected_code, selected_name, txn_type, txn_date, amount)
                st.success(f"Added successfully. NAV used: {nav_used:.4f} from {actual_nav_date.strftime('%d-%b-%Y')}")
                st.cache_data.clear()
            except Exception as exc:
                st.error(str(exc))

    st.markdown("---")
    st.subheader("Monthly automation")
    report_day = st.selectbox("Report day of month", list(range(1, 29)), index=0)
    report_email = st.text_input("Email recipient", placeholder="someone@example.com")
    st.info("This MVP creates the report inside the app and exports Excel. To fully automate email delivery, schedule this script with Windows Task Scheduler and add SMTP email sending.")


transactions_df = get_all_transactions()
summary_df, total_invested, total_value, portfolio_xirr = build_portfolio_summary(transactions_df)
monthly_report_df = build_monthly_portfolio_report(transactions_df)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Funds Tracked", int(summary_df.shape[0]) if not summary_df.empty else 0)
col2.metric("Total Invested", f"₹{total_invested:,.2f}")
col3.metric("Current Value", f"₹{total_value:,.2f}")
col4.metric("Portfolio XIRR %", "-" if portfolio_xirr is None else f"{portfolio_xirr}%")

st.subheader("Portfolio dashboard")
if not summary_df.empty:
    c1, c2 = st.columns(2)
    with c1:
        st.write("Fund-wise current value")
        st.bar_chart(summary_df.set_index("Fund Name")[["Current Value"]])
    with c2:
        st.write("Fund-wise XIRR %")
        chart_df = summary_df[["Fund Name", "XIRR %"]].dropna().set_index("Fund Name")
        if not chart_df.empty:
            st.bar_chart(chart_df)
        else:
            st.info("Not enough data yet for XIRR chart.")
else:
    st.info("No transactions yet. Add a fund investment from the left panel.")

st.subheader("Portfolio summary")
if not summary_df.empty:
    st.dataframe(summary_df, use_container_width=True, hide_index=True)
else:
    st.write("No holdings yet.")

st.subheader("Monthly report")
if not monthly_report_df.empty:
    st.dataframe(monthly_report_df, use_container_width=True, hide_index=True)
    monthly_chart = monthly_report_df.set_index("Month")[["Portfolio Value", "Cumulative Invested"]]
    st.line_chart(monthly_chart)
else:
    st.write("Monthly report will appear after you add transactions.")

st.subheader("Transactions")
if not transactions_df.empty:
    display_txn = transactions_df.copy()
    display_txn["txn_date"] = display_txn["txn_date"].dt.strftime("%Y-%m-%d")
    st.dataframe(display_txn, use_container_width=True, hide_index=True)

    delete_id = st.number_input("Enter transaction ID to delete", min_value=0, step=1)
    if st.button("Delete transaction"):
        if delete_id > 0:
            delete_transaction(int(delete_id))
            st.success("Transaction deleted. Refreshing...")
            st.rerun()
else:
    st.write("No transactions recorded yet.")

st.subheader("Fund analytics")
selected_nav_views = {}
if not summary_df.empty:
    fund_options = {f"{row['Fund Name']} ({row['Fund Code']})": str(row['Fund Code']) for _, row in summary_df.iterrows()}
    chosen_funds = st.multiselect("Select funds to inspect", list(fund_options.keys()))

    for label in chosen_funds:
        code = fund_options[label]
        nav_df = get_nav_df(code)
        if nav_df.empty:
            st.warning(f"No NAV data found for {label}")
            continue
        monthly_df = compute_monthly_table(nav_df)
        yearly_df = compute_yearly_returns(nav_df)
        selected_nav_views[f"{code}_monthly"] = monthly_df
        selected_nav_views[f"{code}_yearly"] = yearly_df

        st.markdown(f"### {label}")
        nav_chart = nav_df.set_index("Date")[["NAV"]]
        st.line_chart(nav_chart)
        left, right = st.columns(2)
        with left:
            st.write("Month-to-month NAV")
            st.dataframe(monthly_df, use_container_width=True, hide_index=True)
        with right:
            st.write("Yearly returns")
            st.dataframe(yearly_df, use_container_width=True, hide_index=True)

if not summary_df.empty:
    export_bytes = build_excel(summary_df, transactions_df, monthly_report_df, selected_nav_views)
    st.download_button(
        "Download portfolio report (Excel)",
        data=export_bytes,
        file_name=f"mf_portfolio_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

st.markdown("---")
st.subheader("How to automate the monthly report")
st.markdown(
    f"""
1. Keep this project in a fixed folder on your Windows machine.
2. Create a batch file that activates the virtual environment and runs this Streamlit app.
3. Use **Windows Task Scheduler** to run it on day **{report_day}** of every month.
4. For full email automation, add an SMTP function that exports the Excel report and emails it to **{report_email or 'your recipient'}**.
5. A practical next step is to split analytics into a reusable Python module and create a separate `monthly_report_job.py` script that runs without the UI.
"""
)

st.info("This is an MVP+. It supports multiple funds, SIP and lumpsum transaction tracking, XIRR, dashboarding, and downloadable monthly reporting. The final step for true automation is adding a scheduled background script plus email delivery.")
