import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import io
from datetime import datetime, date
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="SpendSee", page_icon="💸", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; background-color: #0d1117; color: #e6edf3; }
[data-testid="stSidebar"] { background: #161b22; border-right: 1px solid #30363d; }
[data-testid="stSidebar"] * { color: #e6edf3 !important; }
h1,h2,h3 { font-family: 'Syne', sans-serif !important; }
[data-testid="stMetric"] { background: #1c2333; border: 1px solid #30363d; border-radius: 12px; padding: 16px 20px; }
[data-testid="stMetric"] label { color: #8b949e !important; font-size:13px; }
[data-testid="stMetric"] [data-testid="stMetricValue"] { font-family: 'Syne', sans-serif; font-size: 26px !important; color: #00c9b1 !important; }
.stButton > button { background: linear-gradient(135deg, #00c9b1, #00a896); color: #000 !important; font-family: 'Syne', sans-serif; font-weight: 700; border: none; border-radius: 8px; padding: 10px 22px; }
[data-testid="stFileUploader"] { background: #1c2333; border: 1px dashed #00c9b1; border-radius: 12px; padding: 16px; }
[data-testid="stTabs"] button { font-family: 'Syne', sans-serif !important; font-weight: 600; color: #8b949e !important; }
[data-testid="stTabs"] button[aria-selected="true"] { color: #00c9b1 !important; border-bottom-color: #00c9b1 !important; }
.ss-card { background: #1c2333; border: 1px solid #30363d; border-radius: 14px; padding: 20px 24px; margin-bottom: 16px; }
.ss-card h4 { font-family: 'Syne', sans-serif; color: #00c9b1; margin-top: 0; font-size: 15px; letter-spacing: 0.5px; text-transform: uppercase; }
.hero-title { font-family: 'Syne', sans-serif; font-size: 52px; font-weight: 800; background: linear-gradient(135deg, #00c9b1 0%, #f6b93b 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; line-height: 1.1; margin-bottom: 8px; }
.hero-sub { font-family: 'DM Sans', sans-serif; color: #8b949e; font-size: 18px; font-weight: 300; }
.badge { display:inline-block; background: rgba(0,201,177,0.12); color: #00c9b1; border: 1px solid rgba(0,201,177,0.3); border-radius: 20px; padding: 3px 12px; font-size: 12px; font-weight: 600; font-family: 'Syne', sans-serif; margin-right: 8px; }
.leakage-item { display: flex; align-items: center; gap: 10px; background: rgba(248,81,73,0.08); border-left: 3px solid #f85149; border-radius: 0 8px 8px 0; padding: 10px 14px; margin-bottom: 8px; font-size: 14px; }
</style>
""", unsafe_allow_html=True)

# ── CATEGORY RULES ──────────────────────────
CATEGORY_RULES = {
    "Food & Dining": ["swiggy","zomato","food","restaurant","cafe","coffee","dominos","pizza","burger","hotel","dhaba","mcdonalds","kfc","starbucks","dining"],
    "Groceries": ["grocery","supermarket","bigbasket","blinkit","grofers","vegetables","fruit","reliance fresh","dmart","market","store","kirana"],
    "Transport": ["uber","ola","rapido","bus","metro","auto","petrol","diesel","fuel","parking","cab","taxi","train","flight","irctc","toll","pass"],
    "Shopping": ["amazon","flipkart","myntra","ajio","nykaa","meesho","shopping","purchase","mall","buy","order","clothing","apparel","shoes","electronics"],
    "Utilities": ["electricity","water","gas","bill","broadband","wifi","internet","recharge","mobile","phone","dth","jio","airtel","vi","bsnl","tata"],
    "Rent & Housing": ["rent","maintenance","society","housing","flat","pg","hostel","lease"],
    "Health & Medical": ["medical","medicine","pharmacy","hospital","doctor","clinic","health","diagnostic","lab","apollo","consultation","chemist"],
    "Entertainment": ["netflix","amazon prime","hotstar","spotify","youtube","gaming","movie","theatre","pvr","inox","subscription","entertainment","ott"],
    "Fitness": ["gym","fitness","yoga","zumba","membership","cult","healthify"],
    "Education": ["book","course","udemy","coursera","education","school","college","fee","tuition","library","stationery"],
    "Insurance": ["insurance","premium","lic","policy","term"],
    "ATM / Cash": ["atm","withdrawal","cash"],
    "Savings / Transfers": ["savings","transfer","fd","mutual fund","sip","investment","recurring"],
}

CAT_COLORS = {
    "Food & Dining":"#f6b93b","Groceries":"#3fb950","Transport":"#58a6ff",
    "Shopping":"#f78166","Utilities":"#d2a8ff","Rent & Housing":"#00c9b1",
    "Health & Medical":"#ffa657","Entertainment":"#ff7b72","Fitness":"#7ee787",
    "Education":"#79c0ff","Insurance":"#a5d6ff","ATM / Cash":"#e3b341",
    "Savings / Transfers":"#56d364","Income":"#3fb950","Others":"#6e7681",
}

def L(fig, **kw):
    """Safe layout — never conflicts"""
    base = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#8b949e"),
        title_font=dict(family="Syne", color="#e6edf3", size=16),
        margin=dict(t=50, b=30, l=10, r=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#8b949e")),
        xaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d"),
        yaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d"),
    )
    base.update(kw)
    fig.update_layout(**base)
    return fig

def categorize(desc, txn_type):
    if txn_type == "Credit":
        return "Income"
    d = str(desc).lower()
    for cat, kws in CATEGORY_RULES.items():
        if any(k in d for k in kws):
            return cat
    return "Others"

def process(df):
    df.columns = [c.strip() for c in df.columns]
    cm = {}
    for c in df.columns:
        cl = c.lower()
        if "date" in cl: cm[c]="Date"
        elif "desc" in cl or "narr" in cl or "particular" in cl: cm[c]="Description"
        elif "amount" in cl or "amt" in cl: cm[c]="Amount"
        elif "type" in cl or "cr" in cl or "debit" in cl: cm[c]="Type"
    df = df.rename(columns=cm)
    if not all(c in df.columns for c in ["Date","Description","Amount"]):
        st.error("CSV must have Date, Description, Amount columns"); return pd.DataFrame()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce").fillna(0)
    if "Type" not in df.columns:
        df["Type"] = df["Amount"].apply(lambda x: "Credit" if x > 0 else "Debit")
    df["Type"] = df["Type"].str.strip().str.capitalize()
    df["Amount"] = df["Amount"].abs()
    df["Category"] = df.apply(lambda r: categorize(r["Description"], r["Type"]), axis=1)
    df["Month"] = df["Date"].dt.to_period("M").astype(str)
    df["MonthName"] = df["Date"].dt.strftime("%b %Y")
    return df.sort_values("Date")

def process_manual(lst):
    if not lst: return pd.DataFrame()
    df = pd.DataFrame(lst)
    df["Type"] = "Debit"
    df["Category"] = df.apply(lambda r: categorize(r["Description"], r["Type"]), axis=1)
    df["Date"] = pd.to_datetime(df["Date"])
    df["Month"] = df["Date"].dt.to_period("M").astype(str)
    df["MonthName"] = df["Date"].dt.strftime("%b %Y")
    return df

# ── SESSION STATE ────────────────────────────
if "bank_df" not in st.session_state: st.session_state.bank_df = pd.DataFrame()
if "manual_df" not in st.session_state: st.session_state.manual_df = pd.DataFrame()
if "manual_list" not in st.session_state: st.session_state.manual_list = []

SAMPLE_CSV = """Date,Description,Amount,Type
2024-01-01,Salary Credit,45000,Credit
2024-01-03,Swiggy Food Order,450,Debit
2024-01-04,Amazon Purchase,1200,Debit
2024-01-05,Uber Ride,180,Debit
2024-01-06,Electricity Bill,1500,Debit
2024-01-07,Zomato Order,350,Debit
2024-01-08,Grocery Store,800,Debit
2024-01-10,Netflix Subscription,499,Debit
2024-01-11,Petrol Pump,2000,Debit
2024-01-12,Medical Store,650,Debit
2024-01-14,Restaurant Dinner,1200,Debit
2024-01-15,Rent Payment,12000,Debit
2024-01-16,ATM Withdrawal,3000,Debit
2024-01-18,Flipkart Shopping,2500,Debit
2024-01-19,Gym Membership,1000,Debit
2024-01-20,Mobile Recharge,299,Debit
2024-01-25,Freelance Income,8000,Credit
2024-01-29,Insurance Premium,2500,Debit
2024-02-01,Salary Credit,45000,Credit
2024-02-02,Grocery Store,950,Debit
2024-02-03,Zomato Order,420,Debit
2024-02-04,Amazon Purchase,3200,Debit
2024-02-05,Uber Ride,250,Debit
2024-02-06,Water Bill,300,Debit
2024-02-10,Petrol Pump,2200,Debit
2024-02-12,Netflix Subscription,499,Debit
2024-02-14,Restaurant Dinner,1800,Debit
2024-02-15,Rent Payment,12000,Debit
2024-02-16,Gym Membership,1000,Debit
2024-02-24,Freelance Income,5000,Credit
2024-02-27,Insurance Premium,2500,Debit
2024-03-01,Salary Credit,45000,Credit
2024-03-02,Grocery Store,1100,Debit
2024-03-05,Electricity Bill,1800,Debit
2024-03-07,Amazon Purchase,5500,Debit
2024-03-09,Petrol Pump,2500,Debit
2024-03-15,Rent Payment,12000,Debit
2024-03-24,Freelance Income,12000,Credit
2024-03-28,Insurance Premium,2500,Debit"""

# ── SIDEBAR ──────────────────────────────────
with st.sidebar:
    st.markdown("<div style='font-family:Syne;font-size:24px;font-weight:800;background:linear-gradient(135deg,#00c9b1,#f6b93b);-webkit-background-clip:text;-webkit-text-fill-color:transparent;padding:10px 0 4px'>💸 SpendSee</div><div style='color:#8b949e;font-size:12px;margin-bottom:20px'>Smart Financial Analyzer</div>", unsafe_allow_html=True)
    st.markdown("### 📂 Upload Bank Statement")
    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
    if uploaded:
        raw = pd.read_csv(uploaded)
        p = process(raw)
        if not p.empty:
            st.session_state.bank_df = p
            st.success(f"✅ {len(p)} transactions loaded")
    with st.expander("📄 CSV Format Guide"):
        st.markdown("Columns needed: **Date, Description, Amount, Type** (Credit/Debit)")
        st.download_button("⬇️ Download Sample CSV", data=SAMPLE_CSV, file_name="sample.csv", mime="text/csv")
    st.markdown("---")
    st.markdown("### ✏️ Add Cash Expense")
    with st.form("cf", clear_on_submit=True):
        cd = st.date_input("Date", value=date.today())
        cdesc = st.text_input("Description", placeholder="e.g. Tea stall")
        camt = st.number_input("Amount (₹)", min_value=0.0, step=10.0)
        if st.form_submit_button("➕ Add") and cdesc and camt > 0:
            st.session_state.manual_list.append({"Date":str(cd),"Description":cdesc,"Amount":camt})
            st.session_state.manual_df = process_manual(st.session_state.manual_list)
            st.success("Added!")
    if st.session_state.manual_list:
        st.markdown(f"**{len(st.session_state.manual_list)}** cash entries added")
        if st.button("🗑️ Clear"): st.session_state.manual_list=[]; st.session_state.manual_df=pd.DataFrame()
    st.markdown("---")
    st.markdown("<div style='color:#8b949e;font-size:11px;line-height:1.8'><b style='color:#00c9b1'>Phase 2 — 100% Complete</b><br>✅ Data Upload<br>✅ Categorization<br>✅ Dashboard<br>✅ Manual Entry<br>✅ Anomaly Detection<br>✅ Savings Prediction<br>✅ Budget Recommender<br>✅ AI Budget Advisor</div>", unsafe_allow_html=True)

# ── COMBINE ──────────────────────────────────
frames = [f for f in [st.session_state.bank_df, st.session_state.manual_df] if not f.empty]
df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

# ── HERO ─────────────────────────────────────
st.markdown("<div style='padding:30px 0 10px'><div class='hero-title'>SpendSee</div><div class='hero-sub'>Smart Financial Analyzer & Budget Tracker</div><div style='margin-top:14px'><span class='badge'>ML Powered</span><span class='badge'>Auto-Categorization</span><span class='badge'>Anomaly Detection</span><span class='badge'>Savings Predictor</span><span class='badge'>Budget AI</span></div></div>", unsafe_allow_html=True)

if df.empty:
    st.markdown("---")
    c1,c2,c3 = st.columns(3)
    for col, icon, title, desc in [
        (c1,"📁","Upload Bank Statement","Export your bank statement as CSV and upload via sidebar."),
        (c2,"🏷️","Auto Categorization","SpendSee uses ML to sort transactions into categories."),
        (c3,"📊","Get Insights","View spending breakdowns, trends, and savings potential."),
    ]:
        with col:
            st.markdown(f"<div class='ss-card'><h4>{title}</h4><div style='font-size:32px;margin-bottom:8px'>{icon}</div><p style='color:#8b949e;font-size:13px'>{desc}</p></div>", unsafe_allow_html=True)
    st.info("👈 Upload your bank statement CSV in the sidebar to get started!")
    st.stop()

expenses_df = df[df["Type"]=="Debit"].copy()
income_df   = df[df["Type"]=="Credit"].copy()
months = sorted(df["Month"].unique())
sel = st.multiselect("Filter by Month", months, default=months)
if sel:
    df_f = df[df["Month"].isin(sel)]
    exp_f = expenses_df[expenses_df["Month"].isin(sel)]
    inc_f = income_df[income_df["Month"].isin(sel)]
else:
    df_f, exp_f, inc_f = df, expenses_df, income_df

total_income  = inc_f["Amount"].sum()
total_expense = exp_f["Amount"].sum()
net_savings   = total_income - total_expense
savings_rate  = (net_savings/total_income*100) if total_income>0 else 0
top_cat = exp_f.groupby("Category")["Amount"].sum().idxmax() if not exp_f.empty else "N/A"

st.markdown("---")
c1,c2,c3,c4,c5 = st.columns(5)
c1.metric("💰 Total Income",   f"₹{total_income:,.0f}")
c2.metric("💸 Total Expenses", f"₹{total_expense:,.0f}")
c3.metric("🏦 Net Savings",    f"₹{net_savings:,.0f}", delta=f"{savings_rate:.1f}% rate")
c4.metric("📋 Transactions",   len(df_f))
c5.metric("🔝 Top Spend",      top_cat)

st.markdown("<br>", unsafe_allow_html=True)
tab1,tab2,tab3,tab4,tab5,tab6,tab7 = st.tabs(["📊 Overview","🏷️ Categories","📅 Monthly Trends","📋 Transactions","🚨 Anomaly Detection","📈 Savings Prediction","💡 Budget & AI Advisor"])

# ══ TAB 1 ══════════════════════════════════
with tab1:
    cl, cr = st.columns([1.2,1])
    with cl:
        monthly = df_f.groupby(["MonthName","Type"])["Amount"].sum().reset_index()
        fig = go.Figure()
        for t, color in [("Credit","#3fb950"),("Debit","#f85149")]:
            d = monthly[monthly["Type"]==t]
            fig.add_trace(go.Bar(name=t, x=d["MonthName"], y=d["Amount"], marker_color=color, marker_cornerradius=4))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans", color="#8b949e"),
            title="Income vs Expenses by Month", title_font=dict(family="Syne", color="#e6edf3", size=16),
            barmode="group", margin=dict(t=50,b=30,l=10,r=10),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#8b949e")),
            xaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d"),
            yaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d"),
        )
        st.plotly_chart(fig, use_container_width=True)

    with cr:
        fig2 = go.Figure(go.Indicator(
            mode="gauge+number+delta", value=savings_rate,
            number={"suffix":"%","font":{"family":"Syne","size":36,"color":"#e6edf3"}},
            delta={"reference":20,"valueformat":".1f","increasing":{"color":"#3fb950"},"decreasing":{"color":"#f85149"}},
            title={"text":"Savings Rate","font":{"family":"Syne","color":"#e6edf3","size":16}},
            gauge={"axis":{"range":[0,100],"tickcolor":"#8b949e"},"bar":{"color":"#00c9b1","thickness":0.3},
                   "bgcolor":"#1c2333","bordercolor":"#30363d",
                   "steps":[{"range":[0,10],"color":"rgba(248,81,73,0.2)"},{"range":[10,25],"color":"rgba(246,185,59,0.2)"},{"range":[25,100],"color":"rgba(63,185,80,0.15)"}],
                   "threshold":{"line":{"color":"#f6b93b","width":3},"thickness":0.75,"value":20}}
        ))
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(family="DM Sans",color="#8b949e"), margin=dict(t=30,b=10,l=20,r=20), height=280)
        st.plotly_chart(fig2, use_container_width=True)
        n_months = max(len(sel),1)
        st.markdown(f"<div class='ss-card'><h4>💡 Quick Summary</h4><div style='font-size:13px;display:grid;gap:8px'><div style='display:flex;justify-content:space-between'><span style='color:#8b949e'>Avg Monthly Spend</span><span style='font-weight:600'>₹{total_expense/n_months:,.0f}</span></div><div style='display:flex;justify-content:space-between'><span style='color:#8b949e'>Avg Monthly Income</span><span style='color:#3fb950;font-weight:600'>₹{total_income/n_months:,.0f}</span></div><div style='display:flex;justify-content:space-between'><span style='color:#8b949e'>Expense Ratio</span><span style='font-weight:600'>{total_expense/max(total_income,1)*100:.1f}%</span></div></div></div>", unsafe_allow_html=True)

    if not exp_f.empty:
        st.markdown("#### 🗓️ Spending by Day of Week")
        exp_f2 = exp_f.copy()
        exp_f2["DayOfWeek"] = exp_f2["Date"].dt.day_name()
        day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        day_spend = exp_f2.groupby("DayOfWeek")["Amount"].sum().reindex(day_order).fillna(0)
        fig3 = go.Figure(go.Bar(
            x=day_spend.index, y=day_spend.values,
            marker_color=["#f85149" if d in ["Saturday","Sunday"] else "#00c9b1" for d in day_spend.index],
            text=[f"₹{v:,.0f}" for v in day_spend.values], textposition="outside",
            textfont=dict(color="#8b949e", size=11)
        ))
        fig3.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans", color="#8b949e"),
            title="Total Spending by Day of Week", title_font=dict(family="Syne", color="#e6edf3", size=16),
            margin=dict(t=50,b=30,l=10,r=10),
            xaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d"),
            yaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d", title="Amount (₹)"),
        )
        st.plotly_chart(fig3, use_container_width=True)

# ══ TAB 2 ══════════════════════════════════
with tab2:
    if exp_f.empty:
        st.info("No expense data available.")
    else:
        cat_s = exp_f.groupby("Category")["Amount"].agg(["sum","count","mean"]).rename(columns={"sum":"Total","count":"Transactions","mean":"Avg"}).sort_values("Total",ascending=False).reset_index()
        cl2, cr2 = st.columns(2)
        with cl2:
            fig4 = go.Figure(go.Pie(
                labels=cat_s["Category"], values=cat_s["Total"], hole=0.55,
                marker=dict(colors=[CAT_COLORS.get(c,"#6e7681") for c in cat_s["Category"]], line=dict(color="#0d1117",width=2)),
                textinfo="percent", textfont=dict(size=12,color="#e6edf3"),
                hovertemplate="<b>%{label}</b><br>₹%{value:,.0f}<br>%{percent}<extra></extra>"
            ))
            fig4.add_annotation(text=f"<b>₹{total_expense:,.0f}</b>", x=0.5, y=0.5, showarrow=False, font=dict(size=14,color="#e6edf3",family="Syne"))
            fig4.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="DM Sans", color="#8b949e"),
                title="Expense Breakdown", title_font=dict(family="Syne", color="#e6edf3", size=16),
                margin=dict(t=50,b=30,l=10,r=10),
                legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#8b949e"), orientation="v", x=1.05, y=0.5),
            )
            st.plotly_chart(fig4, use_container_width=True)
        with cr2:
            fig5 = go.Figure(go.Bar(
                x=cat_s["Total"], y=cat_s["Category"], orientation="h",
                marker_color=[CAT_COLORS.get(c,"#6e7681") for c in cat_s["Category"]],
                text=[f"₹{v:,.0f}" for v in cat_s["Total"]], textposition="outside",
                textfont=dict(color="#8b949e", size=11),
            ))
            fig5.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="DM Sans", color="#8b949e"),
                title="Spend by Category", title_font=dict(family="Syne", color="#e6edf3", size=16),
                margin=dict(t=50,b=30,l=10,r=10),
                xaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d", title="Amount (₹)"),
                yaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d", autorange="reversed"),
                height=420,
            )
            st.plotly_chart(fig5, use_container_width=True)

        st.markdown("#### 📋 Category Summary")
        cd = cat_s.copy()
        cd["Total"] = cd["Total"].apply(lambda x: f"₹{x:,.2f}")
        cd["Avg"]   = cd["Avg"].apply(lambda x: f"₹{x:,.2f}")
        cd["% Share"] = (exp_f.groupby("Category")["Amount"].sum()/exp_f["Amount"].sum()*100).reindex(cat_s["Category"]).values
        cd["% Share"] = cd["% Share"].apply(lambda x: f"{x:.1f}%")
        st.dataframe(cd, use_container_width=True, hide_index=True)

        st.markdown("#### 🔍 Spending Leakage Detection")
        leak_cats = ["Food & Dining","Entertainment","Shopping","ATM / Cash"]
        leak_data = cat_s[cat_s["Category"].isin(leak_cats)]
        if not leak_data.empty:
            total_leak = leak_data["Total"].apply(lambda x: float(x.replace("₹","").replace(",",""))).sum() if isinstance(leak_data["Total"].iloc[0], str) else leak_data["Total"].sum()
            # recalculate from exp_f
            total_leak = exp_f[exp_f["Category"].isin(leak_cats)]["Amount"].sum()
            leak_pct = total_leak/total_expense*100 if total_expense>0 else 0
            la, lb = st.columns([2,1])
            with la:
                for _, row in exp_f[exp_f["Category"].isin(leak_cats)].groupby("Category")["Amount"].sum().reset_index().iterrows():
                    pct = row["Amount"]/total_expense*100
                    st.markdown(f"<div class='leakage-item'><span style='font-size:20px'>⚠️</span><div style='flex:1'><b style='color:#e6edf3'>{row['Category']}</b></div><span style='color:#f85149;font-weight:700;font-family:Syne'>₹{row['Amount']:,.0f}</span><span style='color:#8b949e;font-size:12px;margin-left:8px'>{pct:.1f}%</span></div>", unsafe_allow_html=True)
            with lb:
                status = "🔴 High leakage!" if leak_pct>30 else "🟡 Moderate" if leak_pct>15 else "🟢 Under control"
                st.markdown(f"<div class='ss-card' style='text-align:center'><h4>💧 Total Leakage</h4><div style='font-family:Syne;font-size:28px;color:#f85149;font-weight:800'>₹{total_leak:,.0f}</div><div style='color:#8b949e;font-size:13px;margin-top:4px'>{leak_pct:.1f}% of expenses</div><div style='margin-top:12px;padding:8px;background:rgba(248,81,73,0.08);border-radius:8px;font-size:12px;color:#f85149'>{status}</div></div>", unsafe_allow_html=True)

# ══ TAB 3 ══════════════════════════════════
with tab3:
    me = exp_f.groupby("MonthName")["Amount"].sum().reset_index()
    mi = inc_f.groupby("MonthName")["Amount"].sum().reset_index()
    mm = me.merge(mi, on="MonthName", suffixes=("_E","_I"), how="outer").fillna(0)
    mm["Savings"] = mm["Amount_I"] - mm["Amount_E"]
    fig6 = go.Figure()
    fig6.add_trace(go.Scatter(x=mm["MonthName"],y=mm["Amount_I"],name="Income",line=dict(color="#3fb950",width=2.5),mode="lines+markers",marker=dict(size=7)))
    fig6.add_trace(go.Scatter(x=mm["MonthName"],y=mm["Amount_E"],name="Expenses",line=dict(color="#f85149",width=2.5),mode="lines+markers",marker=dict(size=7)))
    fig6.add_trace(go.Scatter(x=mm["MonthName"],y=mm["Savings"],name="Savings",line=dict(color="#00c9b1",width=2,dash="dash"),mode="lines+markers",marker=dict(size=6)))
    fig6.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#8b949e"),
        title="Monthly Financial Trends", title_font=dict(family="Syne", color="#e6edf3", size=16),
        margin=dict(t=50,b=30,l=10,r=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#8b949e")),
        xaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d"),
        yaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d", title="Amount (₹)"),
    )
    st.plotly_chart(fig6, use_container_width=True)

    st.markdown("#### 📈 Category Spending Trend")
    top5 = exp_f.groupby("Category")["Amount"].sum().nlargest(5).index.tolist()
    cm2 = exp_f[exp_f["Category"].isin(top5)].groupby(["MonthName","Category"])["Amount"].sum().reset_index()
    fig7 = px.line(cm2, x="MonthName", y="Amount", color="Category", color_discrete_map=CAT_COLORS, markers=True, title="Top 5 Categories — Monthly Trend", labels={"Amount":"Amount (₹)","MonthName":"Month"})
    fig7.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#8b949e"),
        title_font=dict(family="Syne", color="#e6edf3", size=16),
        margin=dict(t=50,b=30,l=10,r=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#8b949e")),
        xaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d"),
        yaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d"),
    )
    fig7.update_traces(line_width=2.2, marker_size=7)
    st.plotly_chart(fig7, use_container_width=True)

    st.markdown("#### 📋 Month-by-Month Summary")
    md = mm.copy()
    for c in ["Amount_I","Amount_E","Savings"]: md[c]=md[c].apply(lambda x:f"₹{x:,.2f}")
    md = md.rename(columns={"MonthName":"Month","Amount_I":"Income","Amount_E":"Expenses","Savings":"Net Savings"})
    st.dataframe(md, use_container_width=True, hide_index=True)

# ══ TAB 4 ══════════════════════════════════
with tab4:
    st.markdown("#### 🔎 Transaction Explorer")
    cc1,cc2,cc3 = st.columns(3)
    with cc1: tf = st.selectbox("Type",["All","Debit","Credit"])
    with cc2:
        all_cats = sorted(df_f["Category"].unique().tolist())
        cf = st.multiselect("Category", all_cats, default=all_cats)
    with cc3: srch = st.text_input("Search", placeholder="e.g. swiggy")
    txn = df_f.copy()
    if tf != "All": txn = txn[txn["Type"]==tf]
    if cf: txn = txn[txn["Category"].isin(cf)]
    if srch: txn = txn[txn["Description"].str.contains(srch,case=False,na=False)]
    td = txn[["Date","Description","Amount","Type","Category","MonthName"]].copy()
    td["Amount"] = td["Amount"].apply(lambda x:f"₹{x:,.2f}")
    td["Date"] = td["Date"].dt.strftime("%d %b %Y")
    st.markdown(f"**{len(td)}** transactions found")
    st.dataframe(td, use_container_width=True, hide_index=True, height=420)
    st.download_button("⬇️ Export", data=txn.to_csv(index=False), file_name="spendsee_export.csv", mime="text/csv")

# ══ TAB 5: ANOMALY DETECTION ═══════════════════════════════════════════════
with tab5:
    st.markdown("#### 🚨 Anomaly Detection — Unusual Transactions")
    if exp_f.empty:
        st.info("Upload bank statement to detect anomalies.")
    else:
        # Z-score per category
        anomaly_df = exp_f.copy()
        anomaly_df["Z_Score"] = 0.0
        for cat in anomaly_df["Category"].unique():
            mask = anomaly_df["Category"] == cat
            vals = anomaly_df.loc[mask, "Amount"]
            if len(vals) > 1:
                mean, std = vals.mean(), vals.std()
                if std > 0:
                    anomaly_df.loc[mask, "Z_Score"] = ((vals - mean) / std).abs()
        
        # IQR-based flag
        q1 = exp_f["Amount"].quantile(0.25)
        q3 = exp_f["Amount"].quantile(0.75)
        iqr = q3 - q1
        upper_fence = q3 + 1.5 * iqr

        anomaly_df["IQR_Flag"] = anomaly_df["Amount"] > upper_fence
        anomaly_df["Anomaly"] = (anomaly_df["Z_Score"] > 2.0) | anomaly_df["IQR_Flag"]

        anomalies = anomaly_df[anomaly_df["Anomaly"]].sort_values("Amount", ascending=False)
        normal    = anomaly_df[~anomaly_df["Anomaly"]]

        a1, a2, a3, a4 = st.columns(4)
        a1.metric("🚨 Anomalies Found",   len(anomalies))
        a2.metric("✅ Normal Transactions", len(normal))
        a3.metric("📊 IQR Upper Fence",   f"₹{upper_fence:,.0f}")
        a4.metric("💸 Anomaly Amount",    f"₹{anomalies['Amount'].sum():,.0f}")

        # Scatter chart — amount vs z-score
        fig_an = go.Figure()
        fig_an.add_trace(go.Scatter(
            x=normal["Amount"], y=normal["Z_Score"],
            mode="markers", name="Normal",
            marker=dict(color="#00c9b1", size=8, opacity=0.6),
            hovertemplate="<b>%{customdata[0]}</b><br>₹%{x:,.0f}<br>Z: %{y:.2f}<extra></extra>",
            customdata=normal[["Description"]].values
        ))
        fig_an.add_trace(go.Scatter(
            x=anomalies["Amount"], y=anomalies["Z_Score"],
            mode="markers", name="Anomaly",
            marker=dict(color="#f85149", size=12, symbol="x", line=dict(width=2, color="#f85149")),
            hovertemplate="<b>%{customdata[0]}</b><br>₹%{x:,.0f}<br>Z: %{y:.2f}<extra></extra>",
            customdata=anomalies[["Description"]].values
        ))
        fig_an.add_shape(
            type="line", x0=0, x1=1, xref="paper",
            y0=2.0, y1=2.0,
            line=dict(dash="dash", color="#f6b93b", width=1.5),
        )
        fig_an.add_annotation(
            x=1, xref="paper", y=2.0,
            text="Z = 2.0 threshold", showarrow=False,
            font=dict(color="#f6b93b", size=11, family="DM Sans"),
            xanchor="right", yanchor="bottom"
        )
        fig_an.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans", color="#8b949e"),
            title="Transaction Amount vs Z-Score (Red = Anomaly)",
            title_font=dict(family="Syne", color="#e6edf3", size=16),
            margin=dict(t=50, b=30, l=10, r=10),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#8b949e")),
            xaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d", title="Amount (₹)"),
            yaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d", title="Z-Score"),
        )
        st.plotly_chart(fig_an, use_container_width=True)

        if not anomalies.empty:
            st.markdown("##### 🔴 Flagged Transactions")
            for _, row in anomalies.iterrows():
                reason = []
                if row["Z_Score"] > 2.0:
                    reason.append(f"Z-score: {row['Z_Score']:.2f}")
                if row["IQR_Flag"]:
                    reason.append("Above IQR fence")
                st.markdown(
                    f"<div class='leakage-item'>"
                    f"<span style='font-size:18px'>🚨</span>"
                    f"<div style='flex:1'>"
                    f"<b style='color:#e6edf3'>{row['Description']}</b>"
                    f"<span style='color:#8b949e;font-size:11px;margin-left:8px'>{row['Category']} • {row['Date'].strftime('%d %b %Y')}</span>"
                    f"</div>"
                    f"<span style='color:#f85149;font-weight:700;font-family:Syne'>₹{row['Amount']:,.0f}</span>"
                    f"<span style='color:#8b949e;font-size:11px;margin-left:10px'>{' | '.join(reason)}</span>"
                    f"</div>",
                    unsafe_allow_html=True
                )
        else:
            st.success("✅ No anomalies detected! Your spending looks consistent.")


# ══ TAB 6: SAVINGS PREDICTION ══════════════════════════════════════════════
with tab6:
    st.markdown("#### 📈 Savings Prediction — Linear Regression Forecast")
    if exp_f.empty or len(months) < 2:
        st.info("Need at least 2 months of data for prediction.")
    else:
        me2 = expenses_df.groupby("Month")["Amount"].sum().reset_index().sort_values("Month")
        mi2 = income_df.groupby("Month")["Amount"].sum().reset_index().sort_values("Month")
        mm2 = me2.merge(mi2, on="Month", suffixes=("_E","_I"), how="outer").fillna(0)
        mm2["Savings"] = mm2["Amount_I"] - mm2["Amount_E"]
        mm2["Month_Num"] = range(len(mm2))
        mm2["Label"] = mm2["Month"].apply(lambda x: pd.Period(x, freq="M").strftime("%b %Y"))

        X = mm2["Month_Num"].values.reshape(-1,1)
        y_sav = mm2["Savings"].values
        y_exp = mm2["Amount_E"].values
        y_inc = mm2["Amount_I"].values

        lr_sav = LinearRegression().fit(X, y_sav)
        lr_exp = LinearRegression().fit(X, y_exp)
        lr_inc = LinearRegression().fit(X, y_inc)

        n_pred = 3
        future_nums = np.arange(len(mm2), len(mm2)+n_pred).reshape(-1,1)
        pred_sav = lr_sav.predict(future_nums)
        pred_exp = lr_exp.predict(future_nums)
        pred_inc = lr_inc.predict(future_nums)

        last_period = pd.Period(mm2["Month"].iloc[-1], freq="M")
        future_labels = [(last_period + i + 1).strftime("%b %Y") for i in range(n_pred)]

        from sklearn.metrics import r2_score
        r2 = r2_score(y_sav, lr_sav.predict(X))

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("📊 Model R² Score", f"{r2:.3f}")
        p2.metric(f"Predicted Savings ({future_labels[0]})", f"₹{pred_sav[0]:,.0f}",
                  delta=f"₹{pred_sav[0]-mm2['Savings'].mean():,.0f} vs avg")
        p3.metric(f"Predicted Expenses ({future_labels[0]})", f"₹{pred_exp[0]:,.0f}")
        p4.metric("Trend", "📈 Improving" if lr_sav.coef_[0] > 0 else "📉 Declining")

        # Use numeric x-axis to avoid categorical add_shape issues
        all_labels = list(mm2["Label"]) + future_labels
        actual_x   = list(range(len(mm2)))
        forecast_x = list(range(len(mm2), len(mm2)+n_pred))
        divider_x  = len(mm2) - 0.5

        fig_pred = go.Figure()
        fig_pred.add_trace(go.Scatter(x=actual_x, y=mm2["Amount_I"], name="Income (Actual)",
            line=dict(color="#3fb950", width=2), mode="lines+markers", marker=dict(size=7)))
        fig_pred.add_trace(go.Scatter(x=actual_x, y=mm2["Amount_E"], name="Expenses (Actual)",
            line=dict(color="#f85149", width=2), mode="lines+markers", marker=dict(size=7)))
        fig_pred.add_trace(go.Scatter(x=actual_x, y=mm2["Savings"], name="Savings (Actual)",
            line=dict(color="#00c9b1", width=2), mode="lines+markers", marker=dict(size=7)))
        fig_pred.add_trace(go.Scatter(x=forecast_x, y=pred_sav, name="Savings (Forecast)",
            line=dict(color="#00c9b1", width=2, dash="dot"), mode="lines+markers",
            marker=dict(size=9, symbol="diamond"), opacity=0.85))
        fig_pred.add_trace(go.Scatter(x=forecast_x, y=pred_exp, name="Expenses (Forecast)",
            line=dict(color="#f85149", width=2, dash="dot"), mode="lines+markers",
            marker=dict(size=9, symbol="diamond"), opacity=0.85))
        fig_pred.add_trace(go.Scatter(x=forecast_x, y=pred_inc, name="Income (Forecast)",
            line=dict(color="#3fb950", width=2, dash="dot"), mode="lines+markers",
            marker=dict(size=9, symbol="diamond"), opacity=0.85))

        # Safe vertical divider line using shapes on numeric axis
        fig_pred.add_shape(type="line",
            x0=divider_x, x1=divider_x, y0=0, y1=1, yref="paper",
            line=dict(dash="dash", color="#f6b93b", width=1.5))
        fig_pred.add_annotation(
            x=divider_x, y=0.98, yref="paper",
            text="Forecast →", showarrow=False,
            font=dict(color="#f6b93b", size=11, family="DM Sans"),
            xanchor="left", bgcolor="rgba(0,0,0,0)")

        fig_pred.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans", color="#8b949e"),
            title="Savings Prediction — Actual + 3-Month Forecast",
            title_font=dict(family="Syne", color="#e6edf3", size=16),
            margin=dict(t=50, b=30, l=10, r=10),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#8b949e")),
            xaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d",
                       tickmode="array", tickvals=list(range(len(all_labels))),
                       ticktext=all_labels, title="Month"),
            yaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d", title="Amount (₹)"),
        )
        st.plotly_chart(fig_pred, use_container_width=True)

        st.markdown("##### 🗓️ 3-Month Forecast Summary")
        fdf = pd.DataFrame({
            "Month":             future_labels,
            "Predicted Income":  [f"₹{v:,.0f}" for v in pred_inc],
            "Predicted Expenses":[f"₹{v:,.0f}" for v in pred_exp],
            "Predicted Savings": [f"₹{v:,.0f}" for v in pred_sav],
            "Savings Rate":      [f"{max(v,0)/max(i,1)*100:.1f}%" for v,i in zip(pred_sav, pred_inc)],
        })
        st.dataframe(fdf, use_container_width=True, hide_index=True)

        st.markdown(
            f"<div class='ss-card'><h4>📐 Model Info</h4>"
            f"<div style='font-size:13px;color:#8b949e'>"
            f"Algorithm: <b style='color:#e6edf3'>Linear Regression (Scikit-learn)</b><br>"
            f"Training months: <b style='color:#e6edf3'>{len(mm2)}</b> &nbsp;|&nbsp; "
            f"Savings slope: <b style='color:#{'3fb950' if lr_sav.coef_[0]>0 else 'f85149'}'>₹{lr_sav.coef_[0]:,.0f}/month</b> &nbsp;|&nbsp; "
            f"R² score: <b style='color:#e6edf3'>{r2:.3f}</b>"
            f"</div></div>",
            unsafe_allow_html=True)


# ── LOCAL FINANCE BOT (works without API key) ───────────────────────────────
def _local_finance_bot(question, context):
    q = question.lower()

    # Extract numbers from context for personalised answers
    import re
    inc_match  = re.search(r"Total income ₹([[0-9],]+)", context)
    exp_match  = re.search(r"total expenses ₹([[0-9],]+)", context)
    sav_match  = re.search(r"net savings ₹([[0-9],]+)", context)
    rate_match = re.search(r"savings rate ([[0-9].]+)%", context)
    inc  = int(inc_match.group(1).replace(",",""))  if inc_match  else 0
    exp  = int(exp_match.group(1).replace(",",""))  if exp_match  else 0
    sav  = int(sav_match.group(1).replace(",",""))  if sav_match  else 0
    rate = float(rate_match.group(1))               if rate_match else 0

    if any(x in q for x in ["financial plan","plan for me","plan my","budget plan"]):
        return (
            f"**📋 Your Personalised Financial Plan**\n\n"
            f"Based on your data (income ₹{inc:,} | expenses ₹{exp:,} | savings rate {rate:.1f}%):\n\n"
            f"**Step 1 — Apply the 50/30/20 Rule:**\n"
            f"- 🏠 Needs (50%): ₹{inc*0.5:,.0f}/month — rent, groceries, bills, transport\n"
            f"- 🎯 Wants (30%): ₹{inc*0.3:,.0f}/month — dining, entertainment, shopping\n"
            f"- 💰 Savings (20%): ₹{inc*0.2:,.0f}/month — emergency fund + investments\n\n"
            f"**Step 2 — Emergency Fund First:**\nBuild 3–6 months of expenses = ₹{exp*3:,}–₹{exp*6:,}. "
            f"Park it in a liquid mutual fund or high-interest savings account.\n\n"
            f"**Step 3 — Start SIP:**\nOnce emergency fund is ready, invest ₹{max(500,int(inc*0.1)):,}/month "
            f"in a Nifty 50 Index Fund SIP. Increase by 10% every year.\n\n"
            f"**Step 4 — Cut top leakage categories by 20%** and redirect that to savings.\n\n"
            f"Your current savings of ₹{sav:,} is a {'great' if rate>20 else 'good start' if rate>10 else 'low'} base. "
            f"Target: get savings rate above 25%."
        )

    elif any(x in q for x in ["save more","saving","how to save","increase saving"]):
        return (
            f"**💡 How to Save More — Practical Steps**\n\n"
            f"Your current savings rate is **{rate:.1f}%** (target: 25%+).\n\n"
            f"**Quick wins:**\n"
            f"- 🍽️ Meal prep 3x/week — can save ₹{int(inc*0.03):,}/month on food\n"
            f"- 📱 Audit subscriptions — cancel unused OTTs/apps (save ₹500–₹2,000/month)\n"
            f"- 🛒 Use a shopping list strictly — impulse buys add up fast\n"
            f"- 💵 Switch cash/ATM spending to UPI — invisible spending becomes visible\n\n"
            f"**The 1% trick:** Save just 1% more of income = ₹{int(inc*0.01):,}/month extra.\n"
            f"In 12 months that's ₹{int(inc*0.01*12):,} extra saved — without feeling it."
        )

    elif any(x in q for x in ["sip","mutual fund","invest","stock","nifty","equity"]):
        return (
            f"**📈 SIP & Investment Guide for You**\n\n"
            f"**What is SIP?** Systematic Investment Plan — you invest a fixed amount monthly "
            f"in mutual funds. Works on rupee cost averaging.\n\n"
            f"**Recommended starter SIPs:**\n"
            f"- Nifty 50 Index Fund (e.g. UTI Nifty 50, Nippon India) — lowest cost, broad market\n"
            f"- Flexi Cap Fund (e.g. Parag Parikh Flexi Cap) — diversified\n\n"
            f"**How much to invest?** Start with ₹{max(500, int(inc*0.10)):,}/month (10% of income).\n\n"
            f"**At 12% annual return, ₹{max(500, int(inc*0.10)):,}/month for 10 years = "
            f"₹{int(max(500,int(inc*0.10)) * 12 * ((1.01**120-1)/0.01)):,} corpus.**\n\n"
            f"Use apps: Zerodha Coin, Groww, or Kuvera. Start with just ₹500 if needed."
        )

    elif any(x in q for x in ["emergency fund","emergency","contingency"]):
        return (
            f"**🛡️ Building Your Emergency Fund**\n\n"
            f"An emergency fund = 3–6 months of your expenses.\n\n"
            f"**Your target:** ₹{exp*3:,} – ₹{exp*6:,}\n\n"
            f"**Where to keep it:**\n"
            f"- Liquid Mutual Fund (e.g. Parag Parikh Liquid Fund) — best returns + instant withdrawal\n"
            f"- High-interest savings account (Kotak 811, Fi, IDFC FIRST)\n"
            f"- NOT in equity/stocks — it must be instantly accessible\n\n"
            f"**How to build it fast:**\n"
            f"Save ₹{int(exp*3/12):,}/month for 12 months to reach the 3-month target.\n"
            f"Once done, never touch it except for genuine emergencies."
        )

    elif any(x in q for x in ["reduce expense","cut expense","spend less","overspending","high spend"]):
        return (
            f"**✂️ Reducing Your Expenses**\n\n"
            f"Your expense ratio is {exp/max(inc,1)*100:.1f}% of income.\n\n"
            f"**Category-wise cuts:**\n"
            f"- Food & Dining: limit to ₹{int(inc*0.08):,}/month. Cook at home, meal prep.\n"
            f"- Shopping: enforce 48-hour wait before any non-essential purchase\n"
            f"- Entertainment: one OTT only + share family plan\n"
            f"- Transport: metro/bus for daily commute, cab only for long trips\n\n"
            f"**The envelope method:** Withdraw cash for each category at month start. "
            f"When the envelope is empty, stop spending in that category."
        )

    elif any(x in q for x in ["debt","loan","emi","credit card"]):
        return (
            f"**💳 Managing Debt & EMIs**\n\n"
            f"**Priority order for paying debt:**\n"
            f"1. Credit card dues first (18–42% interest) — pay full balance every month\n"
            f"2. Personal loans next (12–18% interest)\n"
            f"3. Car/home loan last (lowest interest)\n\n"
            f"**Rules:**\n"
            f"- EMIs should not exceed 40% of income = ₹{int(inc*0.4):,}/month max\n"
            f"- Never roll over credit card balance — pay in full\n"
            f"- Use avalanche method: pay off highest interest loan first\n\n"
            f"**If overwhelmed:** Consolidate multiple loans into one personal loan at lower rate."
        )

    elif any(x in q for x in ["tax","80c","income tax","itr","deduction"]):
        return (
            f"**🧾 Tax Saving Tips (India)**\n\n"
            f"**Section 80C (₹1.5L limit):**\n"
            f"- ELSS Mutual Funds — best returns + 3yr lock-in\n"
            f"- PPF — safe, 7.1% tax-free returns, 15yr lock-in\n"
            f"- EPF contribution (if salaried)\n"
            f"- Life insurance premium\n\n"
            f"**Other deductions:**\n"
            f"- 80D: Health insurance premium (₹25,000 self + ₹25,000 parents)\n"
            f"- 80CCD(1B): NPS extra ₹50,000 deduction\n\n"
            f"**At your income level:** Maximise 80C first = save ₹45,000+ in taxes annually."
        )

    else:
        return (
            f"**🤖 SpendSee AI — Finance Tips**\n\n"
            f"Your snapshot: Income ₹{inc:,} | Expenses ₹{exp:,} | Savings Rate {rate:.1f}%\n\n"
            f"Here are smart things you can do right now:\n\n"
            f"1. **50/30/20 rule** — allocate ₹{int(inc*0.5):,} to needs, ₹{int(inc*0.3):,} to wants, "
            f"₹{int(inc*0.2):,} to savings\n"
            f"2. **Emergency fund** — build ₹{int(exp*3):,} (3 months expenses) in a liquid fund\n"
            f"3. **Start SIP** — ₹{max(500,int(inc*0.1)):,}/month in Nifty 50 Index Fund\n"
            f"4. **Cut top 2 expense categories by 15%** — saves ₹{int(exp*0.08):,}/month\n\n"
            f"Ask me: 'Make a financial plan', 'How to save more', 'What is SIP', or 'How to reduce expenses'."
        )

# ══ TAB 7: BUDGET RECOMMENDER + AI CHATBOT ═════════════════════════════════
with tab7:
    st.markdown("#### 💡 Budget Recommender — AI-Powered Monthly Limits")
    if exp_f.empty:
        st.info("Upload data to get budget recommendations.")
    else:
        avg_income  = income_df.groupby("Month")["Amount"].sum().mean() if not income_df.empty else total_income
        avg_expense = expenses_df.groupby("Month")["Amount"].sum().mean()

        needs_budget   = avg_income * 0.50
        wants_budget   = avg_income * 0.30
        savings_budget = avg_income * 0.20

        NEEDS_CATS   = ["Rent & Housing","Utilities","Groceries","Health & Medical","Insurance","Transport"]
        WANTS_CATS   = ["Food & Dining","Entertainment","Shopping","Fitness","Education"]
        SAVINGS_CATS = ["Savings / Transfers"]

        cat_avg = expenses_df.groupby(["Month","Category"])["Amount"].sum().groupby("Category").mean()

        b1, b2, b3 = st.columns(3)
        actual_needs   = sum(cat_avg.get(c, 0) for c in NEEDS_CATS)
        actual_wants   = sum(cat_avg.get(c, 0) for c in WANTS_CATS)
        actual_savings = sum(cat_avg.get(c, 0) for c in SAVINGS_CATS)

        for col, label, budget, actual, color in [
            (b1, "🏠 Needs (50%)",   needs_budget,   actual_needs,   "#00c9b1"),
            (b2, "🎯 Wants (30%)",   wants_budget,   actual_wants,   "#f6b93b"),
            (b3, "💰 Savings (20%)", savings_budget, actual_savings, "#3fb950"),
        ]:
            with col:
                pct_used  = actual/budget*100 if budget > 0 else 0
                bar_color = "#f85149" if pct_used > 100 else "#3fb950" if pct_used < 80 else "#f6b93b"
                st.markdown(
                    f"<div class='ss-card'><h4>{label}</h4>"
                    f"<div style='display:flex;justify-content:space-between;margin-bottom:8px'>"
                    f"<span style='color:#8b949e;font-size:12px'>Budget</span>"
                    f"<b style='color:{color};font-family:Syne'>₹{budget:,.0f}</b></div>"
                    f"<div style='display:flex;justify-content:space-between;margin-bottom:10px'>"
                    f"<span style='color:#8b949e;font-size:12px'>Actual Avg</span>"
                    f"<b style='color:{bar_color};font-family:Syne'>₹{actual:,.0f}</b></div>"
                    f"<div style='background:#30363d;border-radius:4px;height:8px'>"
                    f"<div style='background:{bar_color};width:{min(pct_used,100):.0f}%;height:8px;border-radius:4px'></div>"
                    f"</div><div style='text-align:right;font-size:11px;color:{bar_color};margin-top:4px'>{pct_used:.0f}% used</div>"
                    f"</div>", unsafe_allow_html=True)

        st.markdown("##### 📋 Per-Category Recommendations")
        all_exp_cats = expenses_df["Category"].unique()
        rows = []
        for cat in sorted(all_exp_cats):
            avg_spend = cat_avg.get(cat, 0)
            if cat in NEEDS_CATS:  rec = avg_spend * 1.0;  group = "Needs"
            elif cat in WANTS_CATS: rec = avg_spend * 0.85; group = "Wants"
            else:                   rec = avg_spend * 1.1;  group = "Savings"
            diff = rec - avg_spend
            rows.append({
                "Category":    cat,
                "Group":       group,
                "Avg Spend":   f"₹{avg_spend:,.0f}",
                "Recommended": f"₹{rec:,.0f}",
                "Difference":  f"{'+ ' if diff>=0 else '- '}₹{abs(diff):,.0f}",
                "Status":      "✅ On Track" if avg_spend <= rec else "⚠️ Over Budget",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Bar chart: actual vs recommended
        cat_names  = [r["Category"] for r in rows]
        avg_spends = [cat_avg.get(c,0) for c in cat_names]
        rec_vals   = [float(r["Recommended"].replace("₹","").replace(",","")) for r in rows]
        fig_bud = go.Figure()
        fig_bud.add_trace(go.Bar(name="Avg Actual", x=cat_names, y=avg_spends,
                                  marker_color="#f85149", marker_cornerradius=4))
        fig_bud.add_trace(go.Bar(name="Recommended", x=cat_names, y=rec_vals,
                                  marker_color="#00c9b1", marker_cornerradius=4, opacity=0.7))
        fig_bud.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans", color="#8b949e"),
            title="Actual vs Recommended Budget per Category",
            title_font=dict(family="Syne", color="#e6edf3", size=16),
            barmode="group", margin=dict(t=50, b=80, l=10, r=10),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#8b949e")),
            xaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d", tickangle=-35),
            yaxis=dict(gridcolor="#30363d", zerolinecolor="#30363d", title="Amount (₹)"),
        )
        st.plotly_chart(fig_bud, use_container_width=True)

    # ── AI BUDGET CHATBOT ────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 🤖 SpendSee AI — Your Personal Finance Assistant")
    st.markdown("<div style='color:#8b949e;font-size:13px;margin-bottom:16px'>Ask me anything about budgeting, savings, financial planning, and more.</div>", unsafe_allow_html=True)

    # Build financial context from user data
    if not exp_f.empty:
        cat_summary = exp_f.groupby("Category")["Amount"].sum().to_dict()
        cat_lines = ", ".join([f"{k}: ₹{v:,.0f}" for k,v in sorted(cat_summary.items(), key=lambda x:-x[1])])
        fin_context = (
            f"The user's financial data: "
            f"Total income ₹{total_income:,.0f}, total expenses ₹{total_expense:,.0f}, "
            f"net savings ₹{net_savings:,.0f}, savings rate {savings_rate:.1f}%. "
            f"Expense breakdown: {cat_lines}. "
            f"Number of months analysed: {len(months)}."
        )
    else:
        fin_context = "No financial data uploaded yet by the user."

    SYSTEM_PROMPT = (
        "You are SpendSee AI, a friendly and expert personal finance assistant for Indian users. "
        "You give practical, actionable advice on budgeting, saving, reducing expenses, building an emergency fund, "
        "SIPs, and financial planning. Keep responses concise, warm, and structured. "
        "Use ₹ for currency. Apply the 50/30/20 rule, envelope budgeting, and other proven frameworks when relevant. "
        f"Context about this user: {fin_context}"
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display chat history
    for msg in st.session_state.chat_history:
        role_icon = "🧑" if msg["role"] == "user" else "🤖"
        bubble_bg = "#1c2333" if msg["role"] == "assistant" else "#21262d"
        border    = "#00c9b1" if msg["role"] == "assistant" else "#30363d"
        st.markdown(
            f"<div style='background:{bubble_bg};border-left:3px solid {border};"
            f"border-radius:0 10px 10px 0;padding:12px 16px;margin-bottom:10px'>"
            f"<span style='font-size:11px;color:#8b949e;font-family:Syne;font-weight:600'>{role_icon} "
            f"{'SpendSee AI' if msg['role']=='assistant' else 'You'}</span><br>"
            f"<span style='font-size:14px;color:#e6edf3'>{msg['content']}</span></div>",
            unsafe_allow_html=True)

    # Quick suggestion buttons
    suggestions = [
        "Make a financial plan for me",
        "How can I save more money?",
        "What is SIP and should I invest?",
        "How do I build an emergency fund?",
        "My top expense is high, what should I do?",
    ]
    st.markdown("<div style='font-size:12px;color:#8b949e;margin-bottom:8px'>💡 Quick questions:</div>", unsafe_allow_html=True)
    scols = st.columns(len(suggestions))
    clicked_suggestion = None
    for i, sug in enumerate(suggestions):
        if scols[i].button(sug, key=f"sug_{i}", use_container_width=True):
            clicked_suggestion = sug

    # Chat input
    user_input = st.chat_input("Ask about budgeting, savings, financial planning...")
    final_input = clicked_suggestion or user_input

    if final_input:
        st.session_state.chat_history.append({"role": "user", "content": final_input})

        # Build messages for API
        api_messages = [{"role": "user", "content": SYSTEM_PROMPT + "\n\nUser: " + final_input}]
        for h in st.session_state.chat_history[:-1][-6:]:  # last 6 for context
            api_messages.append({"role": h["role"], "content": h["content"]})
        api_messages.append({"role": "user", "content": final_input})

        with st.spinner("SpendSee AI is thinking..."):
            import os
            api_key = os.environ.get("ANTHROPIC_API_KEY", "")
            if api_key:
                try:
                    import anthropic
                    client = anthropic.Anthropic(api_key=api_key)
                    response = client.messages.create(
                        model="claude-haiku-4-5-20251001",
                        max_tokens=600,
                        system=SYSTEM_PROMPT,
                        messages=[{"role": m["role"], "content": m["content"]}
                                  for m in st.session_state.chat_history],
                    )
                    reply = response.content[0].text
                except Exception as e:
                    reply = _local_finance_bot(final_input, fin_context)
            else:
                reply = _local_finance_bot(final_input, fin_context)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.rerun()

    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat", key="clear_chat"):
            st.session_state.chat_history = []
            st.rerun()

