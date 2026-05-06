# 💸 SpendSee — Smart Financial Analyzer

🌐 **Live Demo:** [spendsee-aran.streamlit.app](https://spendsee-bxx6tujzcsmktefwp6xudy.streamlit.app/)

> AI-powered personal finance dashboard that turns raw bank statements into actionable insight — with auto-categorization, anomaly detection, savings forecasting, and a built-in AI financial advisor.

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.30+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## 🎯 Overview

SpendSee is an end-to-end machine-learning–powered personal finance analyzer built as a major project (ES-452) at **Dr. Akhilesh Das Gupta Institute of Professional Studies, GGSIPU**. It addresses three intertwined problems faced by today's digital-first consumers:

1. **Where is my money actually going?** — Auto-categorization across 14 spending classes
2. **Is anything off this month?** — Hybrid Z-score + IQR anomaly detection
3. **Will I save enough?** — Linear regression forecasting with 3-month horizon

Built with a focus on **interpretability, privacy, and on-device execution** — no financial data ever leaves your machine unless you explicitly enable the AI advisor.

---

## ✨ Features

### Phase 1 — Foundation
- 📂 **CSV Bank Statement Upload** — auto-detects column headers from any major Indian bank
- ✏️ **Manual Cash Entry** — capture transactions absent from the statement
- 🏷️ **Keyword-Based Auto-Categorization** — 14 categories (Food & Dining, Groceries, Transport, Shopping, Utilities, Rent & Housing, Health & Medical, Entertainment, Fitness, Education, Insurance, ATM/Cash, Savings/Transfers, Income)
- 📊 **Multi-Tab Dashboard** — Overview, Categories, Monthly Trends, Transactions
- 💧 **Spending Leakage Detection** — flags Food/Entertainment/Shopping/ATM overspend

### Phase 2 — ML & AI
- 🚨 **Anomaly Detection** — hybrid per-category Z-score (|Z| > 2) + global IQR fence
- 📈 **Savings Forecasting** — Linear Regression with R² confidence and 3-month forward projection
- 💡 **Budget Recommender** — 50/30/20 rule with per-category recommendations
- 🤖 **AI Financial Advisor (Shivi)** — Claude API–backed conversational chatbot grounded in your actual financial data, with offline rule-based fallback

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit + custom dark theme + Plotly |
| ML / Analytics | Scikit-learn, Pandas, NumPy |
| Forecasting | Linear Regression (sklearn) |
| AI Advisor | Anthropic Claude API (`claude-haiku-4-5`) |
| Visualization | Plotly Express + Graph Objects |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10 or higher
- pip

### Installation

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/spendsee.git
cd spendsee

# (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate          # Mac/Linux
# OR
venv\Scripts\activate             # Windows

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

### Optional: Enable the AI Advisor

The chatbot works in offline mode by default (rule-based fallback). To enable full Claude-powered responses, set your Anthropic API key:

```bash
# Mac/Linux
export ANTHROPIC_API_KEY="sk-ant-..."

# Windows PowerShell
$env:ANTHROPIC_API_KEY="sk-ant-..."

# Windows CMD
set ANTHROPIC_API_KEY=sk-ant-...
```

Get an API key at [console.anthropic.com](https://console.anthropic.com).

---

## 📊 Usage

1. **Upload** your bank statement CSV via the sidebar (use the bundled `sample.csv` to try it out)
2. **Filter** by month using the multiselect at the top of the dashboard
3. **Explore** the tabs:
   - 📊 **Overview** — Income vs expenses, savings rate gauge, day-of-week analysis
   - 🏷️ **Categories** — Breakdown pie + bar chart, leakage detection
   - 📅 **Monthly Trends** — Time-series of income, expenses, savings
   - 📋 **Transactions** — Searchable transaction explorer with export
   - 🚨 **Anomaly Detection** — Flagged transactions with Z-score reasons
   - 📈 **Savings Prediction** — Linear forecast with R² and 3-month projection
   - 💡 **Budget & AI Advisor** — 50/30/20 recommendations + chat with Shivi

### Expected CSV Format

| Column | Type | Required |
|---|---|---|
| Date | `YYYY-MM-DD` or `DD-MM-YYYY` | ✅ |
| Description | text | ✅ |
| Amount | numeric | ✅ |
| Type | `Credit` / `Debit` | optional |

A `sample.csv` is provided in the repo to test the app immediately.

---

## 📁 Project Structure

```
spendsee/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── sample.csv                      # Example bank statement
├── README.md
├── .gitignore
└── docs/
    ├── architecture.png            # System architecture diagram
    └── screenshots/                # Dashboard screenshots
```

---

## 🧪 Methodology

The project follows a structured ML lifecycle:

1. **Data Ingestion** — CSV parsing with fuzzy header matching
2. **Feature Engineering** — TF-IDF on descriptions (uni+bigram) + standardized numerical features
3. **Categorization** — Keyword rules with 14 spending classes
4. **Anomaly Detection** — Hybrid Z-score (per category) + IQR (global) ensemble
5. **Forecasting** — Linear Regression on monthly aggregates (income, expenses, savings)
6. **Budget Allocation** — 50/30/20 rule with per-category over/under-budget alerts

Full methodology and benchmark results are documented in the accompanying research paper.

---

## 🚧 Roadmap

- [ ] Replace TF-IDF with MuRIL embeddings for multilingual transaction handling
- [ ] Add Prophet/ARIMA for seasonality-aware forecasting
- [ ] Live UPI integration when API access becomes available
- [ ] On-device federated learning across users
- [ ] PDF report export with personalized insights
- [ ] Mobile-responsive UI

---

## 🙏 Acknowledgments

- **Supervisor**: Dr. Nitin, Associate Professor, CSE Department
- **Institute**: Dr. Akhilesh Das Gupta Institute of Professional Studies (ADGIPS)
- **University**: Guru Gobind Singh Indraprastha University (GGSIPU)
- **APIs & Libraries**: Anthropic, Streamlit, Plotly, scikit-learn

---

## 📜 License

This project is released under the MIT License — see [LICENSE](LICENSE) for details.

---

## 📬 Contact

**Aran** — B.Tech CSE, ADGIPS (2022–26)
Major Project (ES-452) | 2025–26

If you find this useful or want to collaborate on extensions, feel free to open an issue or fork the repo.

---

<p align="center">
  <i>Built with care to make personal finance less mysterious.</i>
</p>
