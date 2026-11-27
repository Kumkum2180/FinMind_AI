# FinMind AI

AI-assisted Indian stock market explorer and personal finance tracker.

## Features
- Stock history charts and basic technical indicators using Yahoo Finance data
- Experimental Random Forest next-session forecast (educational only)
- Portfolio tracker with live quote lookup
- Expense manager, category breakdown and CSV export
- Optional Gemini-powered financial education chatbot

## Run locally (Windows PowerShell)
1. Install Python 3.10 or newer.
2. Open PowerShell in this folder.
3. Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

5. Start the app:

```powershell
python -m streamlit run app.py
```

## Enable the AI chatbot
Get an API key from Google AI Studio. Set it in PowerShell for the current terminal:

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
python -m streamlit run app.py
```

Do not commit API keys to GitHub. `.env` is ignored by Git.

## Example Indian market symbols
- `RELIANCE.NS`
- `TCS.NS`
- `INFY.NS`
- `^NSEI` (NIFTY 50 index)

Market data availability and delays depend on the data provider. This is a learning/demo application, not a broker or trading platform. Forecasts are experimental and must not be used as the sole basis for investment decisions.

## Current MVP limitations
- Data is held in Streamlit session state and resets when the session ends.
- No user accounts or persistent database yet.
- No brokerage integration or order execution.
- Add a production database, authentication, API rate limits, validation, tests and secure secret management before public deployment.
