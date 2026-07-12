"""
Stock Analyzer — FastAPI Backend
Wraps Tier 1, 2, 3 logic as REST API endpoints
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import yfinance as yf
import numpy as np
import time

app = FastAPI(title="Stock Analyzer API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def safe_float(val, default=None):
    try:
        if val is None: return default
        return float(val)
    except:
        return default

def fmt_large(val):
    try:
        if val is None: return None
        val = float(val)
        if abs(val) >= 1e12: return f"${val/1e12:.2f}T"
        if abs(val) >= 1e9:  return f"${val/1e9:.2f}B"
        if abs(val) >= 1e6:  return f"${val/1e6:.2f}M"
        return f"${val:,.0f}"
    except:
        return None

def pct(val):
    try:
        if val is None: return None
        return round(float(val) * 100, 2)
    except:
        return None

# ─────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────

class Tier3Request(BaseModel):
    ticker: str
    api_key: str

# ─────────────────────────────────────────────
# TIER 1 ENDPOINT
# ─────────────────────────────────────────────

@app.get("/api/tier1/{ticker}")
def run_tier1(ticker: str):
    try:
        stock = yf.Ticker(ticker.upper())
        info  = stock.info
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not fetch data: {e}")

    if not info or not info.get("symbol"):
        raise HTTPException(status_code=404, detail=f"Ticker '{ticker}' not found")

    rev_growth    = safe_float(info.get("revenueGrowth"), 0) * 100
    earn_growth   = safe_float(info.get("earningsGrowth"), 0) * 100
    profit_margin = safe_float(info.get("profitMargins"), 0) * 100
    roe           = safe_float(info.get("returnOnEquity"), 0) * 100
    de_ratio      = safe_float(info.get("debtToEquity"), 0)
    pe_ratio      = safe_float(info.get("trailingPE"))
    ev_ebitda     = safe_float(info.get("enterpriseToEbitda"))
    gross_margin  = safe_float(info.get("grossMargins"), 0) * 100
    op_margin     = safe_float(info.get("operatingMargins"), 0) * 100

    # Moat
    moat_score = 0
    if gross_margin > 40: moat_score += 1
    if gross_margin > 60: moat_score += 1
    if roe > 15: moat_score += 1
    if roe > 25: moat_score += 1
    if op_margin > 15: moat_score += 1
    if moat_score >= 4: moat = "strong"
    elif moat_score >= 2: moat = "weak"
    else: moat = "none"

    # Industry cycle
    if rev_growth > 10 and earn_growth > 10: cycle = "expansion"
    elif rev_growth > 0 and earn_growth > 0: cycle = "slowing"
    else: cycle = "contraction"

    # Pass/fail signals
    signals = [
        rev_growth > 0,
        profit_margin > 0,
        roe > 8,
        de_ratio < 200,
    ]
    if pe_ratio: signals.append(pe_ratio < 50)
    elif ev_ebitda: signals.append(ev_ebitda < 25)

    passed = sum(signals)
    total  = len(signals)
    result = (passed / total) >= 0.7

    return {
        "pass": result,
        "passed": passed,
        "total": total,
        "ticker": ticker.upper(),
        "name": info.get("longName", ticker),
        "sector": info.get("sector", "N/A"),
        "industry": info.get("industry", "N/A"),
        "country": info.get("country", "N/A"),
        "price": safe_float(info.get("currentPrice") or info.get("regularMarketPrice")),
        "market_cap": safe_float(info.get("marketCap")),
        "market_cap_fmt": fmt_large(info.get("marketCap")),
        "rev_growth": round(rev_growth, 2),
        "earn_growth": round(earn_growth, 2),
        "profit_margin": round(profit_margin, 2),
        "roe": round(roe, 2),
        "de_ratio": round(de_ratio, 2),
        "pe_ratio": round(pe_ratio, 2) if pe_ratio else None,
        "ev_ebitda": round(ev_ebitda, 2) if ev_ebitda else None,
        "gross_margin": round(gross_margin, 2),
        "op_margin": round(op_margin, 2),
        "moat": moat,
        "cycle": cycle,
        "week_52_high": safe_float(info.get("fiftyTwoWeekHigh")),
        "week_52_low": safe_float(info.get("fiftyTwoWeekLow")),
        "beta": safe_float(info.get("beta")),
        "signals": signals,
    }

# ─────────────────────────────────────────────
# TIER 2 ENDPOINT
# ─────────────────────────────────────────────

@app.get("/api/tier2/{ticker}")
def run_tier2(ticker: str):
    try:
        stock = yf.Ticker(ticker.upper())
        info  = stock.info
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Price history for chart
    chart_data = []
    try:
        hist = stock.history(period="1y")
        if not hist.empty:
            close = hist["Close"]
            ma50  = close.rolling(50).mean()
            ma200 = close.rolling(200).mean()
            for date, price in close.items():
                chart_data.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "price": round(float(price), 2),
                    "ma50": round(float(ma50[date]), 2) if not np.isnan(ma50[date]) else None,
                    "ma200": round(float(ma200[date]), 2) if not np.isnan(ma200[date]) else None,
                })
    except:
        pass

    # Technical signals
    rsi_val = None
    max_drawdown = None
    sharpe = None
    try:
        hist = stock.history(period="2y")
        if not hist.empty:
            close = hist["Close"]
            returns = close.pct_change().dropna()
            # RSI
            delta = close.diff()
            gain  = delta.clip(lower=0).rolling(14).mean()
            loss  = (-delta.clip(upper=0)).rolling(14).mean()
            rs    = gain / loss
            rsi_val = round(float((100 - 100 / (1 + rs)).iloc[-1]), 1)
            # Drawdown
            roll_max = close.cummax()
            max_drawdown = round(float(((close - roll_max) / roll_max).min() * 100), 1)
            # Sharpe
            ann_ret = returns.mean() * 252
            ann_std = returns.std() * (252 ** 0.5)
            sharpe  = round(float((ann_ret - 0.05) / ann_std), 2) if ann_std > 0 else None
    except:
        pass

    # DCF
    dcf_intrinsic = None
    margin_of_safety = None
    implied_growth = None
    try:
        fcf    = info.get("freeCashflow")
        shares = info.get("sharesOutstanding")
        price  = info.get("currentPrice") or info.get("regularMarketPrice")
        if fcf and shares and price:
            wacc, g_term, grow_rate = 0.10, 0.03, 0.08
            total_pv, fcf_est = 0, float(fcf)
            for yr in range(1, 6):
                fcf_est  *= (1 + grow_rate)
                total_pv += fcf_est / (1 + wacc) ** yr
            terminal    = (fcf_est * (1 + g_term)) / (wacc - g_term)
            dcf_val     = (total_pv + terminal / (1 + wacc)**5) / float(shares)
            dcf_intrinsic = round(dcf_val, 2)
            margin_of_safety = round(((dcf_val - float(price)) / dcf_val) * 100, 1)
            target_pv = float(price) * float(shares)
            for ig in np.arange(-0.05, 0.50, 0.005):
                pv_t, fcf_t = 0, float(fcf)
                for yr in range(1, 6):
                    fcf_t *= (1 + ig)
                    pv_t  += fcf_t / (1 + wacc) ** yr
                pv_t += (fcf_t * (1 + g_term)) / (wacc - g_term) / (1 + wacc)**5
                if pv_t >= target_pv:
                    implied_growth = round(ig * 100, 1)
                    break
    except:
        pass

    # Piotroski
    piotroski = 0
    piotroski_details = []
    try:
        roa = safe_float(info.get("returnOnAssets"), 0)
        ocf = safe_float(info.get("operatingCashflow") or info.get("freeCashflow"), 0)
        de  = safe_float(info.get("debtToEquity"), 0)
        cr  = safe_float(info.get("currentRatio"), 0)
        gm  = safe_float(info.get("grossMargins"), 0)
        rg  = safe_float(info.get("revenueGrowth"), 0)
        checks = [
            ("ROA > 0", roa > 0),
            ("OCF > 0", ocf > 0),
            ("OCF > ROA", ocf > roa),
            ("D/E improving", de < 100),
            ("Current ratio > 1", cr > 1.0),
            ("Gross margin > 20%", gm > 0.2),
            ("Revenue growth > 0", rg > 0),
        ]
        for label, passed in checks:
            if passed: piotroski += 1
            piotroski_details.append({"label": label, "pass": passed})
    except:
        pass

    # Altman Z-score
    altman_z = None
    try:
        wc   = (safe_float(info.get("currentAssets"), 0) or 0) - (safe_float(info.get("currentLiabilities"), 0) or 0)
        ta   = safe_float(info.get("totalAssets"), 1) or 1
        re   = safe_float(info.get("retainedEarnings") or info.get("netIncomeToCommon"), 0)
        ebit = safe_float(info.get("ebit"), 0)
        mv   = safe_float(info.get("marketCap"), 0)
        tl   = safe_float(info.get("totalDebt"), 1) or 1
        rev  = safe_float(info.get("totalRevenue"), 0)
        z = 1.2*(wc/ta) + 1.4*(re/ta) + 3.3*(ebit/ta) + 0.6*(mv/tl) + 1.0*(rev/ta)
        altman_z = round(z, 2)
    except:
        pass

    # Institutional holders
    holders = []
    try:
        h = stock.institutional_holders
        if h is not None and not h.empty:
            for _, row in h.head(5).iterrows():
                holders.append({
                    "name": str(row.get("Holder", "")),
                    "shares": int(row.get("Shares", 0)),
                    "pct": round(float(row.get("% Out", 0) or 0) * 100, 2),
                })
    except:
        pass

    # Scorecard (section W)
    fcf_val   = safe_float(info.get("freeCashflow"), 0)
    net_inc   = safe_float(info.get("netIncomeToCommon"), 1) or 1
    sbc       = abs(safe_float(info.get("stockBasedCompensation"), 0) or 0)
    rev_total = safe_float(info.get("totalRevenue"), 1) or 1
    insider   = safe_float(info.get("heldPercentInsiders"), 0)
    pe        = safe_float(info.get("trailingPE"), 999)
    eveb      = safe_float(info.get("enterpriseToEbitda"), 999)
    eg        = safe_float(info.get("earningsGrowth"), 0)
    de_r      = safe_float(info.get("debtToEquity"), 999)
    cr_r      = safe_float(info.get("currentRatio"), 0)
    gm_r      = safe_float(info.get("grossMargins"), 0)
    roe_r     = safe_float(info.get("returnOnEquity"), 0)

    scorecard = [
        {"q": "Strong balance sheet?",         "pass": de_r < 150 and cr_r > 1.2},
        {"q": "Real earnings (cash-backed)?",  "pass": fcf_val > 0 and (fcf_val/net_inc) > 0.7},
        {"q": "Dilution under control?",       "pass": sbc/rev_total < 0.10},
        {"q": "Moat present?",                 "pass": gm_r > 0.35 and roe_r > 0.12},
        {"q": "Management skin in the game?",  "pass": insider > 0.01},
        {"q": "Valuation reasonable?",         "pass": pe < 35 or eveb < 20},
        {"q": "Growth/catalysts visible?",     "pass": eg > 0},
        {"q": "Positive free cash flow?",      "pass": fcf_val > 0},
    ]
    scorecard_passed = sum(1 for s in scorecard if s["pass"])
    proceed = scorecard_passed >= 4

    return {
        "proceed": proceed,
        "ticker": ticker.upper(),
        "scorecard": scorecard,
        "scorecard_passed": scorecard_passed,
        "scorecard_total": len(scorecard),
        "chart": chart_data,
        "financials": {
            "revenue": fmt_large(info.get("totalRevenue")),
            "gross_profit": fmt_large(info.get("grossProfits")),
            "net_income": fmt_large(info.get("netIncomeToCommon")),
            "ebitda": fmt_large(info.get("ebitda")),
            "free_cash_flow": fmt_large(info.get("freeCashflow")),
            "total_debt": fmt_large(info.get("totalDebt")),
            "total_cash": fmt_large(info.get("totalCash")),
            "de_ratio": safe_float(info.get("debtToEquity")),
            "current_ratio": safe_float(info.get("currentRatio")),
            "quick_ratio": safe_float(info.get("quickRatio")),
        },
        "valuation": {
            "pe_trailing": safe_float(info.get("trailingPE")),
            "pe_forward": safe_float(info.get("forwardPE")),
            "eps_trailing": safe_float(info.get("trailingEps")),
            "eps_forward": safe_float(info.get("forwardEps")),
            "pb": safe_float(info.get("priceToBook")),
            "ps": safe_float(info.get("priceToSalesTrailing12Months")),
            "ev_ebitda": safe_float(info.get("enterpriseToEbitda")),
            "dcf_intrinsic": dcf_intrinsic,
            "margin_of_safety": margin_of_safety,
            "implied_growth": implied_growth,
        },
        "growth": {
            "revenue_growth": pct(info.get("revenueGrowth")),
            "earnings_growth": pct(info.get("earningsGrowth")),
            "profit_margin": pct(info.get("profitMargins")),
            "op_margin": pct(info.get("operatingMargins")),
            "gross_margin": pct(info.get("grossMargins")),
            "roe": pct(info.get("returnOnEquity")),
            "roa": pct(info.get("returnOnAssets")),
        },
        "risk": {
            "rsi": rsi_val,
            "max_drawdown": max_drawdown,
            "sharpe": sharpe,
            "beta": safe_float(info.get("beta")),
            "altman_z": altman_z,
            "piotroski": piotroski,
            "piotroski_details": piotroski_details,
            "short_pct": pct(info.get("shortPercentOfFloat")),
        },
        "ownership": {
            "insider_pct": pct(info.get("heldPercentInsiders")),
            "institution_pct": pct(info.get("heldPercentInstitutions")),
            "holders": holders,
            "shares_outstanding": fmt_large(info.get("sharesOutstanding")),
            "fcf_yield": round((safe_float(info.get("freeCashflow"), 0) / safe_float(info.get("marketCap"), 1)) * 100, 2) if info.get("marketCap") else None,
        },
        "analyst": {
            "target_low": safe_float(info.get("targetLowPrice")),
            "target_mean": safe_float(info.get("targetMeanPrice")),
            "target_high": safe_float(info.get("targetHighPrice")),
            "recommendation": (info.get("recommendationKey") or "N/A").upper(),
            "num_analysts": info.get("numberOfAnalystOpinions"),
        },
    }

# ─────────────────────────────────────────────
# TIER 3 ENDPOINT
# ─────────────────────────────────────────────

@app.post("/api/tier3")
def run_tier3(req: Tier3Request):
    try:
        from groq import Groq
    except ImportError:
        raise HTTPException(status_code=500, detail="Groq library not installed")

    try:
        stock = yf.Ticker(req.ticker.upper())
        info  = stock.info
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    def g(key, mult=1, suffix=""):
        val = info.get(key)
        if val is None: return "N/A"
        try: return f"{float(val)*mult:.2f}{suffix}"
        except: return str(val)

    context = f"""
COMPANY: {info.get('longName','N/A')} ({info.get('symbol','N/A')})
SECTOR: {info.get('sector','N/A')} | INDUSTRY: {info.get('industry','N/A')}
COUNTRY: {info.get('country','N/A')}

PRICE: ${info.get('currentPrice') or info.get('regularMarketPrice','N/A')}
MARKET CAP: {fmt_large(info.get('marketCap'))}
52W RANGE: ${info.get('fiftyTwoWeekLow','N/A')} - ${info.get('fiftyTwoWeekHigh','N/A')}
BETA: {g('beta')}

REVENUE (TTM): {fmt_large(info.get('totalRevenue'))}
REVENUE GROWTH: {g('revenueGrowth',100,'%')}
GROSS MARGIN: {g('grossMargins',100,'%')}
OPERATING MARGIN: {g('operatingMargins',100,'%')}
NET MARGIN: {g('profitMargins',100,'%')}
FREE CASH FLOW: {fmt_large(info.get('freeCashflow'))}
TOTAL DEBT: {fmt_large(info.get('totalDebt'))}
CASH: {fmt_large(info.get('totalCash'))}

P/E TRAILING: {g('trailingPE')}x
P/E FORWARD: {g('forwardPE')}x
EV/EBITDA: {g('enterpriseToEbitda')}x
PRICE/BOOK: {g('priceToBook')}x

ROE: {g('returnOnEquity',100,'%')}
ROA: {g('returnOnAssets',100,'%')}
EARNINGS GROWTH: {g('earningsGrowth',100,'%')}

DEBT/EQUITY: {g('debtToEquity')}%
CURRENT RATIO: {g('currentRatio')}x
SHORT % FLOAT: {g('shortPercentOfFloat',100,'%')}

INSIDER %: {g('heldPercentInsiders',100,'%')}
INSTITUTION %: {g('heldPercentInstitutions',100,'%')}

ANALYST: {(info.get('recommendationKey') or 'N/A').upper()}
TARGET MEAN: ${info.get('targetMeanPrice','N/A')}
"""

    client = Groq(api_key=req.api_key)

    def ask(prompt):
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=600,
                    temperature=0.7,
                )
                return resp.choices[0].message.content.strip()
            except Exception as e:
                err = str(e)
                if "429" in err or "rate_limit" in err.lower():
                    time.sleep(20 * (attempt + 1))
                else:
                    return f"[Error: {e}]"
        return "[Rate limit exceeded — try again in a minute]"

    # ── Run thesis, bear, premortem, scores ALL IN PARALLEL ──
    from concurrent.futures import ThreadPoolExecutor

    prompts = {
        "thesis": f"""You are a professional equity analyst. Based on:
{context}
Write a concise investment thesis:
CORE THESIS: (2 sentences max — why should this stock go up?)
KEY DRIVERS: (3 bullet points)
TIME HORIZON: (Short/Medium/Long — one word + 1 sentence reason)
UPSIDE: "This stock goes up if..." (complete it)
RISK: "This thesis fails if..." (complete it)
Be direct. Fund manager tone.""",

        "bear": f"""You are a short-seller. Based on:
{context}
BEAR CASE: (2-3 sentences — best reason NOT to own this)
RED FLAGS: (top 3 specific data points)
BEAR QUESTION: (one devastating question)
BLIND SPOTS: (2 things bulls are missing)
Be ruthless.""",

        "premortem": f"""It's 3 years later. {req.ticker} is down 80%. Based on:
{context}
FAILURE CAUSE: (most plausible reason)
WARNING SIGNS: (indicators that appeared 6-12 months before)
THE MISTAKE: (which bull assumption was wrong)
LESSON: (one sentence)
Past tense. Be specific.""",

        "scores": f"""Score {req.ticker} on 5 dimensions. Return ONLY this format:
QUALITY: [1-10]
GROWTH: [1-10]
RISK: [1-10]
VALUATION: [1-10]
MANAGEMENT: [1-10]
QUALITY_REASON: [one sentence]
GROWTH_REASON: [one sentence]
RISK_REASON: [one sentence]
VALUATION_REASON: [one sentence]
MANAGEMENT_REASON: [one sentence]

Based on:
{context}
5=average, 7+=good, 9+=exceptional. Be honest.""",
    }

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {key: executor.submit(ask, prompt) for key, prompt in prompts.items()}
        results = {key: future.result() for key, future in futures.items()}

    thesis     = results["thesis"]
    bear       = results["bear"]
    premortem  = results["premortem"]
    scores_raw = results["scores"]

    # Parse scores
    scores = {"QUALITY":5,"GROWTH":5,"RISK":5,"VALUATION":5,"MANAGEMENT":5}
    reasons = {}
    for line in scores_raw.split("\n"):
        for dim in scores:
            if line.startswith(dim+":"):
                try: scores[dim] = float(line.split(":")[1].strip().split()[0])
                except: pass
            if line.startswith(dim+"_REASON:"):
                reasons[dim] = line.split(":",1)[1].strip()

    weights  = {"QUALITY":0.25,"GROWTH":0.20,"RISK":0.20,"VALUATION":0.25,"MANAGEMENT":0.10}
    weighted = sum(scores[d] * weights[d] for d in weights)

    # Position sizing
    price    = safe_float(info.get("currentPrice") or info.get("regularMarketPrice"), 0)
    target   = safe_float(info.get("targetMeanPrice"), price * 1.15)
    low_tgt  = safe_float(info.get("targetLowPrice"), price * 0.75)
    upside   = (target - price) / price if price else 0.15
    downside = (price - low_tgt) / price if price else 0.15
    b        = upside / downside if downside > 0 else 1
    kelly    = max(0, (0.5 * b - 0.25) / b)
    suggested= round(min(kelly / 2 * 100, 20), 1)

    # ── Verdict — single final call (needs weighted score) ──
    verdict_raw = ask(f"""Final decision on {req.ticker}. Score: {weighted:.1f}/10. Position: {suggested}%.
{context}
VERDICT: [BUY or WATCH or AVOID — exactly one]
UPSIDE: "This stock goes up because..." (finish it)
RISK: "This thesis fails if..." (finish it)
HORIZON: [SHORT or MEDIUM or LONG]
CONFIDENCE: [LOW or MEDIUM or HIGH]
FINAL THOUGHT: (one sentence)
Be direct.""")

    verdict = "WATCH"
    for line in verdict_raw.split("\n"):
        if line.startswith("VERDICT:"):
            text = line.upper()
            if "BUY" in text: verdict = "BUY"
            elif "AVOID" in text: verdict = "AVOID"
            break

    return {
        "verdict":        verdict,
        "ticker":         req.ticker.upper(),
        "weighted_score": round(weighted, 1),
        "suggested_alloc":suggested,
        "scores":         scores,
        "score_reasons":  reasons,
        "thesis":         thesis,
        "bear_case":      bear,
        "premortem":      premortem,
        "verdict_detail": verdict_raw,
        "position": {
            "price":        price,
            "target":       target,
            "low_target":   low_tgt,
            "upside_pct":   round(upside * 100, 1),
            "downside_pct": round(downside * 100, 1),
        }
    }

@app.get("/api/chart/{ticker}/{period}")
def get_chart(ticker: str, period: str):
    valid = {"1mo", "3mo", "6mo", "1y", "5y", "max"}
    if period not in valid:
        raise HTTPException(status_code=400, detail=f"Invalid period. Use: {valid}")
    try:
        stock = yf.Ticker(ticker.upper())
        hist  = stock.history(period=period)
        if hist.empty:
            raise HTTPException(status_code=404, detail="No data returned")

        close  = hist["Close"]
        ma50   = close.rolling(50).mean()
        ma200  = close.rolling(200).mean()

        # Sample down to max ~300 points so mobile doesn't choke
        step = max(1, len(close) // 300)
        data = []
        for i, (date, price) in enumerate(close.items()):
            if i % step == 0 or i == len(close) - 1:
                data.append({
                    "date":  date.strftime("%Y-%m-%d"),
                    "price": round(float(price), 2),
                    "ma50":  round(float(ma50[date]), 2) if not np.isnan(ma50[date]) else None,
                    "ma200": round(float(ma200[date]), 2) if not np.isnan(ma200[date]) else None,
                })
        return {"ticker": ticker.upper(), "period": period, "data": data}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/health")
def health():
    return {"status": "ok"}