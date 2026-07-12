"""
TIER 1: Quick Filter
Goal: Kill bad ideas fast. Pass only obvious opportunities.
Time limit: 10 minutes
"""

import yfinance as yf
from colorama import Fore, Style, init

init(autoreset=True)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def fmt(val, prefix="", suffix="", decimals=2):
    try:
        return f"{prefix}{val:,.{decimals}f}{suffix}"
    except:
        return "N/A"

def fmt_large(val):
    try:
        if val >= 1e12:
            return f"${val/1e12:.2f}T"
        elif val >= 1e9:
            return f"${val/1e9:.2f}B"
        elif val >= 1e6:
            return f"${val/1e6:.2f}M"
        else:
            return f"${val:,.0f}"
    except:
        return "N/A"

def score_label(val, good_threshold, warn_threshold, higher_is_better=True):
    """Returns colored label based on value vs thresholds."""
    try:
        if higher_is_better:
            if val >= good_threshold:
                return Fore.GREEN + "✅ STRONG"
            elif val >= warn_threshold:
                return Fore.YELLOW + "⚠️  MODERATE"
            else:
                return Fore.RED + "❌ WEAK"
        else:
            if val <= good_threshold:
                return Fore.GREEN + "✅ STRONG"
            elif val <= warn_threshold:
                return Fore.YELLOW + "⚠️  MODERATE"
            else:
                return Fore.RED + "❌ WEAK"
    except:
        return Fore.WHITE + "— N/A"

def header(text):
    width = 60
    print()
    print(Fore.CYAN + Style.BRIGHT + "━" * width)
    print(Fore.CYAN + Style.BRIGHT + f"  {text}")
    print(Fore.CYAN + Style.BRIGHT + "━" * width)

def row(label, value, signal=""):
    print(f"  {Fore.WHITE}{label:<28} {Fore.YELLOW}{str(value):<20} {signal}")

# ─────────────────────────────────────────────
# MOAT CLASSIFIER
# ─────────────────────────────────────────────

def classify_moat(info):
    """
    Quick moat estimation based on:
    - Gross margin (pricing power)
    - ROE (returns on equity)
    - Operating margin (efficiency)
    """
    try:
        gm   = (info.get("grossMargins") or 0) * 100
        roe  = (info.get("returnOnEquity") or 0) * 100
        om   = (info.get("operatingMargins") or 0) * 100

        score = 0
        if gm  > 40: score += 1
        if gm  > 60: score += 1
        if roe > 15: score += 1
        if roe > 25: score += 1
        if om  > 15: score += 1

        if score >= 4:
            return Fore.GREEN  + "Strong 💪"
        elif score >= 2:
            return Fore.YELLOW + "Weak ⚠️"
        else:
            return Fore.RED    + "None ❌"
    except:
        return Fore.WHITE + "N/A"

# ─────────────────────────────────────────────
# INDUSTRY CYCLE CLASSIFIER
# ─────────────────────────────────────────────

def classify_industry_cycle(info):
    """
    Estimate industry cycle using revenue growth + margin trend.
    """
    try:
        rev_growth = (info.get("revenueGrowth") or 0) * 100
        earn_growth = (info.get("earningsGrowth") or 0) * 100

        if rev_growth > 10 and earn_growth > 10:
            return Fore.GREEN  + "Expansion 📈"
        elif rev_growth > 0 and earn_growth > 0:
            return Fore.YELLOW + "Peak / Slowing ⚠️"
        else:
            return Fore.RED    + "Contraction 📉"
    except:
        return Fore.WHITE + "N/A"

# ─────────────────────────────────────────────
# MAIN TIER 1 FUNCTION
# ─────────────────────────────────────────────

def run_tier1(ticker: str) -> dict:
    """
    Runs Tier 1 Quick Filter.
    Returns a dict with all data + pass/fail result.
    """

    print()
    print(Fore.CYAN + Style.BRIGHT + "=" * 60)
    print(Fore.CYAN + Style.BRIGHT + f"  ⚡ TIER 1: QUICK FILTER — {ticker.upper()}")
    print(Fore.CYAN + Style.BRIGHT + "=" * 60)
    print(Fore.WHITE + "  Goal : Kill bad ideas fast. 10 minute max.")
    print(Fore.WHITE + "  Rule : If uncertain → it's a FAIL.")

    # ── Fetch data ──
    try:
        stock = yf.Ticker(ticker)
        info  = stock.info
    except Exception as e:
        print(Fore.RED + f"\n  ❌ Could not fetch data for {ticker}: {e}")
        return {"pass": False, "ticker": ticker}

    # ── Extract values ──
    name         = info.get("longName", ticker)
    sector       = info.get("sector", "N/A")
    industry     = info.get("industry", "N/A")
    price        = info.get("currentPrice") or info.get("regularMarketPrice")
    market_cap   = info.get("marketCap")
    rev_growth   = (info.get("revenueGrowth")     or 0) * 100
    earn_growth  = (info.get("earningsGrowth")    or 0) * 100
    profit_margin= (info.get("profitMargins")     or 0) * 100
    roe          = (info.get("returnOnEquity")    or 0) * 100
    de_ratio     = info.get("debtToEquity")       or 0
    pe_ratio     = info.get("trailingPE")
    ev_ebitda    = info.get("enterpriseToEbitda")

    # ── Signals ──
    rev_signal    = score_label(rev_growth,   10,  0,  higher_is_better=True)
    margin_signal = score_label(profit_margin, 10,  0,  higher_is_better=True)
    roe_signal    = score_label(roe,           15,  8,  higher_is_better=True)
    debt_signal   = score_label(de_ratio,      100, 200, higher_is_better=False)
    moat          = classify_moat(info)
    cycle         = classify_industry_cycle(info)

    # ── Valuation signal ──
    val_signal = Fore.WHITE + "— N/A"
    val_str    = "N/A"
    if pe_ratio:
        val_str    = f"P/E {pe_ratio:.1f}x"
        val_signal = score_label(pe_ratio, 15, 30, higher_is_better=False)
    elif ev_ebitda:
        val_str    = f"EV/EBITDA {ev_ebitda:.1f}x"
        val_signal = score_label(ev_ebitda, 10, 20, higher_is_better=False)

    # ─────────────────────────────────────────
    # PRINT SECTION 1: Company Snapshot
    # ─────────────────────────────────────────
    header("📋 COMPANY SNAPSHOT")
    row("Name",        name)
    row("Sector",      sector)
    row("Industry",    industry)
    row("Price",       fmt(price, prefix="$") if price else "N/A")
    row("Market Cap",  fmt_large(market_cap)  if market_cap else "N/A")

    # ─────────────────────────────────────────
    # PRINT SECTION 2: The 8 Filter Points
    # ─────────────────────────────────────────
    header("🔍 THE 8 FILTER POINTS")

    print(f"\n  {Fore.WHITE + Style.BRIGHT}1. ONE-LINE THESIS")
    print(f"     {Fore.YELLOW}→ Fill this in manually after reviewing the data below.")
    print(f"     {Fore.WHITE}   'Why should this stock go up?'")

    print(f"\n  {Fore.WHITE + Style.BRIGHT}2. ONE-LINE RISK")
    print(f"     {Fore.YELLOW}→ Fill this in manually after reviewing the data below.")
    print(f"     {Fore.WHITE}   'What could go wrong immediately?'")

    print()
    row("3. Revenue Growth (YoY)",  f"{rev_growth:+.1f}%",    rev_signal)
    row("4. Profit Margin",         f"{profit_margin:.1f}%",  margin_signal)
    row("5. Return on Equity",      f"{roe:.1f}%",            roe_signal)
    row("6. Debt / Equity",         f"{de_ratio:.1f}x",       debt_signal)
    row("7. Valuation",             val_str,                   val_signal)
    row("8. Moat Quick View",       "",                        moat)
    row("9. Industry Cycle",        "",                        cycle)

    # ─────────────────────────────────────────
    # PASS / FAIL LOGIC
    # ─────────────────────────────────────────
    signals = []
    signals.append(rev_growth    >  0)
    signals.append(profit_margin >  0)
    signals.append(roe           >  8)
    signals.append(de_ratio      < 200)

    # valuation check
    if pe_ratio:
        signals.append(pe_ratio < 50)
    elif ev_ebitda:
        signals.append(ev_ebitda < 25)

    passed     = sum(signals)
    total      = len(signals)
    pass_rate  = passed / total

    header("📊 TIER 1 VERDICT")

    print(f"  Signals passed : {Fore.YELLOW}{passed} / {total}")

    # Build per-signal reasons so the investor understands each flag
    signal_reasons = []
    if not (rev_growth > 0):
        signal_reasons.append(f"Revenue Growth ({rev_growth:+.1f}%): Top-line is shrinking. Investigate whether cyclical, structural, or competitive.")
    if not (profit_margin > 0):
        signal_reasons.append(f"Profit Margin ({profit_margin:.1f}%): Company is unprofitable at net level. Check if intentional reinvestment or broken unit economics.")
    if not (roe > 8):
        signal_reasons.append(f"ROE ({roe:.1f}%): Below 8% threshold — management not generating adequate returns on capital. Possible weak moat.")
    if not (de_ratio < 200):
        signal_reasons.append(f"Debt/Equity ({de_ratio:.1f}x): Dangerously leveraged. High debt amplifies downside in recessions or rising rate environments.")
    if pe_ratio and not (pe_ratio < 50):
        signal_reasons.append(f"P/E ({pe_ratio:.1f}x): Priced for perfection. Any earnings miss or multiple compression could cause a sharp drawdown.")
    elif ev_ebitda and not (ev_ebitda < 25):
        signal_reasons.append(f"EV/EBITDA ({ev_ebitda:.1f}x): Elevated. Market is pricing in high growth — verify the growth story is supported by financials.")

    if pass_rate >= 0.7:
        result = True
        print(f"\n  {Fore.GREEN + Style.BRIGHT}  ✅ RESULT: PASS — Fundamentals look healthy.")
        print(f"  {Fore.GREEN}  → Proceeding to Tier 2 Deep Dive.")
    else:
        result = False
        print(f"\n  {Fore.YELLOW + Style.BRIGHT}  ⚠️  RESULT: FLAGS RAISED — {passed}/{total} signals passed.")
        print(f"  {Fore.YELLOW}  → Proceeding to Tier 2 anyway. Understand each flag before committing capital.")
        print()
        print(f"  {Fore.YELLOW + Style.BRIGHT}  Red flags to investigate in Tier 2:")
        for reason in signal_reasons:
            print(f"  {Fore.RED}    ✗  {reason}")

    print()

    # ─────────────────────────────────────────
    # RETURN DATA FOR TIER 2
    # ─────────────────────────────────────────
    return {
        "pass"          : result,
        "ticker"        : ticker.upper(),
        "name"          : name,
        "sector"        : sector,
        "industry"      : industry,
        "price"         : price,
        "market_cap"    : market_cap,
        "rev_growth"    : rev_growth,
        "earn_growth"   : earn_growth,
        "profit_margin" : profit_margin,
        "roe"           : roe,
        "de_ratio"      : de_ratio,
        "pe_ratio"      : pe_ratio,
        "ev_ebitda"     : ev_ebitda,
        "info"          : info,
        "stock"         : stock,
    }


# ─────────────────────────────────────────────
# STANDALONE TEST
# ─────────────────────────────────────────────
if __name__ == "__main__":
    ticker = input("Enter ticker symbol: ").strip().upper()
    result = run_tier1(ticker)
    print(f"\nPass: {result['pass']}")
