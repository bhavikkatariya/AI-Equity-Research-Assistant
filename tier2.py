"""
TIER 2: Deep Dive
Goal: Understand the business. Let data challenge your thesis.
Time limit: 2-3 hours
Sections: A through W
"""

import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from datetime import datetime, timedelta
from colorama import Fore, Style, init
from tabulate import tabulate
import warnings
warnings.filterwarnings("ignore")

init(autoreset=True)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def safe(val, multiplier=1, decimals=2, suffix="", prefix=""):
    try:
        if val is None:
            return "N/A"
        result = val * multiplier
        return f"{prefix}{result:,.{decimals}f}{suffix}"
    except:
        return "N/A"

def safe_pct(val):
    return safe(val, multiplier=100, suffix="%")

def fmt_large(val):
    try:
        if val is None: return "N/A"
        if abs(val) >= 1e12: return f"${val/1e12:.2f}T"
        if abs(val) >= 1e9:  return f"${val/1e9:.2f}B"
        if abs(val) >= 1e6:  return f"${val/1e6:.2f}M"
        return f"${val:,.0f}"
    except:
        return "N/A"

def header(text, emoji=""):
    width = 64
    print()
    print(Fore.CYAN + Style.BRIGHT + "━" * width)
    print(Fore.CYAN + Style.BRIGHT + f"  {emoji} {text}")
    print(Fore.CYAN + Style.BRIGHT + "━" * width)

def row(label, value, note=""):
    note_str = f"  {Fore.WHITE + Style.DIM}{note}" if note else ""
    print(f"  {Fore.WHITE}{label:<32} {Fore.YELLOW}{str(value):<20}{note_str}")

def flag(condition, good_msg, bad_msg):
    if condition:
        return Fore.GREEN + f"✅ {good_msg}"
    else:
        return Fore.RED   + f"❌ {bad_msg}"

def warn(condition, ok_msg, warn_msg):
    if condition:
        return Fore.GREEN  + f"✅ {ok_msg}"
    else:
        return Fore.YELLOW + f"⚠️  {warn_msg}"

# ─────────────────────────────────────────────
# SECTION A: Company Overview
# ─────────────────────────────────────────────

def section_a(info):
    header("SECTION A — COMPANY OVERVIEW", "🏢")
    row("Name",             info.get("longName", "N/A"))
    row("Ticker",           info.get("symbol", "N/A"))
    row("Sector",           info.get("sector", "N/A"))
    row("Industry",         info.get("industry", "N/A"))
    row("Country",          info.get("country", "N/A"))
    row("Employees",        f"{info.get('fullTimeEmployees', 0):,}" if info.get("fullTimeEmployees") else "N/A")
    row("Website",          info.get("website", "N/A"))
    print()
    summary = info.get("longBusinessSummary", "N/A")
    if summary and summary != "N/A":
        words = summary.split()
        chunk = " ".join(words[:60]) + ("..." if len(words) > 60 else "")
        print(f"  {Fore.WHITE + Style.DIM}{chunk}")

# ─────────────────────────────────────────────
# SECTION B: Price & Market Data
# ─────────────────────────────────────────────

def section_b(info):
    header("SECTION B — PRICE & MARKET DATA", "💰")
    row("Current Price",    f"${info.get('currentPrice') or info.get('regularMarketPrice', 'N/A')}")
    row("Previous Close",   f"${info.get('previousClose', 'N/A')}")
    row("Day High / Low",   f"${info.get('dayHigh', 'N/A')} / ${info.get('dayLow', 'N/A')}")
    row("52W High / Low",   f"${info.get('fiftyTwoWeekHigh', 'N/A')} / ${info.get('fiftyTwoWeekLow', 'N/A')}")
    row("Volume",           f"{info.get('volume', 0):,}" if info.get("volume") else "N/A")
    row("Avg Volume",       f"{info.get('averageVolume', 0):,}" if info.get("averageVolume") else "N/A")
    row("Market Cap",       fmt_large(info.get("marketCap")))
    row("Beta",             safe(info.get("beta")))
    row("Float Shares",     fmt_large(info.get("floatShares")))

# ─────────────────────────────────────────────
# SECTION C: Financial Health
# ─────────────────────────────────────────────

def section_c(info):
    header("SECTION C — FINANCIAL HEALTH", "📈")
    row("Revenue (TTM)",    fmt_large(info.get("totalRevenue")))
    row("Gross Profit",     fmt_large(info.get("grossProfits")))
    row("Net Income",       fmt_large(info.get("netIncomeToCommon")))
    row("EBITDA",           fmt_large(info.get("ebitda")))
    row("Free Cash Flow",   fmt_large(info.get("freeCashflow")))
    row("Total Debt",       fmt_large(info.get("totalDebt")))
    row("Total Cash",       fmt_large(info.get("totalCash")))
    row("Debt / Equity",    safe(info.get("debtToEquity"),  suffix="x"))
    row("Current Ratio",    safe(info.get("currentRatio"),  suffix="x"))
    row("Quick Ratio",      safe(info.get("quickRatio"),    suffix="x"))

# ─────────────────────────────────────────────
# SECTION D: Valuation
# ─────────────────────────────────────────────

def section_d(info):
    header("SECTION D — VALUATION", "📐")
    row("P/E (Trailing)",   safe(info.get("trailingPE"),          suffix="x"))
    row("P/E (Forward)",    safe(info.get("forwardPE"),           suffix="x"))
    row("EPS (Trailing)",   safe(info.get("trailingEps"),  prefix="$"))
    row("EPS (Forward)",    safe(info.get("forwardEps"),   prefix="$"))
    row("Price / Book",     safe(info.get("priceToBook"),         suffix="x"))
    row("Price / Sales",    safe(info.get("priceToSalesTrailing12Months"), suffix="x"))
    row("EV / EBITDA",      safe(info.get("enterpriseToEbitda"),  suffix="x"))
    row("EV / Revenue",     safe(info.get("enterpriseToRevenue"), suffix="x"))

    # ── Simple DCF Estimate ──
    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── DCF & REVERSE DCF ──")
    try:
        fcf       = info.get("freeCashflow")
        shares    = info.get("sharesOutstanding")
        price     = info.get("currentPrice") or info.get("regularMarketPrice")
        wacc      = 0.10   # assumed 10%
        g_term    = 0.03   # terminal growth 3%
        grow_rate = 0.08   # assumed 8% FCF growth

        if fcf and shares and price:
            # DCF intrinsic value (5-year)
            total_pv = 0
            fcf_est  = fcf
            for yr in range(1, 6):
                fcf_est   *= (1 + grow_rate)
                total_pv  += fcf_est / (1 + wacc) ** yr
            terminal  = (fcf_est * (1 + g_term)) / (wacc - g_term)
            terminal_pv = terminal / (1 + wacc) ** 5
            intrinsic = (total_pv + terminal_pv) / shares

            margin_of_safety = ((intrinsic - price) / intrinsic) * 100

            row("DCF Intrinsic Value",  f"${intrinsic:.2f}",
                f"(assumes {grow_rate*100:.0f}% FCF growth, {wacc*100:.0f}% WACC)")
            row("Current Price",        f"${price:.2f}")
            row("Margin of Safety",     f"{margin_of_safety:.1f}%",
                flag(margin_of_safety > 20, "Undervalued", "Overvalued / Fair"))

            # Reverse DCF — implied growth rate
            target_pv = price * shares
            # solve implied growth numerically
            for implied_g in np.arange(-0.05, 0.50, 0.005):
                pv_test = 0
                fcf_t   = fcf
                for yr in range(1, 6):
                    fcf_t   *= (1 + implied_g)
                    pv_test += fcf_t / (1 + wacc) ** yr
                tv_test = (fcf_t * (1 + g_term)) / (wacc - g_term)
                pv_test += tv_test / (1 + wacc) ** 5
                if pv_test >= target_pv:
                    row("Reverse DCF Implied Growth", f"{implied_g*100:.1f}%/yr",
                        "← what market is pricing in")
                    break
        else:
            row("DCF / Reverse DCF", "N/A", "(insufficient FCF or share data)")
    except Exception as e:
        row("DCF / Reverse DCF", "N/A", f"({e})")

# ─────────────────────────────────────────────
# SECTION E: Growth & Profitability
# ─────────────────────────────────────────────

def section_e(info):
    header("SECTION E — GROWTH & PROFITABILITY", "🏆")
    row("Revenue Growth (YoY)",    safe_pct(info.get("revenueGrowth")))
    row("Earnings Growth (YoY)",   safe_pct(info.get("earningsGrowth")))
    row("Profit Margin",           safe_pct(info.get("profitMargins")))
    row("Operating Margin",        safe_pct(info.get("operatingMargins")))
    row("Gross Margin",            safe_pct(info.get("grossMargins")))
    row("EBITDA Margin",           safe_pct(info.get("ebitdaMargins")))
    row("Return on Equity (ROE)",  safe_pct(info.get("returnOnEquity")))
    row("Return on Assets (ROA)",  safe_pct(info.get("returnOnAssets")))

    # ROIC vs WACC
    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── ROIC vs WACC ──")
    try:
        ebit        = info.get("ebit")
        tax_rate    = info.get("effectiveTaxRate") or 0.25
        total_assets= info.get("totalAssets")
        total_debt  = info.get("totalDebt") or 0
        total_cash  = info.get("totalCash")  or 0

        if ebit and total_assets:
            nopat       = ebit * (1 - tax_rate)
            inv_capital = total_assets - total_cash
            roic        = (nopat / inv_capital) * 100 if inv_capital > 0 else None
            wacc        = 10.0  # assumed benchmark

            if roic:
                row("ROIC (est.)",  f"{roic:.1f}%")
                row("WACC (est.)",  f"{wacc:.1f}%",  "(assumed benchmark)")
                spread = roic - wacc
                row("ROIC - WACC",  f"{spread:+.1f}%",
                    flag(spread > 0, "Value CREATING", "Value DESTROYING"))
    except:
        row("ROIC vs WACC", "N/A")

    try:
        rd  = info.get("researchAndDevelopment")
        rev = info.get("totalRevenue")
        row("R&D / Revenue", safe_pct((rd / rev) if (rd and rev) else None))
    except:
        row("R&D / Revenue", "N/A")

# ─────────────────────────────────────────────
# SECTION F: Earnings Quality
# ─────────────────────────────────────────────

def section_f(info, stock):
    header("SECTION F — EARNINGS QUALITY", "📊")
    try:
        cf      = stock.cashflow
        inc     = stock.income_stmt
        bs      = stock.balance_sheet

        # Net Income vs OCF
        net_inc = None
        ocf     = None

        if inc is not None and not inc.empty:
            ni_row = [r for r in inc.index if "Net Income" in str(r)]
            if ni_row:
                net_inc = float(inc.loc[ni_row[0]].iloc[0])

        if cf is not None and not cf.empty:
            ocf_row = [r for r in cf.index if "Operating" in str(r) and "Cash" in str(r)]
            if ocf_row:
                ocf = float(cf.loc[ocf_row[0]].iloc[0])

        if net_inc and ocf:
            row("Net Income",          fmt_large(net_inc))
            row("Operating Cash Flow", fmt_large(ocf))
            ratio = ocf / net_inc if net_inc != 0 else None
            if ratio:
                row("OCF / Net Income",  f"{ratio:.2f}x",
                    flag(ratio > 0.8, "Earnings are cash-backed",
                                      "Earnings may be inflated"))

        # Accrual ratio
        try:
            ta1 = float(bs.iloc[:, 0].get("Total Assets", 0))
            ta2 = float(bs.iloc[:, 1].get("Total Assets", 0))
            avg_assets = (ta1 + ta2) / 2 if ta2 else ta1
            if net_inc and ocf and avg_assets:
                accrual = ((net_inc - ocf) / avg_assets) * 100
                row("Accrual Ratio", f"{accrual:.2f}%",
                    flag(abs(accrual) < 5,
                         "Low accruals (clean earnings)",
                         "High accruals (watch carefully)"))
        except:
            row("Accrual Ratio", "N/A")

    except Exception as e:
        row("Earnings Quality", "N/A", f"({e})")

    # DSO
    try:
        rev     = info.get("totalRevenue")
        ar      = info.get("netReceivables") or info.get("receivables")
        if rev and ar:
            dso = (ar / rev) * 365
            row("Days Sales Outstanding", f"{dso:.0f} days",
                warn(dso < 60, "Normal", "Rising DSO — watch"))
    except:
        row("DSO", "N/A")

# ─────────────────────────────────────────────
# SECTION G: Accounting Red Flags
# ─────────────────────────────────────────────

def section_g(info):
    header("SECTION G — ACCOUNTING RED FLAGS", "🧾")

    checks = []

    # Goodwill bloat
    try:
        goodwill     = info.get("goodwill") or 0
        total_assets = info.get("totalAssets") or 1
        gw_pct       = (goodwill / total_assets) * 100
        if gw_pct > 40:
            checks.append((False, f"Goodwill = {gw_pct:.1f}% of assets (HIGH — acquisition risk)"))
        else:
            checks.append((True,  f"Goodwill = {gw_pct:.1f}% of assets (acceptable)"))
    except:
        checks.append((None, "Goodwill data unavailable"))

    # SBC vs Net Income
    try:
        sbc     = info.get("stockBasedCompensation") or 0
        net_inc = info.get("netIncomeToCommon") or 1
        sbc_pct = abs(sbc / net_inc) * 100 if net_inc else 0
        if sbc_pct > 20:
            checks.append((False, f"SBC = {sbc_pct:.1f}% of net income (HIGH dilution risk)"))
        else:
            checks.append((True,  f"SBC = {sbc_pct:.1f}% of net income (acceptable)"))
    except:
        checks.append((None, "SBC data unavailable"))

    # Debt trend
    try:
        de = info.get("debtToEquity") or 0
        if de > 300:
            checks.append((False, f"D/E = {de:.0f}% — dangerously leveraged"))
        elif de > 150:
            checks.append((None,  f"D/E = {de:.0f}% — elevated, watch carefully"))
        else:
            checks.append((True,  f"D/E = {de:.0f}% — manageable leverage"))
    except:
        checks.append((None, "D/E data unavailable"))

    # Revenue recognition (AR growth proxy)
    try:
        rev_g = info.get("revenueGrowth") or 0
        ar    = info.get("netReceivables") or info.get("receivables") or 0
        rev   = info.get("totalRevenue") or 1
        ar_pct= ar / rev
        if ar_pct > 0.25 and rev_g < 0.05:
            checks.append((False, "AR high vs revenue — possible channel stuffing"))
        else:
            checks.append((True,  "AR vs Revenue looks reasonable"))
    except:
        checks.append((None, "AR data unavailable"))

    # Frequent one-time items (proxy: large gap between reported and adjusted EPS)
    try:
        t_eps = info.get("trailingEps") or 0
        f_eps = info.get("forwardEps")  or 0
        if f_eps and t_eps and abs(f_eps - t_eps) / abs(t_eps) > 0.5:
            checks.append((None,  "Large EPS gap trailing vs forward — verify one-time items"))
        else:
            checks.append((True,  "EPS consistency looks reasonable"))
    except:
        checks.append((None, "EPS comparison unavailable"))

    for ok, msg in checks:
        if ok is True:
            print(f"  {Fore.GREEN}✅  {msg}")
        elif ok is False:
            print(f"  {Fore.RED}❌  {msg}")
        else:
            print(f"  {Fore.YELLOW}⚠️   {msg}")

# ─────────────────────────────────────────────
# SECTION H: Risk Scores
# ─────────────────────────────────────────────

def section_h(info):
    header("SECTION H — RISK & BANKRUPTCY SCORES", "⚠️")

    # ── Altman Z-Score ──
    print(f"  {Fore.CYAN + Style.BRIGHT}── Altman Z-Score (distress predictor) ──")
    try:
        wc   = (info.get("currentAssets", 0) or 0) - (info.get("currentLiabilities", 0) or 0)
        ta   = info.get("totalAssets", 1) or 1
        re   = info.get("retainedEarnings") or info.get("netIncomeToCommon") or 0
        ebit = info.get("ebit") or 0
        mv   = info.get("marketCap") or 0
        tl   = info.get("totalDebt") or 1
        rev  = info.get("totalRevenue") or 0

        x1 = wc  / ta
        x2 = re  / ta
        x3 = ebit/ ta
        x4 = mv  / tl
        x5 = rev / ta

        z = 1.2*x1 + 1.4*x2 + 3.3*x3 + 0.6*x4 + 1.0*x5

        row("Altman Z-Score", f"{z:.2f}")
        if z > 2.99:
            print(f"  {Fore.GREEN}  → Safe Zone (Z > 2.99)")
        elif z > 1.81:
            print(f"  {Fore.YELLOW}  → Grey Zone (1.81–2.99) — monitor closely")
        else:
            print(f"  {Fore.RED}  → Distress Zone (Z < 1.81) — high bankruptcy risk")
    except Exception as e:
        row("Altman Z-Score", "N/A", f"({e})")

    # ── Piotroski F-Score ──
    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── Piotroski F-Score (financial strength 0–9) ──")
    try:
        score = 0
        criteria = []

        roa = info.get("returnOnAssets") or 0
        ocf = info.get("operatingCashflow") or info.get("freeCashflow") or 0
        de  = info.get("debtToEquity") or 0
        cr  = info.get("currentRatio") or 0
        gm  = info.get("grossMargins") or 0
        rev = info.get("revenueGrowth") or 0

        # Profitability
        if roa > 0:          score += 1; criteria.append(("ROA > 0",               True))
        else:                             criteria.append(("ROA > 0",               False))
        if ocf > 0:          score += 1; criteria.append(("OCF > 0",               True))
        else:                             criteria.append(("OCF > 0",               False))
        if ocf > roa:        score += 1; criteria.append(("OCF > ROA (quality)",   True))
        else:                             criteria.append(("OCF > ROA (quality)",   False))

        # Leverage
        if de  < 100:        score += 1; criteria.append(("D/E improving",         True))
        else:                             criteria.append(("D/E improving",         False))
        if cr  > 1.0:        score += 1; criteria.append(("Current ratio > 1",     True))
        else:                             criteria.append(("Current ratio > 1",     False))

        # Operating efficiency
        if gm  > 0.2:        score += 1; criteria.append(("Gross margin > 20%",    True))
        else:                             criteria.append(("Gross margin > 20%",    False))
        if rev > 0:          score += 1; criteria.append(("Revenue growth > 0",    True))
        else:                             criteria.append(("Revenue growth > 0",    False))

        for criterion, passed in criteria:
            icon = Fore.GREEN + "✅" if passed else Fore.RED + "❌"
            print(f"     {icon} {Fore.WHITE}{criterion}")

        row("F-Score Total", f"{score} / 7")
        if score >= 6:
            print(f"  {Fore.GREEN}  → Strong financial health")
        elif score >= 4:
            print(f"  {Fore.YELLOW}  → Average — dig deeper")
        else:
            print(f"  {Fore.RED}  → Weak — high risk")

    except Exception as e:
        row("Piotroski F-Score", "N/A", f"({e})")

# ─────────────────────────────────────────────
# SECTION I: Dividends
# ─────────────────────────────────────────────

def section_i(info):
    header("SECTION I — DIVIDENDS", "💸")
    div_rate  = info.get("dividendRate")
    div_yield = info.get("dividendYield")
    if not div_rate:
        print(f"  {Fore.YELLOW}  → This stock does not pay a dividend.")
        return
    row("Dividend Rate",      safe(div_rate, prefix="$"))
    row("Dividend Yield",     safe_pct(div_yield))
    row("Payout Ratio",       safe_pct(info.get("payoutRatio")))
    row("Ex-Dividend Date",   str(info.get("exDividendDate", "N/A")))
    row("5Y Avg Yield",       safe_pct(info.get("fiveYearAvgDividendYield", 0) / 100
                                       if info.get("fiveYearAvgDividendYield") else None))

# ─────────────────────────────────────────────
# SECTION J: Capital Allocation & Dilution
# ─────────────────────────────────────────────

def section_j(info):
    header("SECTION J — CAPITAL ALLOCATION & DILUTION", "🏗️")
    row("Shares Outstanding",   fmt_large(info.get("sharesOutstanding")))
    row("Float Shares",         fmt_large(info.get("floatShares")))
    row("Shares Short",         fmt_large(info.get("sharesShort")))
    row("Short % of Float",     safe_pct(info.get("shortPercentOfFloat")))

    # SBC
    sbc = info.get("stockBasedCompensation") or info.get("shareBasedCompensation")
    row("Stock-Based Comp",     fmt_large(sbc))

    # FCF Yield
    try:
        fcf    = info.get("freeCashflow") or 0
        mktcap = info.get("marketCap")    or 1
        fcf_y  = (fcf / mktcap) * 100
        row("FCF Yield", f"{fcf_y:.2f}%",
            flag(fcf_y > 4, "Attractive FCF yield", "Low FCF yield"))
    except:
        row("FCF Yield", "N/A")

    row("Capex",                fmt_large(info.get("capitalExpenditures")))
    row("Total Debt",           fmt_large(info.get("totalDebt")))
    row("Total Cash",           fmt_large(info.get("totalCash")))

# ─────────────────────────────────────────────
# SECTION K: Unit Economics
# ─────────────────────────────────────────────

def section_k(info):
    header("SECTION K — UNIT ECONOMICS", "🧩")
    sector = info.get("sector", "")
    if sector not in ["Technology", "Communication Services", "Consumer Cyclical", "Consumer Defensive"]:
        print(f"  {Fore.YELLOW}  → Unit economics most relevant for tech/SaaS/consumer businesses.")
        print(f"     Sector detected: {sector}")
        print(f"     Manual input required for CAC, LTV, Payback Period.")
        return

    print(f"  {Fore.WHITE}  CAC, LTV, and Payback Period are company-specific.")
    print(f"  {Fore.WHITE}  Use the following from company filings/earnings calls:")
    print()
    metrics = [
        ("Customer Acquisition Cost (CAC)",  "$ per customer — from S&M spend / new customers"),
        ("Lifetime Value (LTV)",             "$ per customer — avg revenue × gross margin × avg lifetime"),
        ("LTV / CAC Ratio",                  "> 3x = healthy, > 5x = excellent"),
        ("Payback Period",                   "months to recover CAC — should be < avg customer lifetime"),
        ("Cohort Retention",                 "are older cohorts retaining or churning faster?"),
    ]
    for m, note in metrics:
        print(f"  {Fore.YELLOW}  {m:<35} {Fore.WHITE + Style.DIM}{note}")

# ─────────────────────────────────────────────
# SECTION L: Competitive Position + Reflexivity
# ─────────────────────────────────────────────

def section_l(info, stock):
    header("SECTION L — COMPETITIVE POSITION & BUSINESS QUALITY", "🏁")

    gm  = (info.get("grossMargins")     or 0) * 100
    om  = (info.get("operatingMargins") or 0) * 100
    pm  = (info.get("profitMargins")    or 0) * 100
    roe = (info.get("returnOnEquity")   or 0) * 100

    row("Gross Margin",     f"{gm:.1f}%",  flag(gm  > 40, "Strong pricing power", "Commoditised"))
    row("Operating Margin", f"{om:.1f}%",  flag(om  > 15, "Efficient operations",  "Thin margins"))
    row("Net Margin",       f"{pm:.1f}%",  flag(pm  > 10, "Profitable",            "Margin pressure"))
    row("ROE",              f"{roe:.1f}%", flag(roe > 15, "Strong returns",        "Weak returns"))

    # Moat score (1-10)
    moat_score = 0
    if gm  > 40: moat_score += 2
    if gm  > 60: moat_score += 1
    if om  > 15: moat_score += 2
    if roe > 15: moat_score += 2
    if roe > 25: moat_score += 1
    moat_score = min(moat_score, 10)

    print()
    row("Moat Strength Score", f"{moat_score} / 10")

    # Peer comparison
    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── Peer Comparison ──")
    try:
        peers = stock.recommendations_summary
        sector = info.get("sector", "N/A")
        industry = info.get("industry", "N/A")
        print(f"  {Fore.WHITE}  Sector:   {sector}")
        print(f"  {Fore.WHITE}  Industry: {industry}")
        print(f"  {Fore.WHITE + Style.DIM}  Peer multiples require manual lookup for full accuracy.")
    except:
        pass

    # Revenue concentration
    rev = info.get("totalRevenue") or 0
    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── Revenue Concentration ──")
    print(f"  {Fore.WHITE + Style.DIM}  Check annual report for customer concentration > 10%.")

    # ── Reflexivity Check ── NEW
    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── 🔄 Reflexivity Check (NEW) ──")
    print(f"  {Fore.WHITE}  Does stock price affect business fundamentals?")
    print()

    price = info.get("currentPrice") or info.get("regularMarketPrice") or 0
    high_52 = info.get("fiftyTwoWeekHigh") or price or 1
    low_52  = info.get("fiftyTwoWeekLow")  or price or 1

    pct_from_high = ((price - high_52) / high_52) * 100 if high_52 else 0
    sbc = info.get("stockBasedCompensation") or 0
    rev_total = info.get("totalRevenue") or 1
    sbc_pct = (abs(sbc) / rev_total) * 100

    if pct_from_high < -30:
        print(f"  {Fore.RED}❌  Stock is {abs(pct_from_high):.0f}% below 52W high")
        print(f"  {Fore.RED}    Risk: Debt covenant triggers, talent drain via SBC devaluation,")
        print(f"  {Fore.RED}    difficulty using stock as acquisition currency.")
    elif pct_from_high < -15:
        print(f"  {Fore.YELLOW}⚠️   Stock is {abs(pct_from_high):.0f}% below 52W high — monitor reflexivity risks")
    else:
        print(f"  {Fore.GREEN}✅  Stock near highs — no reflexivity concerns currently")

    if sbc_pct > 5:
        print(f"  {Fore.YELLOW}⚠️   SBC = {sbc_pct:.1f}% of revenue — talent retention tied to stock price")
    else:
        print(f"  {Fore.GREEN}✅  SBC = {sbc_pct:.1f}% of revenue — low reflexivity risk from compensation")

# ─────────────────────────────────────────────
# SECTION M: Segment Analysis
# ─────────────────────────────────────────────

def section_m(info, stock):
    header("SECTION M — SEGMENT ANALYSIS", "🏦")
    print(f"  {Fore.WHITE}  Segment data from yfinance is limited.")
    print(f"  {Fore.WHITE}  For detailed breakdown, check:")
    print(f"  {Fore.YELLOW}  → 10-K / Annual Report → Business Segments")
    print(f"  {Fore.YELLOW}  → Earnings call transcripts")
    print()
    # Show what's available
    try:
        rev = info.get("totalRevenue")
        if rev:
            row("Total Revenue (basis)", fmt_large(rev))
    except:
        pass

# ─────────────────────────────────────────────
# SECTION N: Downside Risk & Volatility
# ─────────────────────────────────────────────

def section_n(stock, ticker):
    header("SECTION N — DOWNSIDE RISK & VOLATILITY", "📉")
    try:
        hist = stock.history(period="2y")
        if hist.empty:
            print(f"  {Fore.YELLOW}  No historical data available.")
            return

        prices = hist["Close"]
        returns = prices.pct_change().dropna()

        # Max Drawdown
        roll_max = prices.cummax()
        drawdown = (prices - roll_max) / roll_max
        max_dd   = drawdown.min() * 100
        row("Max Drawdown (2Y)",    f"{max_dd:.1f}%",
            flag(max_dd > -20, "Mild drawdown", "Significant drawdown"))

        # Sharpe Ratio
        rf      = 0.05  # risk-free rate 5%
        ann_ret = returns.mean() * 252
        ann_std = returns.std() * (252 ** 0.5)
        sharpe  = (ann_ret - rf) / ann_std if ann_std > 0 else 0
        row("Sharpe Ratio",         f"{sharpe:.2f}",
            flag(sharpe > 1.0, "Good risk-adjusted return", "Poor risk-adjusted return"))

        # Annualised Volatility
        vol = ann_std * 100
        row("Annualised Volatility",f"{vol:.1f}%",
            flag(vol < 30, "Moderate volatility", "High volatility"))

        # Beta (from info, confirmed)
        beta = stock.info.get("beta")
        if beta:
            row("Beta",             f"{beta:.2f}",
                flag(beta < 1.5, "Moderate market correlation", "High market sensitivity"))

    except Exception as e:
        row("Volatility Analysis", "N/A", f"({e})")

# ─────────────────────────────────────────────
# SECTION O: Macro Sensitivity + Supply Chain
# ─────────────────────────────────────────────

def section_o(info):
    header("SECTION O — MACRO SENSITIVITY & SUPPLY CHAIN", "🌍")

    sector   = info.get("sector", "")
    country  = info.get("country", "N/A")
    beta     = info.get("beta") or 1.0

    # Rate sensitivity
    rate_sensitive = sector in ["Real Estate", "Utilities", "Financial Services", "Consumer Defensive"]
    print(f"  {Fore.CYAN + Style.BRIGHT}── Interest Rate Sensitivity ──")
    row("Sector", sector)
    if rate_sensitive:
        print(f"  {Fore.YELLOW}⚠️   {sector} is typically rate-sensitive. Rising rates = headwind.")
    else:
        print(f"  {Fore.GREEN}✅  Sector has moderate rate sensitivity.")

    # International exposure
    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── International Exposure ──")
    row("HQ Country", country)
    print(f"  {Fore.WHITE + Style.DIM}  For exact international revenue %, check 10-K geographic segment.")

    # Commodity exposure
    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── Commodity Exposure ──")
    commodity_exposed = sector in ["Energy", "Materials", "Industrials", "Consumer Defensive"]
    if commodity_exposed:
        print(f"  {Fore.YELLOW}⚠️   {sector} typically has commodity input exposure.")
    else:
        print(f"  {Fore.GREEN}✅  Low direct commodity exposure likely.")

    # ── Supply Chain Mapping ── UPGRADED
    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── 🗺️  Supply Chain Mapping (NEW) ──")
    print(f"  {Fore.WHITE}  Key questions to answer from 10-K / supplier filings:")
    checks = [
        "Single-source supplier risk — does 1 supplier = majority of inputs?",
        "Geographic concentration — are suppliers in geopolitically unstable regions?",
        "Just-in-Time vs Just-in-Case — has inventory strategy shifted post-COVID?",
        "Tier-1 supplier financial health — are key suppliers solvent?",
        "Logistical fragility — alternative transport routes if primary blocked?",
    ]
    for c in checks:
        print(f"  {Fore.YELLOW}  □  {c}")

    # Recession behavior
    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── Recession Behavior ──")
    defensive = sector in ["Consumer Defensive", "Healthcare", "Utilities"]
    if defensive:
        print(f"  {Fore.GREEN}✅  {sector} tends to be defensive in recessions.")
    else:
        print(f"  {Fore.YELLOW}⚠️   Monitor how {sector} historically performs in downturns.")

# ─────────────────────────────────────────────
# SECTION P: Insider & Institutional Activity
# ─────────────────────────────────────────────

def section_p(stock, info):
    header("SECTION P — INSIDER & INSTITUTIONAL ACTIVITY", "💼")

    row("% Held by Insiders",      safe_pct(info.get("heldPercentInsiders")))
    row("% Held by Institutions",  safe_pct(info.get("heldPercentInstitutions")))

    # Major holders
    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── Top Institutional Holders ──")
    try:
        holders = stock.institutional_holders
        if holders is not None and not holders.empty:
            display = holders.head(5)[["Holder", "Shares", "% Out"]].copy()
            display["Shares"] = display["Shares"].apply(lambda x: f"{x:,.0f}")
            print(tabulate(display, headers="keys", tablefmt="simple",
                           showindex=False, colalign=("left","right","right")))
        else:
            print(f"  {Fore.YELLOW}  No institutional holder data available.")
    except:
        print(f"  {Fore.YELLOW}  No institutional holder data available.")

    # Insider transactions
    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── Recent Insider Transactions ──")
    try:
        insiders = stock.insider_transactions
        if insiders is not None and not insiders.empty:
            recent = insiders.head(8)
            buys  = len(recent[recent.get("Transaction", recent.columns[0]).str.contains("Buy|Purchase", na=False)])
            sells = len(recent) - buys
            print(f"  {Fore.WHITE}  Last 8 transactions: {Fore.GREEN}{buys} buys  {Fore.RED}{sells} sells")
            if buys > sells:
                print(f"  {Fore.GREEN}✅  Cluster buying signal — insiders bullish")
            elif sells > buys * 2:
                print(f"  {Fore.RED}❌  Heavy insider selling — caution")
            else:
                print(f"  {Fore.YELLOW}⚠️   Mixed signals — investigate further")
        else:
            print(f"  {Fore.YELLOW}  No insider transaction data available.")
    except:
        print(f"  {Fore.YELLOW}  No insider transaction data available.")

# ─────────────────────────────────────────────
# SECTION Q: Management Quality
# ─────────────────────────────────────────────

def section_q(stock, info):
    header("SECTION Q — MANAGEMENT QUALITY", "👔")

    print(f"  {Fore.CYAN + Style.BRIGHT}── Executive Team ──")
    try:
        officers = info.get("companyOfficers", [])
        if officers:
            for o in officers[:6]:
                name  = o.get("name", "N/A")
                title = o.get("title", "N/A")
                age   = o.get("age", "N/A")
                pay   = fmt_large(o.get("totalPay")) if o.get("totalPay") else "N/A"
                print(f"  {Fore.YELLOW}  {name:<28} {Fore.WHITE}{title:<35} Age: {age}  Pay: {pay}")
        else:
            print(f"  {Fore.YELLOW}  No officer data available.")
    except:
        print(f"  {Fore.YELLOW}  No officer data available.")

    # Management quality scores
    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── Management Quality Scores ──")
    print(f"  {Fore.WHITE + Style.DIM}  These require qualitative judgment. Score each 1–10:")
    print()

    criteria = [
        ("Capital Allocation Skill",    "ROIC consistently > WACC? Smart M&A history?"),
        ("Credibility",                 "Delivered on past guidance? Honest about setbacks?"),
        ("Skin in the Game",            f"Insider ownership: {safe_pct(info.get('heldPercentInsiders'))}"),
        ("Long-Term Orientation",       "Comp tied to multi-year outcomes, not quarterly EPS?"),
    ]
    for c, note in criteria:
        print(f"  {Fore.YELLOW}  {c:<30} {Fore.WHITE + Style.DIM}{note}")

# ─────────────────────────────────────────────
# SECTION R: Forward Catalysts
# ─────────────────────────────────────────────

def section_r(stock, info):
    header("SECTION R — FORWARD CATALYSTS", "🔮")

    # Next earnings
    try:
        cal = stock.calendar
        if cal is not None and not cal.empty:
            print(f"  {Fore.CYAN + Style.BRIGHT}── Earnings Calendar ──")
            print(f"  {cal.to_string()}")
        else:
            print(f"  {Fore.YELLOW}  No earnings calendar data available.")
    except:
        print(f"  {Fore.YELLOW}  No earnings calendar data available.")

    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── Catalyst Checklist (fill manually) ──")
    catalysts = [
        "Upcoming earnings — consensus EPS estimate vs your estimate",
        "Product launches / expansion plans announced",
        "Regulatory approvals pending",
        "Rate cuts / macro shifts that benefit this sector",
        "M&A possibilities (acquirer or target)",
        "Index inclusion / exclusion upcoming",
    ]
    for c in catalysts:
        print(f"  {Fore.YELLOW}  □  {c}")

# ─────────────────────────────────────────────
# SECTION S: Recent News
# ─────────────────────────────────────────────

def section_s(stock):
    header("SECTION S — RECENT NEWS", "📰")
    try:
        news = stock.news
        if news:
            for i, item in enumerate(news[:8], 1):
                title     = item.get("title",     "N/A")
                publisher = item.get("publisher", "N/A")
                link      = item.get("link",      "")
                print(f"  {Fore.YELLOW}{i}. {Fore.WHITE}{title}")
                print(f"     {Fore.WHITE + Style.DIM}{publisher}   {link[:60]}")
                print()
        else:
            print(f"  {Fore.YELLOW}  No news data available.")
    except:
        print(f"  {Fore.YELLOW}  No news data available.")

# ─────────────────────────────────────────────
# SECTION T: Technical & Sentiment
# ─────────────────────────────────────────────

def section_t(stock, ticker, save_chart=True):
    header("SECTION T — TECHNICAL & SENTIMENT  ⚠️ timing reference only", "📉")
    print(f"  {Fore.WHITE + Style.DIM}  WARNING: Never let technical signals override your fundamental thesis.")
    print(f"  {Fore.WHITE + Style.DIM}  Use only for entry/exit timing after conviction is established.")
    print()

    try:
        hist = stock.history(period="1y")
        if hist.empty:
            print(f"  {Fore.YELLOW}  No historical data.")
            return

        close = hist["Close"]

        # RSI
        delta = close.diff()
        gain  = delta.clip(lower=0)
        loss  = -delta.clip(upper=0)
        avg_g = gain.rolling(14).mean()
        avg_l = loss.rolling(14).mean()
        rs    = avg_g / avg_l
        rsi   = (100 - 100 / (1 + rs)).iloc[-1]

        row("RSI (14)",     f"{rsi:.1f}",
            flag(30 < rsi < 70, "Neutral range", "Overbought > 70 / Oversold < 30"))

        # Moving averages
        ma50  = close.rolling(50).mean().iloc[-1]
        ma200 = close.rolling(200).mean().iloc[-1]
        price = close.iloc[-1]

        row("50-Day MA",    f"${ma50:.2f}",  flag(price > ma50,  "Price above 50MA",  "Price below 50MA"))
        row("200-Day MA",   f"${ma200:.2f}", flag(price > ma200, "Price above 200MA", "Price below 200MA"))

        if ma50 > ma200:
            print(f"  {Fore.GREEN}✅  Golden Cross (50MA > 200MA) — bullish trend")
        else:
            print(f"  {Fore.RED}❌  Death Cross (50MA < 200MA) — bearish trend")

        # Short interest
        short_pct = stock.info.get("shortPercentOfFloat") or 0
        row("Short % of Float", f"{short_pct*100:.1f}%",
            flag(short_pct < 0.10, "Low short interest", "High short interest"))

        # ── Save Chart ──
        if save_chart:
            try:
                fig, ax = plt.subplots(figsize=(14, 6))
                ax.plot(hist.index, close,        label="Price",   color="#00b4d8", linewidth=2)
                ax.plot(hist.index, close.rolling(50).mean(),  label="50MA",
                        color="#f77f00", linewidth=1.2, linestyle="--")
                ax.plot(hist.index, close.rolling(200).mean(), label="200MA",
                        color="#e63946", linewidth=1.2, linestyle="--")
                ax.fill_between(hist.index, close, close.rolling(50).mean(),
                                alpha=0.05, color="#00b4d8")
                ax.set_title(f"{ticker.upper()} — 1 Year Price Chart", fontsize=14, fontweight="bold")
                ax.set_xlabel("Date"); ax.set_ylabel("Price ($)")
                ax.legend(); ax.grid(alpha=0.3)
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
                plt.xticks(rotation=30)
                plt.tight_layout()
                chart_path = f"{ticker.upper()}_chart.png"
                plt.savefig(chart_path, dpi=150)
                plt.close()
                print(f"\n  {Fore.GREEN}✅  Chart saved → {chart_path}")
            except Exception as e:
                print(f"  {Fore.YELLOW}  Chart could not be saved: {e}")

    except Exception as e:
        print(f"  {Fore.YELLOW}  Technical data unavailable: {e}")

# ─────────────────────────────────────────────
# SECTION U: Analyst Recommendations
# ─────────────────────────────────────────────

def section_u(stock, info):
    header("SECTION U — ANALYST RECOMMENDATIONS  ⚠️ contrarian signal only", "🔍")
    print(f"  {Fore.WHITE + Style.DIM}  WARNING: Consensus = already priced in.")
    print(f"  {Fore.WHITE + Style.DIM}  90% Buy ratings = crowded trade, not opportunity.")
    print()

    row("Analyst Target (Low)",   safe(info.get("targetLowPrice"),  prefix="$"))
    row("Analyst Target (Mean)",  safe(info.get("targetMeanPrice"), prefix="$"))
    row("Analyst Target (High)",  safe(info.get("targetHighPrice"), prefix="$"))
    row("Recommendation",         info.get("recommendationKey", "N/A").upper())
    row("Number of Analysts",     info.get("numberOfAnalystOpinions", "N/A"))

    try:
        rec = stock.recommendations
        if rec is not None and not rec.empty:
            latest = rec.tail(1)
            print()
            print(f"  {Fore.CYAN + Style.BRIGHT}── Latest Consensus ──")
            print(f"  {latest.to_string()}")
    except:
        pass

# ─────────────────────────────────────────────
# SECTION V: Scenario Analysis
# ─────────────────────────────────────────────

def section_v(info):
    header("SECTION V — SCENARIO ANALYSIS (with probabilities)", "📊")
    print(f"  {Fore.WHITE}  Fill in your estimates. Probabilities must sum to 100%.")
    print(f"  {Fore.WHITE}  Base case on Reverse DCF implied growth from Section D.")
    print()

    rev = info.get("totalRevenue") or 0
    pm  = (info.get("profitMargins") or 0) * 100
    pe  = info.get("trailingPE") or 20
    price = info.get("currentPrice") or info.get("regularMarketPrice") or 0

    scenarios = [
        ("🐂 Bull Case",  "25%",  "+20% rev growth", f"{pm+5:.1f}% margin",  "Multiple expansion",  f"${price*1.5:.0f}"),
        ("📊 Base Case",  "50%",  "+8%  rev growth",  f"{pm:.1f}% margin",   "Current multiple",    f"${price*1.1:.0f}"),
        ("🐻 Bear Case",  "25%",  "-5%  rev growth",  f"{pm-5:.1f}% margin", "Multiple compression",f"${price*0.7:.0f}"),
    ]

    table = []
    for name, prob, rev_g, margin, multiple, fv in scenarios:
        table.append([name, prob, rev_g, margin, multiple, fv])

    print(tabulate(table,
        headers=["Scenario", "Probability", "Revenue", "Margin", "Multiple", "Fair Value Est."],
        tablefmt="rounded_outline"))

    print()
    print(f"  {Fore.WHITE + Style.DIM}  ⚠️  These are starter estimates. Adjust based on your thesis.")
    print(f"  {Fore.WHITE + Style.DIM}  Probability-weighted fair value = your expected value.")

    # Kelly inputs
    try:
        bull_fv  = price * 1.5
        bear_fv  = price * 0.7
        upside   = (bull_fv - price) / price
        downside = (price - bear_fv) / price
        if downside > 0:
            b = upside / downside
            p = 0.25  # bull prob
            q = 0.25  # bear prob
            kelly = (p * b - q) / b
            kelly_pct = max(0, kelly * 100)
            print()
            print(f"  {Fore.CYAN + Style.BRIGHT}── Kelly Criterion (position sizing input) ──")
            print(f"  {Fore.WHITE}  Upside (Bull):   {upside*100:.1f}%")
            print(f"  {Fore.WHITE}  Downside (Bear): {downside*100:.1f}%")
            row("Kelly % (full)",   f"{kelly_pct:.1f}%",   "(use half-Kelly for safety)")
            row("Half-Kelly",       f"{kelly_pct/2:.1f}%", "← recommended max position size")
    except:
        pass

# ─────────────────────────────────────────────
# SECTION W: Tier 2 Checklist Scorecard
# ─────────────────────────────────────────────

def section_w(info, stock):
    header("SECTION W — TIER 2 CHECKLIST SCORECARD", "✅")

    checks = []

    # 1. Strong balance sheet
    de = info.get("debtToEquity") or 999
    cr = info.get("currentRatio")  or 0
    checks.append(("Strong balance sheet?",         de < 150 and cr > 1.2))

    # 2. Real earnings (cash-backed)
    fcf = info.get("freeCashflow") or 0
    net = info.get("netIncomeToCommon") or 1
    checks.append(("Real earnings (cash-backed)?",  fcf > 0 and fcf / net > 0.7))

    # 3. Dilution under control
    sbc = abs(info.get("stockBasedCompensation") or 0)
    rev = info.get("totalRevenue") or 1
    checks.append(("Dilution under control?",       sbc / rev < 0.10))

    # 4. Moat present
    gm  = info.get("grossMargins") or 0
    roe = info.get("returnOnEquity") or 0
    checks.append(("Moat present?",                  gm > 0.35 and roe > 0.12))

    # 5. Management trustworthy (proxy: insider ownership)
    insider_pct = info.get("heldPercentInsiders") or 0
    checks.append(("Management skin in the game?",  insider_pct > 0.01))

    # 6. Valuation reasonable
    pe  = info.get("trailingPE") or 999
    eveb= info.get("enterpriseToEbitda") or 999
    checks.append(("Valuation reasonable?",          pe < 35 or eveb < 20))

    # 7. Catalysts exist (proxy: positive earnings growth expected)
    eg  = info.get("earningsGrowth") or 0
    checks.append(("Growth / catalysts visible?",   eg > 0))

    # 8. Earnings quality
    checks.append(("Positive free cash flow?",       fcf > 0))

    passed = sum(1 for _, v in checks if v)
    total  = len(checks)

    # Reason map — explains WHY each failed check matters
    reasons = {
        "Strong balance sheet?":        "High debt or low current ratio. Review liquidity and refinancing risk, especially if rates stay elevated.",
        "Real earnings (cash-backed)?": "Net income is not well-supported by operating cash flow. Could indicate aggressive revenue recognition or working capital build-up.",
        "Dilution under control?":      "Stock-based compensation is high relative to revenue. Shareholders are being diluted — check share count trend over 3 years.",
        "Moat present?":                "Gross margin < 35% or ROE < 12%. Weak evidence of durable competitive advantage. Vulnerable to pricing pressure from competitors.",
        "Management skin in the game?": "Insider ownership < 1%. Management has limited personal stake — less incentive to think like a long-term owner.",
        "Valuation reasonable?":        "P/E > 35x AND EV/EBITDA > 20x. Premium valuation leaves little margin of safety. Run a reverse DCF to check implied growth rate.",
        "Growth / catalysts visible?":  "Earnings growth is negative or zero. Without a clear catalyst, multiple expansion is unlikely. What is the re-rating story?",
        "Positive free cash flow?":     "Negative FCF means the business is consuming cash. Verify whether it is capex-heavy growth investment or cash burn from poor operations.",
    }

    table = []
    for label, ok in checks:
        table.append([
            label,
            (Fore.GREEN + "✅  YES") if ok else (Fore.RED + "❌  NO")
        ])
    print(tabulate(table, headers=["Question", "Answer"], tablefmt="simple"))

    # Print reasons for every failed check
    failed = [(label, ok) for label, ok in checks if not ok]
    if failed:
        print()
        print(f"  {Fore.YELLOW + Style.BRIGHT}  ⚠️  Flags raised — reasons and what to investigate:")
        for label, _ in failed:
            reason = reasons.get(label, "Review this area carefully.")
            print(f"  {Fore.RED}    ✗  {Fore.WHITE + Style.BRIGHT}{label}")
            print(f"  {Fore.WHITE + Style.DIM}       → {reason}")

    print()
    print(f"  {Fore.WHITE}Passed: {Fore.YELLOW}{passed} / {total}")
    if passed >= 6:
        print(f"  {Fore.GREEN + Style.BRIGHT}  → Strong candidate. Proceeding to Tier 3.")
    elif passed >= 4:
        print(f"  {Fore.YELLOW + Style.BRIGHT}  → Mixed signals. Proceeding to Tier 3 — keep flagged areas in mind.")
    else:
        print(f"  {Fore.YELLOW + Style.BRIGHT}  → Multiple red flags. Proceeding to Tier 3 — understand each concern before committing capital.")

    # Always return True — never block progression to Tier 3
    return True

# ─────────────────────────────────────────────
# MAIN TIER 2 FUNCTION
# ─────────────────────────────────────────────

def run_tier2(tier1_data: dict) -> dict:
    ticker = tier1_data["ticker"]
    stock  = tier1_data["stock"]
    info   = tier1_data["info"]

    print()
    print(Fore.CYAN + Style.BRIGHT + "=" * 64)
    print(Fore.CYAN + Style.BRIGHT + f"  🔬 TIER 2: DEEP DIVE — {ticker}")
    print(Fore.CYAN + Style.BRIGHT + "=" * 64)
    print(Fore.WHITE + "  Goal: Understand the business. Let data challenge your thesis.")
    print(Fore.WHITE + "  Time: 2–3 hours max. Sections A → W.")

    section_a(info)
    section_b(info)
    section_c(info)
    section_d(info)
    section_e(info)
    section_f(info, stock)
    section_g(info)
    section_h(info)
    section_i(info)
    section_j(info)
    section_k(info)
    section_l(info, stock)
    section_m(info, stock)
    section_n(stock, ticker)
    section_o(info)
    section_p(stock, info)
    section_q(stock, info)
    section_r(stock, info)
    section_s(stock)
    section_t(stock, ticker)
    section_u(stock, info)
    section_v(info)

    # Checklist last
    proceed = section_w(info, stock)

    return {
        "proceed"  : proceed,
        "ticker"   : ticker,
        "info"     : info,
        "stock"    : stock,
        "tier1"    : tier1_data,
    }


# ─────────────────────────────────────────────
# STANDALONE TEST
# ─────────────────────────────────────────────
if __name__ == "__main__":
    from tier1 import run_tier1
    t = input("Enter ticker: ").strip().upper()
    t1 = run_tier1(t)
    run_tier2(t1)
