"""
TIER 3: Conviction Layer
Goal: Make a decision. Not more research.
Time limit: 20-30 minutes
Powered by: Google Gemini API
"""

from groq import Groq
from colorama import Fore, Style, init
from tabulate import tabulate
import os
import time

init(autoreset=True)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def header(text, emoji=""):
    width = 64
    print()
    print(Fore.MAGENTA + Style.BRIGHT + "━" * width)
    print(Fore.MAGENTA + Style.BRIGHT + f"  {emoji} {text}")
    print(Fore.MAGENTA + Style.BRIGHT + "━" * width)

def row(label, value, note=""):
    note_str = f"  {Fore.WHITE + Style.DIM}{note}" if note else ""
    print(f"  {Fore.WHITE}{label:<32} {Fore.YELLOW}{str(value):<20}{note_str}")

def fmt_large(val):
    try:
        if val is None: return "N/A"
        if abs(val) >= 1e12: return f"${val/1e12:.2f}T"
        if abs(val) >= 1e9:  return f"${val/1e9:.2f}B"
        if abs(val) >= 1e6:  return f"${val/1e6:.2f}M"
        return f"${val:,.0f}"
    except:
        return "N/A"

def safe(val, multiplier=1, decimals=2, suffix="", prefix=""):
    try:
        if val is None: return "N/A"
        return f"{prefix}{val*multiplier:,.{decimals}f}{suffix}"
    except:
        return "N/A"

# ─────────────────────────────────────────────
# GEMINI SETUP
# ─────────────────────────────────────────────

def setup_gemini(api_key: str):
    client = Groq(api_key=api_key)
    return client

def ask_gemini(client, prompt: str, label: str = "") -> str:
    """Call Groq API with error handling and rate limit retry."""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            print(f"  {Fore.WHITE + Style.DIM}  🤖 Generating {label}...", end="", flush=True)
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1000,
                temperature=0.7,
            )
            print(f" {Fore.GREEN}done")
            return response.choices[0].message.content.strip()
        except Exception as e:
            err = str(e)
            if "429" in err or "rate_limit" in err.lower():
                wait = 30 * (attempt + 1)
                print(f" {Fore.YELLOW}rate limited — waiting {wait}s before retry {attempt+1}/{max_retries}...")
                time.sleep(wait)
            else:
                print(f" {Fore.RED}failed ({e})")
                return f"[AI generation failed: {e}]"
    return "[AI generation failed: rate limit exceeded after retries. Wait and try again.]"

# ─────────────────────────────────────────────
# BUILD CONTEXT SUMMARY FOR AI
# ─────────────────────────────────────────────

def build_context(info: dict) -> str:
    """Compress Tier 2 data into a prompt-friendly context string."""
    def g(key, mult=1, suffix=""):
        val = info.get(key)
        if val is None: return "N/A"
        try: return f"{val*mult:.2f}{suffix}"
        except: return str(val)

    return f"""
COMPANY: {info.get('longName', 'N/A')} ({info.get('symbol', 'N/A')})
SECTOR: {info.get('sector', 'N/A')} | INDUSTRY: {info.get('industry', 'N/A')}
COUNTRY: {info.get('country', 'N/A')}

PRICE & SIZE:
- Current Price: ${info.get('currentPrice') or info.get('regularMarketPrice', 'N/A')}
- Market Cap: {fmt_large(info.get('marketCap'))}
- 52W Range: ${info.get('fiftyTwoWeekLow', 'N/A')} - ${info.get('fiftyTwoWeekHigh', 'N/A')}
- Beta: {g('beta')}

FINANCIALS:
- Revenue (TTM): {fmt_large(info.get('totalRevenue'))}
- Revenue Growth: {g('revenueGrowth', 100, '%')}
- Gross Margin: {g('grossMargins', 100, '%')}
- Operating Margin: {g('operatingMargins', 100, '%')}
- Net Margin: {g('profitMargins', 100, '%')}
- Free Cash Flow: {fmt_large(info.get('freeCashflow'))}
- Total Debt: {fmt_large(info.get('totalDebt'))}
- Cash: {fmt_large(info.get('totalCash'))}

VALUATION:
- P/E (Trailing): {g('trailingPE')}x
- P/E (Forward): {g('forwardPE')}x
- EV/EBITDA: {g('enterpriseToEbitda')}x
- Price/Book: {g('priceToBook')}x

RETURNS:
- ROE: {g('returnOnEquity', 100, '%')}
- ROA: {g('returnOnAssets', 100, '%')}
- Earnings Growth: {g('earningsGrowth', 100, '%')}

RISK:
- Debt/Equity: {g('debtToEquity')}%
- Current Ratio: {g('currentRatio')}x
- Short % Float: {g('shortPercentOfFloat', 100, '%')}

OWNERSHIP:
- Insider %: {g('heldPercentInsiders', 100, '%')}
- Institution %: {g('heldPercentInstitutions', 100, '%')}

ANALYST:
- Recommendation: {info.get('recommendationKey', 'N/A').upper()}
- Target (Mean): ${info.get('targetMeanPrice', 'N/A')}
"""

# ─────────────────────────────────────────────
# SECTION 22: Investment Thesis
# ─────────────────────────────────────────────

def section_22(client, context, ticker):
    header("SECTION 22 — INVESTMENT THESIS", "🎯")

    prompt = f"""
You are a professional equity analyst writing an investment thesis.
Based on this stock data:

{context}

Write a concise investment thesis with these exact sections:

1. CORE THESIS (2-3 sentences max): Why should this stock go up?
2. KEY DRIVERS (3 bullet points): Growth / Margin expansion / Multiple re-rating
3. TIME HORIZON: Short (< 1yr) / Medium (1-3yr) / Long (3yr+) — pick one and justify briefly
4. ONE-LINE UPSIDE: Complete this: "This stock goes up if..."
5. ONE-LINE RISK: Complete this: "This thesis fails if..."

Be direct. No hedging. Write like a fund manager presenting to an investment committee.
"""
    result = ask_gemini(client, prompt, "investment thesis")
    print()
    for line in result.split("\n"):
        if any(h in line for h in ["CORE THESIS", "KEY DRIVERS", "TIME HORIZON", "ONE-LINE"]):
            print(f"  {Fore.CYAN + Style.BRIGHT}{line}")
        elif line.strip().startswith(("•", "-", "*")):
            print(f"  {Fore.YELLOW}  {line.strip()}")
        elif line.strip():
            print(f"  {Fore.WHITE}  {line}")
    return result

# ─────────────────────────────────────────────
# SECTION 23: Variant Perception
# ─────────────────────────────────────────────

def section_23(client, context, ticker):
    header("SECTION 23 — VARIANT PERCEPTION / YOUR EDGE", "🧠")

    prompt = f"""
You are an experienced hedge fund analyst identifying investment edge.
Based on this stock data:

{context}

Analyze the Variant Perception with these exact sections:

1. WHAT THE MARKET BELIEVES: Current consensus view on this stock (2-3 sentences)
2. THE CONTRARIAN VIEW: What a smart investor might believe differently (2-3 sentences)
3. WHY THE MARKET COULD BE WRONG: Specific reasons with data references (3 bullet points)
4. THE EDGE: In one sentence, what is the potential alpha here?

Be specific. Reference actual numbers from the data. Avoid generic statements.
"""
    result = ask_gemini(client, prompt, "variant perception")
    print()
    for line in result.split("\n"):
        if any(h in line for h in ["MARKET BELIEVES", "CONTRARIAN", "MARKET COULD", "THE EDGE"]):
            print(f"  {Fore.CYAN + Style.BRIGHT}{line}")
        elif line.strip().startswith(("•", "-", "*")):
            print(f"  {Fore.YELLOW}  {line.strip()}")
        elif line.strip():
            print(f"  {Fore.WHITE}  {line}")
    return result

# ─────────────────────────────────────────────
# SECTION 24: Disconfirming Evidence
# ─────────────────────────────────────────────

def section_24(client, context, ticker):
    header("SECTION 24 — DISCONFIRMING EVIDENCE", "🔴")

    prompt = f"""
You are a short-seller stress-testing a long thesis.
Based on this stock data:

{context}

Play devil's advocate. Provide:

1. THE BEAR CASE (3-4 sentences): Most compelling argument to NOT own this stock
2. TOP 3 RED FLAGS: Specific data points that concern you most
3. WHAT A SMART BEAR WOULD SAY: One devastating question about this business
4. WHAT YOU ARE POSSIBLY MISSING: 2 blind spots a bull investor might have

Be ruthless. The goal is to break the thesis, not confirm it.
"""
    result = ask_gemini(client, prompt, "disconfirming evidence")
    print()
    for line in result.split("\n"):
        if any(h in line for h in ["BEAR CASE", "RED FLAGS", "SMART BEAR", "POSSIBLY MISSING"]):
            print(f"  {Fore.RED + Style.BRIGHT}{line}")
        elif line.strip().startswith(("•", "-", "*")):
            print(f"  {Fore.YELLOW}  {line.strip()}")
        elif line.strip():
            print(f"  {Fore.WHITE}  {line}")
    return result

# ─────────────────────────────────────────────
# SECTION 24B: Pre-Mortem
# ─────────────────────────────────────────────

def section_24b(client, context, ticker):
    header("SECTION 24B — PRE-MORTEM ANALYSIS  ← NEW", "🪦")
    print(f"  {Fore.WHITE + Style.DIM}  Assume it's 3 years later and this was a total loss.")
    print(f"  {Fore.WHITE + Style.DIM}  Work backwards. What happened?")

    prompt = f"""
It is 3 years in the future. An investment in {ticker} has resulted in a total loss (stock down 80%+).

Based on this company data:
{context}

Conduct a Pre-Mortem analysis:

1. MOST LIKELY CAUSE OF FAILURE: The single most plausible reason this went to zero / near-zero
2. SECOND SCENARIO: Another realistic path to failure
3. EARLY WARNING SIGNS: What indicators would have appeared 6-12 months before the collapse?
4. THE MISTAKE: What assumption in the original bull thesis turned out to be wrong?
5. LESSON: One sentence — what should the investor have caught earlier?

Write as if this already happened. Past tense. Be specific and realistic.
"""
    result = ask_gemini(client, prompt, "pre-mortem")
    print()
    for line in result.split("\n"):
        if any(h in line for h in ["LIKELY CAUSE", "SECOND SCENARIO", "WARNING SIGNS", "THE MISTAKE", "LESSON"]):
            print(f"  {Fore.RED + Style.BRIGHT}{line}")
        elif line.strip().startswith(("•", "-", "*")):
            print(f"  {Fore.YELLOW}  {line.strip()}")
        elif line.strip():
            print(f"  {Fore.WHITE}  {line}")
    return result

# ─────────────────────────────────────────────
# SECTION 25: Exit Conditions / Kill Switch
# ─────────────────────────────────────────────

def section_25(client, context, ticker):
    header("SECTION 25 — EXIT CONDITIONS / KILL SWITCH", "💣")

    prompt = f"""
You are a disciplined portfolio manager defining exit rules for a position in {ticker}.

Based on this company data:
{context}

Define clear exit conditions:

1. THESIS BROKEN CONDITIONS (3 specific triggers): Exactly what would make you sell immediately
2. FINANCIAL RED FLAGS TO MONITOR (3 metrics): Specific numbers that would trigger concern
3. MANAGEMENT RED FLAGS (2 behaviors): What management actions would make you exit
4. VALUATION EXIT PRICE: At what P/E or price would this become too expensive to hold?
5. REVIEW CHECKPOINT: What specific metric do you check every quarter?

Be precise. Use actual numbers where possible. These must be actionable rules, not vague guidelines.
"""
    result = ask_gemini(client, prompt, "exit conditions")
    print()
    for line in result.split("\n"):
        if any(h in line for h in ["THESIS BROKEN", "FINANCIAL RED", "MANAGEMENT", "VALUATION EXIT", "REVIEW"]):
            print(f"  {Fore.CYAN + Style.BRIGHT}{line}")
        elif line.strip().startswith(("•", "-", "*")):
            print(f"  {Fore.YELLOW}  {line.strip()}")
        elif line.strip():
            print(f"  {Fore.WHITE}  {line}")
    return result

# ─────────────────────────────────────────────
# SECTION 26: AI-Powered Summary
# ─────────────────────────────────────────────

def section_26(client, context, ticker):
    header("SECTION 26 — AI-POWERED SUMMARY", "🤖")

    prompt = f"""
You are a senior portfolio manager giving a final briefing on {ticker} to an investment committee.

Based on all this data:
{context}

Write a comprehensive but concise summary:

1. THE BUSINESS (2 sentences): What does this company actually do and how does it make money?
2. FINANCIAL HEALTH VERDICT (2 sentences): Is the balance sheet and cash flow solid or concerning?
3. VALUATION VERDICT (2 sentences): Is it cheap, fair, or expensive? Reference specific multiples.
4. BULL CASE NARRATIVE (3 sentences): The best possible outcome and why it could happen.
5. BEAR CASE NARRATIVE (3 sentences): The worst realistic outcome and why it could happen.
6. THE BOTTOM LINE (2 sentences): Your overall view. Direct and unhedged.

Total length: ~300 words. Write for a sophisticated investor who has already seen the data.
"""
    result = ask_gemini(client, prompt, "AI summary")
    print()
    for line in result.split("\n"):
        if any(h in line for h in ["THE BUSINESS", "FINANCIAL", "VALUATION", "BULL CASE", "BEAR CASE", "BOTTOM LINE"]):
            print(f"  {Fore.CYAN + Style.BRIGHT}{line}")
        elif line.strip().startswith(("•", "-", "*")):
            print(f"  {Fore.YELLOW}  {line.strip()}")
        elif line.strip():
            print(f"  {Fore.WHITE}  {line}")
    return result

# ─────────────────────────────────────────────
# SECTION 27: Decision Dashboard
# ─────────────────────────────────────────────

def section_27(client, context, ticker):
    header("SECTION 27 — DECISION DASHBOARD (Weighted Score)", "🧮")

    prompt = f"""
Score {ticker} on these 5 dimensions. Return ONLY a JSON-like structure, nothing else.

Based on:
{context}

Return exactly this format (replace numbers with your scores):
QUALITY: 7
GROWTH: 6
RISK: 5
VALUATION: 6
MANAGEMENT: 7
REASONING: One sentence per dimension explaining each score.

Scores are 1-10. Be honest, not generous. 5 = average. 7+ = genuinely good. 9+ = exceptional.
"""
    result = ask_gemini(client, prompt, "decision dashboard")

    # Parse scores
    scores = {}
    weights = {"QUALITY": 0.25, "GROWTH": 0.20, "RISK": 0.20, "VALUATION": 0.25, "MANAGEMENT": 0.10}

    for line in result.split("\n"):
        for dim in weights:
            if line.strip().startswith(dim + ":"):
                try:
                    val = line.split(":")[1].strip().split()[0]
                    scores[dim] = float(val)
                except:
                    scores[dim] = 5.0

    # Fill missing
    for dim in weights:
        if dim not in scores:
            scores[dim] = 5.0

    # Weighted score
    weighted = sum(scores[d] * weights[d] for d in weights)

    print()
    table = []
    for dim, w in weights.items():
        score = scores.get(dim, 5.0)
        bar   = "█" * int(score) + "░" * (10 - int(score))
        color = Fore.GREEN if score >= 7 else (Fore.YELLOW if score >= 5 else Fore.RED)
        table.append([dim, f"{w*100:.0f}%", f"{score:.1f}/10", f"{color}{bar}"])

    print(tabulate(table,
        headers=["Dimension", "Weight", "Score", "Visual"],
        tablefmt="rounded_outline"))

    print()
    color = Fore.GREEN if weighted >= 7 else (Fore.YELLOW if weighted >= 5 else Fore.RED)
    print(f"  {Fore.WHITE + Style.BRIGHT}Weighted Total Score:  {color + Style.BRIGHT}{weighted:.1f} / 10")
    print(f"  {Fore.WHITE + Style.DIM}  ⚠️  Treat as a range (±1.5 pts is noise), not a precise truth.")

    # Print AI reasoning if present
    reasoning_start = False
    print()
    for line in result.split("\n"):
        if "REASONING" in line:
            reasoning_start = True
            print(f"  {Fore.CYAN + Style.BRIGHT}── AI Reasoning ──")
            continue
        if reasoning_start and line.strip():
            print(f"  {Fore.WHITE + Style.DIM}  {line.strip()}")

    return scores, weighted

# ─────────────────────────────────────────────
# SECTION 28: Position Sizing + Kelly
# ─────────────────────────────────────────────

def section_28(info, scores, weighted_score):
    header("SECTION 28 — POSITION SIZING (Kelly Criterion)", "🧭")

    price     = info.get("currentPrice") or info.get("regularMarketPrice") or 0
    target    = info.get("targetMeanPrice") or price * 1.15
    low_tgt   = info.get("targetLowPrice")  or price * 0.75

    # Kelly Criterion
    upside   = (target - price) / price   if price else 0.15
    downside = (price - low_tgt) / price  if price else 0.15

    b = upside / downside if downside > 0 else 1
    p = 0.50  # base case probability
    q = 0.25  # bear case probability

    kelly     = max(0, (p * b - q) / b)
    half_kelly= kelly / 2
    suggested = min(half_kelly * 100, 20)  # hard cap at 20%

    # Risk classification
    beta = info.get("beta") or 1.0
    de   = info.get("debtToEquity") or 0
    if beta > 1.5 or de > 200:
        risk_level = Fore.RED    + "HIGH"
    elif beta > 1.0 or de > 100:
        risk_level = Fore.YELLOW + "MEDIUM"
    else:
        risk_level = Fore.GREEN  + "LOW"

    row("Current Price",        f"${price:.2f}")
    row("Analyst Target (Mean)",f"${target:.2f}")
    row("Downside Target",      f"${low_tgt:.2f}")
    print()
    row("Upside Potential",     f"{upside*100:.1f}%")
    row("Downside Risk",        f"{downside*100:.1f}%")
    row("Kelly Full %",         f"{kelly*100:.1f}%",    "(theoretical max)")
    row("Half-Kelly (safer)",   f"{half_kelly*100:.1f}%")

    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── Position Recommendation ──")
    row("Conviction Score",     f"{weighted_score:.1f} / 10")
    row("Risk Level",           "", risk_level)
    print()

    print(f"  {Fore.WHITE + Style.BRIGHT}  Suggested Allocation:  ", end="")
    if suggested >= 10:
        print(f"{Fore.GREEN + Style.BRIGHT}{suggested:.1f}% of portfolio")
    elif suggested >= 5:
        print(f"{Fore.YELLOW + Style.BRIGHT}{suggested:.1f}% of portfolio")
    else:
        print(f"{Fore.RED + Style.BRIGHT}{suggested:.1f}% of portfolio  (very small / consider skipping)")

    print()
    print(f"  {Fore.RED + Style.BRIGHT}  ⚠️  HARD RULE: Never exceed 20% in any single stock.")
    print(f"  {Fore.WHITE + Style.DIM}  Size for survival first. Conviction ≠ concentration.")

    return suggested

# ─────────────────────────────────────────────
# SECTION 29: Portfolio Fit
# ─────────────────────────────────────────────

def section_29(info):
    header("SECTION 29 — PORTFOLIO FIT", "🌐")

    sector  = info.get("sector", "N/A")
    country = info.get("country", "N/A")
    beta    = info.get("beta") or 1.0

    print(f"  {Fore.WHITE}  Sector:   {Fore.YELLOW}{sector}")
    print(f"  {Fore.WHITE}  Country:  {Fore.YELLOW}{country}")
    print(f"  {Fore.WHITE}  Beta:     {Fore.YELLOW}{beta:.2f}  (market correlation proxy)")
    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── Portfolio Questions (answer manually) ──")
    questions = [
        "Do you already own other stocks in this sector? (concentration risk)",
        "Does this correlate highly with your existing holdings?",
        "Does adding this increase or decrease overall portfolio beta?",
        "Does this give you geographic diversification or concentration?",
        "If this drops 40%, does it materially affect your overall portfolio?",
    ]
    for q in questions:
        print(f"  {Fore.YELLOW}  □  {q}")

# ─────────────────────────────────────────────
# SECTION 30: Final Verdict
# ─────────────────────────────────────────────

def section_30(client, context, ticker, weighted_score, suggested_alloc):
    header("SECTION 30 — FINAL VERDICT", "✅")

    prompt = f"""
You are making a final investment decision on {ticker}.

All analysis complete. Weighted score: {weighted_score:.1f}/10. 
Suggested position size: {suggested_alloc:.1f}% of portfolio.

Based on:
{context}

Give the final verdict:

VERDICT: [BUY / WATCH / AVOID] — pick one, no hedging
ONE-LINE UP: "This stock goes up because..."
ONE-LINE RISK: "This thesis fails if..."
TIME HORIZON: [SHORT / MEDIUM / LONG]
CONFIDENCE: [LOW / MEDIUM / HIGH]
FINAL THOUGHT (1 sentence): The single most important thing to remember about this investment.

Be direct. An investor is about to commit real money based on this.
"""
    result = ask_gemini(client, prompt, "final verdict")

    print()
    # Parse and display verdict prominently
    verdict = "WATCH"  # default
    for line in result.split("\n"):
        if "VERDICT:" in line:
            if "BUY" in line.upper():
                verdict = "BUY"
            elif "AVOID" in line.upper():
                verdict = "AVOID"
            else:
                verdict = "WATCH"
            break

    # Display verdict banner
    print()
    if verdict == "BUY":
        color = Fore.GREEN
        banner = "█" * 20 + "  BUY  " + "█" * 20
    elif verdict == "AVOID":
        color = Fore.RED
        banner = "█" * 18 + "  AVOID  " + "█" * 18
    else:
        color = Fore.YELLOW
        banner = "█" * 18 + "  WATCH  " + "█" * 18

    print(f"  {color + Style.BRIGHT}{banner}")
    print()

    for line in result.split("\n"):
        if any(h in line for h in ["VERDICT:", "ONE-LINE", "TIME HORIZON", "CONFIDENCE", "FINAL THOUGHT"]):
            print(f"  {Fore.CYAN + Style.BRIGHT}{line}")
        elif line.strip():
            print(f"  {Fore.WHITE}  {line}")

    return verdict

# ─────────────────────────────────────────────
# SECTION 31: Post-Buy Tracking
# ─────────────────────────────────────────────

def section_31(info, ticker):
    header("SECTION 31 — POST-INVESTMENT TRACKING", "📌")
    print(f"  {Fore.WHITE}  Set these as quarterly reminders after you buy.")
    print()

    metrics = [
        ("Revenue growth stays positive",          f"Currently: {safe(info.get('revenueGrowth'), 100, suffix='%')}"),
        ("Free cash flow remains positive",        f"Currently: {fmt_large(info.get('freeCashflow'))}"),
        ("Gross margin not deteriorating",         f"Currently: {safe(info.get('grossMargins'), 100, suffix='%')}"),
        ("Debt/Equity not rising sharply",         f"Currently: {safe(info.get('debtToEquity'), suffix='%')}"),
        ("No major insider selling clusters",      "Check each quarter"),
        ("Management guidance credibility",        "Did they deliver vs last quarter?"),
        ("Thesis catalyst — still on track?",      "Define your specific milestone"),
        ("Competitor moves — moat still intact?",  "Any new entrants or pricing pressure?"),
    ]

    for metric, current in metrics:
        print(f"  {Fore.YELLOW}  □  {Fore.WHITE}{metric:<44} {Fore.WHITE + Style.DIM}{current}")

    print()
    print(f"  {Fore.CYAN + Style.BRIGHT}── Trigger Conditions ──")
    triggers = [
        ("ADD to position if",   "Thesis strengthens + price drops > 15% without fundamental change"),
        ("TRIM position if",     "Stock rises > 50% and valuation becomes stretched"),
        ("SELL immediately if",  "Thesis is broken (see Section 25 exit conditions)"),
        ("REVIEW urgently if",   "Revenue growth goes negative for 2+ consecutive quarters"),
    ]
    for action, condition in triggers:
        print(f"  {Fore.GREEN + Style.BRIGHT}  {action:<20} {Fore.WHITE}{condition}")

# ─────────────────────────────────────────────
# MAIN TIER 3 FUNCTION
# ─────────────────────────────────────────────

def run_tier3(tier2_data: dict, api_key: str) -> dict:
    ticker = tier2_data["ticker"]
    info   = tier2_data["info"]

    print()
    print(Fore.MAGENTA + Style.BRIGHT + "=" * 64)
    print(Fore.MAGENTA + Style.BRIGHT + f"  🎯 TIER 3: CONVICTION LAYER — {ticker}")
    print(Fore.MAGENTA + Style.BRIGHT + "=" * 64)
    print(Fore.WHITE + "  Goal: Make a decision. Not more research.")
    print(Fore.WHITE + "  Time: 20–30 minutes max.")
    print(Fore.WHITE + "  Powered by: Google Gemini AI")

    # Setup Gemini
    try:
        client = setup_gemini(api_key)
        print(f"  {Fore.GREEN}✅  Gemini API connected")
    except Exception as e:
        print(f"  {Fore.RED}❌  Gemini API failed: {e}")
        print(f"  {Fore.YELLOW}  Check your API key and try again.")
        return {"verdict": "ERROR", "ticker": ticker}

    # Build context
    context = build_context(info)

    # Run all sections
    thesis       = section_22(client, context, ticker)
    time.sleep(1)
    variant      = section_23(client, context, ticker)
    time.sleep(1)
    disconfirm   = section_24(client, context, ticker)
    time.sleep(1)
    premortem    = section_24b(client, context, ticker)
    time.sleep(1)
    exit_conds   = section_25(client, context, ticker)
    time.sleep(1)
    ai_summary   = section_26(client, context, ticker)
    time.sleep(1)
    scores, weighted = section_27(client, context, ticker)
    time.sleep(1)
    suggested    = section_28(info, scores, weighted)
    section_29(info)
    time.sleep(1)
    verdict      = section_30(client, context, ticker, weighted, suggested)
    section_31(info, ticker)

    print()
    print(Fore.MAGENTA + Style.BRIGHT + "=" * 64)
    print(Fore.MAGENTA + Style.BRIGHT + f"  🏁 TIER 3 COMPLETE — {ticker}")
    print(Fore.MAGENTA + Style.BRIGHT + "=" * 64)

    return {
        "verdict"       : verdict,
        "ticker"        : ticker,
        "scores"        : scores,
        "weighted_score": weighted,
        "suggested_alloc": suggested,
        "thesis"        : thesis,
        "ai_summary"    : ai_summary,
    }


# ─────────────────────────────────────────────
# STANDALONE TEST
# ─────────────────────────────────────────────
if __name__ == "__main__":
    from tier1 import run_tier1
    from tier2 import run_tier2

    ticker  = input("Enter ticker: ").strip().upper()
    api_key = input("Enter Groq API key: ").strip()

    t1 = run_tier1(ticker)
    t2 = run_tier2(t1)
    run_tier3(t2, api_key)
