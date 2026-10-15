import html
import re

from marketmind.db import connect

# Case-insensitive name aliases (regex fragments). Only distinctive phrases go here.
CI = {
    "ADANIENT": ["Adani Enterprises"],
    "ADANIPORTS": ["Adani Ports"],
    "APOLLOHOSP": ["Apollo Hospitals"],
    "ASIANPAINT": ["Asian Paints"],
    "AXISBANK": ["Axis Bank"],
    "BSE": ["BSE Ltd", "BSE Limited", "BSE share price", "BSE stock price",
            r"BSE shares? (jump|surge|rally|fall|slump|gain|tumble|climb|soar|slide|zoom)s?"],
    "TRENT": ["Trent Ltd", "Trent Limited", r"(?<!Severn )Trent (share|stock)s?", r"(?<!Severn )Trent's",
            r"(?<!Severn )Trent Q[1-4]", "Zudio", "Westside"],
    "BAJAJ-AUTO": ["Bajaj Auto"],
    "BAJFINANCE": ["Bajaj Finance"],
    "BAJAJFINSV": ["Bajaj Finserv"],
    "BEL": ["Bharat Electronics"],
    "BHARTIARTL": ["Bharti Airtel", "Airtel"],
    "CIPLA": ["Cipla"],
    "COALINDIA": ["Coal India"],
    "DRREDDY": [r"Dr\.? Reddy"],
    "EICHERMOT": ["Eicher Motors", "Royal Enfield"],
    "ETERNAL": ["Eternal Ltd", "Eternal Limited", r"Eternal (share|stock)s?", "Zomato", "Blinkit"],
    "GRASIM": ["Grasim"],
    "HCLTECH": ["HCL ?Tech", "HCL Technologies"],
    "HDFCBANK": ["HDFC Bank"],
    "HDFCLIFE": ["HDFC Life"],
    "HINDALCO": ["Hindalco"],
    "HINDUNILVR": ["Hindustan Unilever"],
    "ICICIBANK": ["ICICI Bank"],
    "INFY": ["Infosys"],
    "INDIGO": ["InterGlobe Aviation"],
    "JSWSTEEL": ["JSW Steel"],
    "JIOFIN": ["Jio Financial"],
    "KOTAKBANK": ["Kotak Mahindra Bank", "Kotak Bank"],
    "LT": ["Larsen (&|and) Toubro"],
    "M&M": ["Mahindra (&|and) Mahindra"],
    "MARUTI": ["Maruti"],
    "MAXHEALTH": ["Max Healthcare"],
    "NESTLEIND": ["Nestl[eé] India"],
    "ONGC": ["Oil (&|and) Natural Gas"],
    "POWERGRID": ["Power ?Grid"],
    "RELIANCE": ["Reliance Industries"],
    "SBILIFE": ["SBI Life"],
    "SHRIRAMFIN": ["Shriram Finance"],
    "SBIN": ["State Bank of India"],
    "SUNPHARMA": ["Sun Pharma"],
    "TCS": ["Tata Consultancy"],
    "TATACONSUM": ["Tata Consumer"],
    # Tata Motors was demerged; plain "Tata Motors" is ambiguous, so we only take passenger-vehicle cues.
"TMPV": [r"Tata Motors(?! CV| Commercial| Limited| Ltd| Finance)", "Jaguar Land Rover"],
    "TATASTEEL": ["Tata Steel"],
    "TECHM": ["Tech Mahindra"],
    "TITAN": ["Titan Company", "Titan Co\\b", "Tanishq", r"Titan (share|stock)s?"],
    "ULTRACEMCO": ["UltraTech"],
}

# Case-sensitive aliases: short all-caps names that would otherwise match ordinary words.
CS = {
    "BAJAJ-AUTO": [],
    "HINDUNILVR": ["HUL"],
    "INDIGO": ["IndiGo"],
    "ITC": [r"ITC(?! Hotels)"],
    "NTPC": [r"NTPC(?! Green)"],
    "LT": ["L&T"],
    "M&M": ["M&M"],
    "RELIANCE": ["RIL"],
    "SBIN": [r"SBI(?! Life| Cards| MF| Mutual| General)"],
    "TCS": ["TCS"],
    "TMPV": ["JLR"],
}

# Symbols whose raw ticker is too ambiguous to use as an alias.
NO_TICKER = {"TRENT", "ETERNAL", "TITAN", "BSE", "BEL", "ITC", "LT", "BAJAJ-AUTO", "M&M", "NTPC"}
_L, _R = r"(?<![A-Za-z0-9])", r"(?![A-Za-z0-9])"


def _compile(parts, flags):
    return re.compile(_L + "(?:" + "|".join(parts) + ")" + _R, flags) if parts else None


def build_patterns(symbols):
    pats = {}
    for s in symbols:
        ci = _compile(CI.get(s, []), re.I)
        cs_parts = list(CS.get(s, []))
        if s not in NO_TICKER and s.isalpha() and len(s) >= 4:
            cs_parts.append(re.escape(s))
        cs = _compile(cs_parts, 0)
        pats[s] = [p for p in (ci, cs) if p]
    return pats


def clean_text(title, summary):
    t = f"{title or ''} {summary or ''}"
    return html.unescape(re.sub(r"<[^>]+>", " ", t))


def tag(text, pats):
    return sorted(s for s, ps in pats.items() if any(p.search(text) for p in ps))


def tag_all(symbols):
    """Re-tags every article. Idempotent, so edits to the alias tables apply retroactively."""
    conn = connect()
    pats = build_patterns(symbols)
    conn.execute("DELETE FROM news_entities")
    rows = conn.execute("SELECT id, title, summary FROM news").fetchall()
    n_tagged = 0
    for nid, title, summary in rows:
        syms = tag(clean_text(title, summary), pats)
        n_tagged += bool(syms)
        conn.executemany("INSERT OR IGNORE INTO news_entities (news_id, symbol) VALUES (?,?)",
                         [(nid, s) for s in syms])
    conn.commit()
    return len(rows), n_tagged