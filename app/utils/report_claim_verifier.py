"""Conservative verification of generated numeric report claims."""

import re


_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "half": 0.5,
}
_DURATION_RE = re.compile(
    r"\b(?P<number>\d+(?:\.\d+)?|"
    + "|".join(_NUMBER_WORDS)
    + r")\s*[- ]?\s*(?P<unit>minutes?|mins?|hours?|hrs?|days?)\b",
    flags=re.IGNORECASE,
)
_AMOUNT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![A-Za-z0-9_])"
)
_GAP_WORDS = re.compile(
    r"\b(gap|apart|interval|elapsed|separated|between|time difference)\b",
    re.IGNORECASE,
)
_AMOUNT_WORDS = re.compile(
    r"\b(amount|transaction|maximum|max|largest|highest|total|sum|average|mean|spent|value)\b",
    re.IGNORECASE,
)


def _number(value):
    if isinstance(value, str) and value.lower() in _NUMBER_WORDS:
        return float(_NUMBER_WORDS[value.lower()])
    return float(value)


def _close(a, b):
    return abs(float(a) - float(b)) <= max(0.01, abs(float(b)) * 0.0001)


def _relevant_tables(context, facts, *, amount=False):
    text = str(context or "").lower()
    available = set((facts or {}).get("tables", {}))
    if amount:
        if "transaction" in text or "payment" in text:
            return {"Transactions"}
        return available
    if any(word in text for word in ("authentication", "auth event", "login", "otp", "mpin")):
        return {"Authentication_Logs"}
    if "biometric" in text:
        return {"Biometric_Logs"}
    if "session" in text or "ip address" in text:
        return {"Network_Sessions"}
    if "transaction" in text or "payment" in text:
        return {"Transactions"}
    return available


def _known_intervals(facts, context=None):
    values = set()
    selected = _relevant_tables(context, facts, amount=False)
    for table_name, table in (facts or {}).get("tables", {}).items():
        if selected and table_name not in selected:
            continue
        for item in table.get("intervals", []) or []:
            if isinstance(item, dict) and isinstance(item.get("minutes"), (int, float)):
                values.add(float(item["minutes"]))
        summary = table.get("interval_minutes_summary") or {}
        for key in ("min", "median", "max"):
            if isinstance(summary.get(key), (int, float)):
                values.add(float(summary[key]))
    return values

def _known_amounts(facts, context=None):
    values = set()
    selected = _relevant_tables(context, facts, amount=True)
    for table_name, table in (facts or {}).get("tables", {}).items():
        if selected and table_name not in selected:
            continue
        amount = table.get("amount_facts") or {}
        for key in ("min", "max", "sum", "mean"):
            if isinstance(amount.get(key), (int, float)):
                values.add(float(amount[key]))
        for item in amount.get("observed_values", []) or []:
            if isinstance(item, (int, float)):
                values.add(float(item))
    return values


def verify_report_claims(text, deterministic_facts):
    """Return unsupported explicit time-gap and amount claims.

    The verifier is intentionally conservative: it checks only claims with
    explicit units/context and never invents replacement numbers.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    issues = []
    for match in _DURATION_RE.finditer(text):
        context = text[max(0, match.start() - 55): min(len(text), match.end() + 55)]
        if not _GAP_WORDS.search(context):
            continue
        try:
            number = _number(match.group("number"))
        except (TypeError, ValueError):
            continue
        unit = match.group("unit").lower()
        factor = 60 if unit.startswith(("hour", "hr")) else (
            1440 if unit.startswith("day") else 1
        )
        minutes = number * factor
        intervals = _known_intervals(deterministic_facts, context)
        if not any(_close(minutes, known) for known in intervals):
            issues.append({
                "kind": "unsupported_time_gap",
                "claim": match.group(0),
                "context": context.strip(),
                "reason": (
                    f"The stated gap is {minutes:g} minutes, but it does not "
                    "match a Python-computed interval in the retrieved rows."
                ),
            })

    for match in _AMOUNT_RE.finditer(text):
        context = text[max(0, match.start() - 60): min(len(text), match.end() + 60)]
        if not _AMOUNT_WORDS.search(context):
            continue
        raw = match.group("number").replace(",", "")
        try:
            amount = float(raw)
        except ValueError:
            continue
        amounts = _known_amounts(deterministic_facts, context)
        if not any(_close(amount, known) for known in amounts):
            issues.append({
                "kind": "unsupported_amount",
                "claim": match.group(0),
                "context": context.strip(),
                "reason": (
                    f"The stated amount {amount:g} does not match an observed "
                    "Amount value or Python-computed Amount statistic."
                ),
            })

    # De-duplicate identical findings while retaining their first context.
    unique = []
    seen = set()
    for issue in issues:
        key = (issue["kind"], issue["claim"].lower())
        if key not in seen:
            seen.add(key)
            unique.append(issue)
    return unique


def redact_unsupported_sentences(text, issues):
    """Replace sentences containing unsupported numeric claims with a note."""
    if not issues or not isinstance(text, str):
        return text, []
    spans = []
    for issue in issues:
        claim = issue.get("claim", "")
        if not claim:
            continue
        for match in re.finditer(re.escape(claim), text, flags=re.IGNORECASE):
            start = text.rfind("\n", 0, match.start()) + 1
            candidates = [
                text.rfind(". ", start, match.start()),
                text.rfind("; ", start, match.start()),
                text.rfind("! ", start, match.start()),
                text.rfind("? ", start, match.start()),
            ]
            start = max(candidates) + 2 if max(candidates) >= 0 else start
            ends = [
                pos for pos in (
                    text.find(". ", match.end()),
                    text.find("! ", match.end()),
                    text.find("? ", match.end()),
                    text.find("\n", match.end()),
                ) if pos >= 0
            ]
            end = min(ends) + 1 if ends else len(text)
            spans.append((start, end, issue))
    if not spans:
        return text, []
    spans.sort(key=lambda item: (item[0], item[1]))
    merged = []
    for start, end, issue in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (
                merged[-1][0], max(merged[-1][1], end),
                merged[-1][2] + [issue],
            )
        else:
            merged.append((start, end, [issue]))
    output = text
    for start, end, related in reversed(merged):
        kinds = ", ".join(sorted({item["kind"] for item in related}))
        output = (
            output[:start]
            + f"[WITHHELD: {kinds} claim could not be verified against "
              "Python-computed evidence facts.]"
            + output[end:]
        )
    notes = [
        f"Withheld {issue['kind']} claim: {issue['claim']}."
        for issue in issues
    ]
    return output, notes
