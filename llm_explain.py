"""
LLM explanation layer.

Turns a machine label like TIMING_GAP into something a finance person can act
on. Three design rules, all deliberate:

1. THE MODEL NEVER TOUCHES A NUMBER.
   It writes the reasoning for each break CATEGORY. The code injects the actual
   amounts, dates and IDs afterwards. A language model cannot hallucinate a
   figure into a financial report if it is never given one to repeat.

2. ONE CALL PER RUN, NOT ONE PER BREAK.
   225 breaks fall into ~9 categories. Explaining the category once and reusing
   it costs a single request instead of 225. Results are cached to disk, so
   repeat runs cost nothing.

3. IT DEGRADES GRACEFULLY.
   No API key, no network, or a malformed response all fall back to built-in
   text. The reconciliation itself never depends on the model being reachable.

4. IT IS PROVIDER-AGNOSTIC.
   Groq, Gemini and OpenRouter all speak the same OpenAI-compatible format, so
   the layer works with whichever key is present. Groq and Gemini both issue
   keys free with no credit card, and one call per run means the free tiers
   are never a constraint.

Set a key first (Groq recommended - free, no card, console.groq.com/keys):
    Windows :  set GROQ_API_KEY=gsk_...
    Mac     :  export GROQ_API_KEY=gsk_...
"""

import json
import os
import urllib.error
import urllib.request

CACHE_PATH = "data/explanations.json"

# Provider is chosen by whichever key is present. All three speak the same
# OpenAI-compatible chat format except Anthropic, handled separately below.
# Groq and Gemini both issue keys free with no card - one call per run means
# the free tiers are never a constraint.
PROVIDERS = [
    ("GROQ_API_KEY", "https://api.groq.com/openai/v1/chat/completions",
     "llama-3.3-70b-versatile", "Groq (free)"),
    ("GEMINI_API_KEY",
     "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
     "gemini-2.5-flash", "Gemini (free)"),
    ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/chat/completions",
     "meta-llama/llama-3.3-70b-instruct:free", "OpenRouter (free)"),
]


def active_provider():
    """Return (env_var, url, model, label) for the first key that is set."""
    for entry in PROVIDERS:
        if os.environ.get(entry[0]):
            return entry
    return None


# Everything the model needs to know about the domain, in one place.
BREAK_CONTEXT = {
    "TIMING_GAP": "Payment captured inside the reporting period but settles "
                  "after it (T+2 cycle), so it is absent from this settlement file.",
    "REFUND_NOT_SETTLED": "A refund was raised; the deduction appears in a "
                          "later settlement batch, not the current one.",
    "PARTIAL_REFUND": "Part of the order was refunded, so the settled amount "
                      "is legitimately lower than the original order value.",
    "CHARGEBACK_DEDUCTION": "A customer dispute was upheld and the amount was "
                            "clawed back out of the settlement.",
    "UNRECORDED_PAYMENT": "The gateway settled a payment that does not exist "
                          "in the merchant's own order ledger.",
    "DUPLICATE_LEDGER_ENTRY": "The same order was booked twice in the merchant "
                              "ledger, overstating revenue.",
    "ROUNDING_DIFF": "Sub-rupee difference between order value and settled "
                     "amount, below materiality but worth tracking in aggregate.",
    "MISSING_IN_BANK": "A settlement batch has no matching bank credit. The "
                       "money has not arrived.",
    "UTR_FORMAT_MISMATCH": "The bank recorded the UTR in a different format. "
                           "The money DID arrive; this is a data quality issue.",
}

FALLBACK = {
    k: {"cause": v, "action": "Review and confirm.", "severity": "medium"}
    for k, v in BREAK_CONTEXT.items()
}

PROMPT = """You are a reconciliation analyst at an Indian payment gateway.

For each break type below, write:
  "cause"    - one sentence a finance person can understand, explaining why the
               books and the bank disagree
  "action"   - one short imperative sentence: what should be done about it
  "severity" - exactly one of: low, medium, high

Severity guidance: money that has not arrived or is overstated is high.
Legitimate accounting differences that need no intervention are low.

Do NOT invent or mention any amounts, dates, order IDs or counts. Those are
filled in by the calling system. Write about the category in general.

Break types:
{types}

Respond with ONLY a JSON object mapping each break type to an object with keys
cause, action and severity. No markdown fences, no preamble.
"""


def _load_cache():
    try:
        with open(CACHE_PATH) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _save_cache(data):
    try:
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        with open(CACHE_PATH, "w") as f:
            json.dump(data, f, indent=2)
    except OSError:
        pass


def get_explanations(use_cache=True):
    """
    Return {break_type: {cause, action, severity}}.

    Tries cache, then the API, then the built-in fallback. Never raises - a
    reconciliation run must not fail because a model was unreachable.
    """
    if use_cache:
        cached = _load_cache()
        if cached:
            return cached

    provider = active_provider()
    if not provider:
        return FALLBACK

    env_var, url, model, _label = provider
    listing = "\n".join(f"- {k}: {v}" for k, v in BREAK_CONTEXT.items())

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(types=listing)}],
        "temperature": 0.2,
    }).encode()

    request = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ[env_var]}",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            body = json.loads(response.read())
        text = body["choices"][0]["message"]["content"]

        text = text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            text = text[4:] if text.startswith("json") else text
        parsed = json.loads(text.strip())

        # Validate before trusting it. A model that returned the wrong shape
        # must not silently corrupt a financial report.
        clean = {}
        for key in BREAK_CONTEXT:
            entry = parsed.get(key)
            if isinstance(entry, dict) and "cause" in entry and "action" in entry:
                clean[key] = {
                    "cause": str(entry["cause"]),
                    "action": str(entry["action"]),
                    "severity": str(entry.get("severity", "medium")).lower(),
                }
            else:
                clean[key] = FALLBACK[key]

        _save_cache(clean)
        return clean

    except (urllib.error.URLError, KeyError, ValueError, TimeoutError):
        return FALLBACK


def explain_row(row, explanations):
    """
    Build the final sentence for one break.

    The cause and action come from the model. Every number comes from the row.
    This split is the whole point of the module.
    """
    label = row.get("break_type", "CLEAN")
    if label == "CLEAN":
        return ""

    info = explanations.get(label, FALLBACK.get(label))
    if not info:
        return ""

    facts = []
    order_id = row.get("order_id")
    if order_id and str(order_id) != "nan":
        facts.append(f"Order {order_id}")

    gross = row.get("gross_amount")
    settled = row.get("amount")
    try:
        if gross == gross and settled == settled:  # both non-NaN
            gap = round(float(gross) - float(settled), 2)
            facts.append(f"booked at Rs {float(gross):,.2f}, "
                         f"settled at Rs {float(settled):,.2f} "
                         f"(difference Rs {gap:,.2f})")
        elif gross == gross:
            facts.append(f"booked at Rs {float(gross):,.2f}, not settled")
    except (TypeError, ValueError):
        pass

    prefix = ". ".join(facts)
    return f"{prefix}. {info['cause']} {info['action']}".strip()


if __name__ == "__main__":
    exp = get_explanations(use_cache=False)
    provider = active_provider()
    print(f"Source: {provider[3] if provider else 'built-in fallback (no key set)'}\n")
    for key, value in exp.items():
        print(f"[{value['severity'].upper():<6}] {key}")
        print(f"   {value['cause']}")
        print(f"   -> {value['action']}\n")
