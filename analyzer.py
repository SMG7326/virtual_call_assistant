import json
from typing import Any
import ollama

MODEL_NAME = "qwen2.5:1.5b"


import re

INDIAN_ORGS: dict[str, list[str]] = {
    # Banking & Payments
    "SBI": [r"\bsbi\b", "state bank of india", "state bank"],
    "HDFC Bank": [r"\bhdfc\b", "hdfc bank"],
    "ICICI Bank": [r"\bicici\b", "icici bank"],
    "Axis Bank": [r"\baxis\b", "axis bank"],
    "Kotak Mahindra Bank": [r"\bkotak\b", "kotak bank"],
    "PNB": [r"\bpnb\b", "punjab national bank"],
    "Bank of Baroda": [r"\bbob\b", "bank of baroda"],
    "RBI": [r"\brbi\b", "reserve bank of india", "reserve bank"],
    "NPCI / UPI": [r"\bnpci\b", r"\bupi\b", "bhim"],

    # Law Enforcement, Courts & Government
    "Cyber Crime / Police": [
        "cyber crime",
        "cyber cell",
        "cyber police",
        r"\bpolice\b",
        "crime branch",
        "station house",
    ],
    "CBI / ED / Court": [
        r"\bcbi\b",
        "central bureau of investigation",
        "enforcement directorate",
        "supreme court",
        "high court",
        "court warrant",
        "arrest warrant",
    ],
    "Income Tax / GST": [
        "income tax",
        r"\bit department\b",
        r"\bgst\b",
    ],
    "TRAI / Telecom Authority": [
        r"\btrai\b",
        "telecom regulatory",
        "sim disconnect",
        "sim block",
    ],

    # Courier, Parcel & Logistics
    "India Post / Customs": [
        "india post",
        "speed post",
        r"\bcustoms\b",
        "parcel",
        "fedex",
        "dhl",
        "bluedart",
        "blue dart",
        "dtdc",
    ],

    # Telecom & Popular Indian Consumer Services
    "Jio": [r"\bjio\b", "reliance jio"],
    "Airtel": [r"\bairtel\b", "bharti airtel"],
    "Vi": [r"\bvi\b", "vodafone", "idea"],
    "Amazon": [r"\bamazon\b"],
    "Flipkart": [r"\bflipkart\b"],
}


def _detect_indian_org(text: str, fallback_org: str) -> str:
    lower = text.lower()
    for canonical_name, patterns in INDIAN_ORGS.items():
        for pattern in patterns:
            if re.search(pattern, lower):
                return canonical_name

    cleaned_fallback = (fallback_org or "").strip()
    return cleaned_fallback if cleaned_fallback else "General / Unverified"

PHONETIC_FIXES: list[tuple[str, str]] = [
    (r"\bo\s*t\s*p\b", "otp"),
    (r"\boh\s+tea\s+pee\b", "otp"),
    (r"\bc\s*v\s*v\b", "cvv"),
    (r"\bu\s*p\s*i\b", "upi"),
    (r"\byou\s+pee\s+eye\b", "upi"),
    (r"\bk\s*y\s*c\b", "kyc"),
    (r"\bkay\s+why\s+see\b", "kyc"),
    (r"\bs\s*b\s*i\b", "sbi"),
    (r"\bess\s+bee\s+eye\b", "sbi"),
    (r"\br\s*b\s*i\b", "rbi"),
    (r"\bt\s*r\s*a\s*i\b", "trai"),
    (r"\bany\s+desk\b", "anydesk"),
    (r"\bannie\s+desk\b", "anydesk"),
]


def normalize_accent_text(text: str) -> str:
    cleaned = (text or "").strip()
    for pattern, replacement in PHONETIC_FIXES:
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()

def _apply_your_conditions(
    raw_text: str,
    translated_text: str,
    llm_data: dict[str, Any],
    recent_context: list[str] | None = None,
) -> dict[str, Any]:
    """
    YOUR RULE ENGINE:
    Inspect `raw_text`, `translated_text`, and `llm_data` to set:
    - org_name (str)
    - signals (list[str])
    - risk_score (int: 0-100)
    - risk_level (str: 'SAFE', 'CAUTION', or 'HIGH_RISK')
    - agreement (str)
    """
    combined = f"{raw_text} {translated_text}".lower()
    history_str = " ".join(recent_context or [])
    window_combined = f"{history_str} {raw_text} {translated_text}".lower()

    # 1. Initialize starting values FIRST (before any .append() calls)
    signals: list[str] = []
    agreement = str(llm_data.get("agreement") or "").strip()

    try:
        risk_score = int(llm_data.get("risk_score", 0))
    except (TypeError, ValueError):
        risk_score = 0

    risk_level = str(llm_data.get("risk_level") or "SAFE").strip().upper()

    # 2. Organization detection (Indian org rules first, then LLM fallback)
    llm_org = str(llm_data.get("org_name") or "").strip()
    org_name = _detect_indian_org(combined, llm_org)
    if org_name != "General / Unverified":
        signals.append(f"org:{org_name}")

    # 3. COMMERCIAL / OFFER / BILLING CONDITIONS (Broad / Low-Severity first)
    commercial_terms = [
        "plan", "subscription", "package", "offer", "discount",
        "loan", "credit card", "insurance", "fee", "charges", "bill", "payment",
    ]
    if any(term in combined for term in commercial_terms):
        signals.append("commercial_mention")
        if risk_level == "SAFE" and risk_score < 25:
            risk_score = 20

    # Extra check: commercial pitch + urgent/upfront/fee pressure
    if any(t in combined for t in commercial_terms) and any(
        p in combined for p in ["urgent", "immediately", "today only", "processing fee", "advance"]
    ):
        signals.append("commercial_pressure")
        risk_score = max(risk_score, 65)
        if risk_level != "HIGH_RISK":
            risk_level = "CAUTION"

    # 4. VERBAL AGREEMENT CONDITIONS (Moderate severity)
    agreement_terms = [
        "i agree", "yes i will pay", "main pay karunga",
        "bhej dunga", "theek hai", "done sir", "confirm", "subscribe",
    ]
    if any(term in combined for term in agreement_terms):
        signals.append("verbal_agreement")
        if not agreement:
            agreement = raw_text.strip()
        if any(t in combined for t in commercial_terms):
            signals.append("commercial_agreement")
        risk_score = max(risk_score, 45)
        if risk_level == "SAFE":
            risk_level = "CAUTION"

    # 5. HIGH-RISK SCAM / COERCION CONDITIONS (Hard override last)
    high_risk_terms = [
        "otp", "cvv", "upi pin", "password",
        "anydesk", "teamviewer", "rustdesk",
        "arrest", "warrant", "digital arrest",
        "account block", "account will be blocked", "account is blocked",
        "account suspended", "account freeze",
        "sim block", "sim will be blocked", "sim suspended",
    ]
    
    if any(term in combined for term in high_risk_terms):
        signals.append("high_risk_trigger")
        risk_score = max(risk_score, 90)
        risk_level = "HIGH_RISK"

    # 6. Imposter authority check (runs after both org_name and final risk_level are set)
    if org_name != "General / Unverified" and risk_level == "HIGH_RISK":
        signals.append("imposter_authority_risk")

    risk_score = max(0, min(100, risk_score))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"
# 6. Imposter authority check (runs after both org_name and final risk_level are set)
    if org_name != "General / Unverified" and risk_level == "HIGH_RISK":
        signals.append("imposter_authority_risk")

    risk_score = max(0, min(100, risk_score))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"

        return {
        "translated_text": translated_text,
        "org_name": org_name or "General / Unverified",
        "signals": signals,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "agreement": agreement,
    }
    
    # 7. CROSS-SENTENCE CONDITIONS (checks across recent lines + current line)
    if org_name != "General / Unverified" and any(t in window_combined for t in high_risk_terms):
        if "imposter_authority_risk" not in signals:
            signals.append("imposter_authority_risk")
        risk_score = max(risk_score, 90)
        risk_level = "HIGH_RISK"

    if any(t in window_combined for t in commercial_terms) and any(
        a in window_combined for a in agreement_terms
    ):
        if "cross_line_commercial_agreement" not in signals:
            signals.append("cross_line_commercial_agreement")

    # Final safety clamp & risk_level validation
    risk_score = max(0, min(100, int(risk_score)))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"

    return {
        "org_name": org_name,
        "signals": signals,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "agreement": agreement,
    }
# 6. Imposter authority check (runs after both org_name and final risk_level are set)
    if org_name != "General / Unverified" and risk_level == "HIGH_RISK":
        signals.append("imposter_authority_risk")

    risk_score = max(0, min(100, risk_score))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"

        return {
        "translated_text": translated_text,
        "org_name": org_name or "General / Unverified",
        "signals": signals,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "agreement": agreement,
    }
    
    # 7. CROSS-SENTENCE CONDITIONS (checks across recent lines + current line)
    if org_name != "General / Unverified" and any(t in window_combined for t in high_risk_terms):
        if "imposter_authority_risk" not in signals:
            signals.append("imposter_authority_risk")
        risk_score = max(risk_score, 90)
        risk_level = "HIGH_RISK"

    if any(t in window_combined for t in commercial_terms) and any(
        a in window_combined for a in agreement_terms
    ):
        if "cross_line_commercial_agreement" not in signals:
            signals.append("cross_line_commercial_agreement")

    # Final safety clamp & risk_level validation
    risk_score = max(0, min(100, int(risk_score)))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"


    
    # 7. CROSS-SENTENCE CONDITIONS (checks across recent lines + current line)
    if org_name != "General / Unverified" and any(t in window_combined for t in high_risk_terms):
        if "imposter_authority_risk" not in signals:
            signals.append("imposter_authority_risk")
        risk_score = max(risk_score, 90)
        risk_level = "HIGH_RISK"
# 6. Imposter authority check (runs after both org_name and final risk_level are set)
    if org_name != "General / Unverified" and risk_level == "HIGH_RISK":
        signals.append("imposter_authority_risk")

    risk_score = max(0, min(100, risk_score))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"

        return {
        "translated_text": translated_text,
        "org_name": org_name or "General / Unverified",
        "signals": signals,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "agreement": agreement,
    }
    
    # 7. CROSS-SENTENCE CONDITIONS (checks across recent lines + current line)
    if org_name != "General / Unverified" and any(t in window_combined for t in high_risk_terms):
        if "imposter_authority_risk" not in signals:
            signals.append("imposter_authority_risk")
        risk_score = max(risk_score, 90)
        risk_level = "HIGH_RISK"

    if any(t in window_combined for t in commercial_terms) and any(
        a in window_combined for a in agreement_terms
    ):
        if "cross_line_commercial_agreement" not in signals:
            signals.append("cross_line_commercial_agreement")

    # Final safety clamp & risk_level validation
    risk_score = max(0, min(100, int(risk_score)))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"

    return {
        "org_name": org_name,
        "signals": signals,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "agreement": agreement,
    }
# 6. Imposter authority check (runs after both org_name and final risk_level are set)
    if org_name != "General / Unverified" and risk_level == "HIGH_RISK":
        signals.append("imposter_authority_risk")

    risk_score = max(0, min(100, risk_score))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"

        return {
        "translated_text": translated_text,
        "org_name": org_name or "General / Unverified",
        "signals": signals,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "agreement": agreement,
    }
    
    # 7. CROSS-SENTENCE CONDITIONS (checks across recent lines + current line)
    if org_name != "General / Unverified" and any(t in window_combined for t in high_risk_terms):
        if "imposter_authority_risk" not in signals:
            signals.append("imposter_authority_risk")
        risk_score = max(risk_score, 90)
        risk_level = "HIGH_RISK"

    if any(t in window_combined for t in commercial_terms) and any(
        a in window_combined for a in agreement_terms
    ):
        if "cross_line_commercial_agreement" not in signals:
            signals.append("cross_line_commercial_agreement")

    # Final safety clamp & risk_level validation
    risk_score = max(0, min(100, int(risk_score)))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"

    return {
        "org_name": org_name,
        "signals": signals,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "agreement": agreement,
    }
# 6. Imposter authority check (runs after both org_name and final risk_level are set)
    if org_name != "General / Unverified" and risk_level == "HIGH_RISK":
        signals.append("imposter_authority_risk")

    risk_score = max(0, min(100, risk_score))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"

        return {
        "translated_text": translated_text,
        "org_name": org_name or "General / Unverified",
        "signals": signals,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "agreement": agreement,
    }
    
    # 7. CROSS-SENTENCE CONDITIONS (checks across recent lines + current line)
    if org_name != "General / Unverified" and any(t in window_combined for t in high_risk_terms):
        if "imposter_authority_risk" not in signals:
            signals.append("imposter_authority_risk")
        risk_score = max(risk_score, 90)
        risk_level = "HIGH_RISK"

    if any(t in window_combined for t in commercial_terms) and any(
        a in window_combined for a in agreement_terms
    ):
        if "cross_line_commercial_agreement" not in signals:
            signals.append("cross_line_commercial_agreement")

    # Final safety clamp & risk_level validation
    risk_score = max(0, min(100, int(risk_score)))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"

    return {
        "org_name": org_name,
        "signals": signals,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "agreement": agreement,
    }
# 6. Imposter authority check (runs after both org_name and final risk_level are set)
    if org_name != "General / Unverified" and risk_level == "HIGH_RISK":
        signals.append("imposter_authority_risk")

    risk_score = max(0, min(100, risk_score))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"

        return {
        "translated_text": translated_text,
        "org_name": org_name or "General / Unverified",
        "signals": signals,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "agreement": agreement,
    }
    
    # 7. CROSS-SENTENCE CONDITIONS (checks across recent lines + current line)
    if org_name != "General / Unverified" and any(t in window_combined for t in high_risk_terms):
        if "imposter_authority_risk" not in signals:
            signals.append("imposter_authority_risk")
        risk_score = max(risk_score, 90)
        risk_level = "HIGH_RISK"

    if any(t in window_combined for t in commercial_terms) and any(
        a in window_combined for a in agreement_terms
    ):
        if "cross_line_commercial_agreement" not in signals:
            signals.append("cross_line_commercial_agreement")

    # Final safety clamp & risk_level validation
    risk_score = max(0, min(100, int(risk_score)))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"

    return {
        "org_name": org_name,
        "signals": signals,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "agreement": agreement,
    }
# 6. Imposter authority check (runs after both org_name and final risk_level are set)
    if org_name != "General / Unverified" and risk_level == "HIGH_RISK":
        signals.append("imposter_authority_risk")

    risk_score = max(0, min(100, risk_score))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"

        return {
        "translated_text": translated_text,
        "org_name": org_name or "General / Unverified",
        "signals": signals,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "agreement": agreement,
    }
    
    # 7. CROSS-SENTENCE CONDITIONS (checks across recent lines + current line)
    if org_name != "General / Unverified" and any(t in window_combined for t in high_risk_terms):
        if "imposter_authority_risk" not in signals:
            signals.append("imposter_authority_risk")
        risk_score = max(risk_score, 90)
        risk_level = "HIGH_RISK"

    if any(t in window_combined for t in commercial_terms) and any(
        a in window_combined for a in agreement_terms
    ):
        if "cross_line_commercial_agreement" not in signals:
            signals.append("cross_line_commercial_agreement")

    # Final safety clamp & risk_level validation
    risk_score = max(0, min(100, int(risk_score)))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"

    return {
        "org_name": org_name,
        "signals": signals,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "agreement": agreement,
    }

    if any(t in window_combined for t in commercial_terms) and any(
        a in window_combined for a in agreement_terms
    ):
        if "cross_line_commercial_agreement" not in signals:
            signals.append("cross_line_commercial_agreement")

    # Final safety clamp & risk_level validation
    risk_score = max(0, min(100, int(risk_score)))
    if risk_level not in {"SAFE", "CAUTION", "HIGH_RISK"}:
        risk_level = "SAFE"

    return {
        "org_name": org_name,
        "signals": signals,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "agreement": agreement,
    }

def analyze_line(raw_text: str, recent_context: list[str] | None = None) -> dict[str, Any]:
    text = normalize_accent_text(raw_text)
    if not text:
        return {
            "translated_text": "",
            "org_name": "General / Unverified",
            "signals": [],
            "risk_score": 0,
            "risk_level": "SAFE",
            "agreement": "",
        }

    context_list = [normalize_accent_text(c) for c in (recent_context or []) if c and c.strip()][-3:]
    context_block = "\n".join(f"- {c}" for c in context_list) if context_list else "- (none)"

    prompt = f"""
You are an Indian phone call fraud & safety detector.
Translate the target line into clear English (keep OTP, CVV, UPI, KYC, SBI, HDFC, ICICI, RBI, TRAI, AnyDesk, and amounts intact).
Apply Indian banking & call-safety common sense:
- Real banks, telecoms, or police NEVER threaten sudden account/SIM blocking, arrest, or demand OTP, PIN, CVV, or screen-sharing apps.
- Threats of account/SIM suspension, legal action, urgency, or credential requests are HIGH_RISK (risk_score 85-100).
- Sales pitches with fees, loans, or urgent payment pressure are CAUTION (risk_score 45-75).
- Normal conversation is SAFE (risk_score 0-20).

Return ONLY valid JSON with these exact keys:
"translated_text", "org_name", "risk_score", "risk_level", "agreement".

Recent prior lines (context only):
{context_block}

Target line:
"{text}"
""".strip()
    

    llm_data: dict[str, Any] = {}
    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            format="json",
        )
        parsed = json.loads(response["message"]["content"])
        if isinstance(parsed, dict):
            llm_data = parsed
    except Exception:
        llm_data = {}

    translated_text = str(llm_data.get("translated_text") or text).strip()
    return _apply_your_conditions(
        raw_text=text,
        translated_text=translated_text,
        llm_data=llm_data,
        recent_context=context_list,
    )

 