import sqlite3
from datetime import datetime, timezone
from typing import Any

_conn: sqlite3.Connection | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def start_call() -> sqlite3.Connection:
    """
    Initializes a fresh RAM-only (:memory:) SQLite database for a single call
    and creates the `call_lines` and `call_alerts` tables.
    """
    global _conn
    if _conn is not None:
        _conn.close()

    _conn = sqlite3.connect(":memory:")
    _conn.row_factory = sqlite3.Row

    _conn.executescript(
        """
        CREATE TABLE call_lines (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time_said TEXT NOT NULL,
            raw_text TEXT NOT NULL,
            translated_text TEXT DEFAULT '',
            org_name TEXT DEFAULT 'General / Unverified',
            signals TEXT DEFAULT '',
            risk_score INTEGER DEFAULT 0,
            risk_level TEXT DEFAULT 'SAFE',
            is_agreement INTEGER DEFAULT 0,
            agreement TEXT DEFAULT ''
        );

        CREATE TABLE call_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time_created TEXT NOT NULL,
            alert_type TEXT NOT NULL,
            message TEXT NOT NULL
        );
        """
    )
    _conn.commit()
    return _conn


def _get_conn() -> sqlite3.Connection:
    if _conn is None:
        raise RuntimeError("No active call database. Call start_call() first.")
    return _conn


def save_line(
    raw_text: str,
    translated_text: str = "",
    org_name: str = "General / Unverified",
    signals: str | list[str] = "",
    risk_score: int = 0,
    risk_level: str = "SAFE",
    agreement: str = "",
) -> int:
    """Saves a single spoken/analyzed line into `call_lines` and returns its row ID."""
    conn = _get_conn()
    signals_str = ", ".join(signals) if isinstance(signals, list) else str(signals)
    clean_agreement = agreement.strip()
    is_agreement = 1 if clean_agreement else 0

    cursor = conn.execute(
        """
        INSERT INTO call_lines (
            time_said, raw_text, translated_text, org_name,
            signals, risk_score, risk_level, is_agreement, agreement
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            _utc_now(),
            raw_text.strip(),
            translated_text.strip(),
            org_name.strip() or "General / Unverified",
            signals_str,
            int(risk_score),
            risk_level.strip().upper(),
            is_agreement,
            clean_agreement,
        ),
    )
    conn.commit()
    return int(cursor.lastrowid)


def save_alert(alert_type: str, message: str) -> int:
    """Saves a live popup/safety alert into `call_alerts` and returns its row ID."""
    conn = _get_conn()
    cursor = conn.execute(
        """
        INSERT INTO call_alerts (time_created, alert_type, message)
        VALUES (?, ?, ?)
        """,
        (_utc_now(), alert_type.strip().upper(), message.strip()),
    )
    conn.commit()
    return int(cursor.lastrowid)


def get_call_summary() -> dict[str, Any]:
    """Returns a structured summary of all recorded lines, agreements, and alerts."""
    conn = _get_conn()
    lines = [dict(row) for row in conn.execute("SELECT * FROM call_lines ORDER BY id ASC").fetchall()]
    alerts = [dict(row) for row in conn.execute("SELECT * FROM call_alerts ORDER BY id ASC").fetchall()]

    max_risk_score = max((line["risk_score"] for line in lines), default=0)
    high_risk_lines = [line for line in lines if line["risk_level"] == "HIGH_RISK"]
    agreements = [line["agreement"] for line in lines if line["is_agreement"] == 1]

    return {
        "total_lines": len(lines),
        "max_risk_score": max_risk_score,
        "high_risk_count": len(high_risk_lines),
        "agreements": agreements,
        "alerts": alerts,
        "lines": lines,
    }


def end_call() -> None:
    """Closes the in-memory SQLite connection and wipes all call data from RAM."""
    global _conn
    if _conn is not None:
        _conn.close()
        _conn = None


if __name__ == "__main__":
    start_call()

    save_line(
        raw_text="SBI se bol raha hoon, account block hoga, OTP bata",
        translated_text="I am speaking from SBI, your account will be blocked, tell the OTP",
        org_name="SBI",
        signals=["credential_theft:otp", "coercion_threat:account block"],
        risk_score=92,
        risk_level="HIGH_RISK",
    )
    save_alert(
        alert_type="HIGH_RISK",
        message="Potential SBI imposter requesting OTP / threatening account block.",
    )

    save_line(
        raw_text="Theek hai bhej dunga, I agree to pay 5000",
        translated_text="Okay I will send it, I agree to pay 5000",
        risk_score=45,
        risk_level="CAUTION",
        agreement="I agree to pay 5000",
    )
    save_alert(
        alert_type="AGREEMENT",
        message="Verbal payment commitment detected: 'I agree to pay 5000'",
    )

    print("CALL SUMMARY:")
    print(get_call_summary())

    end_call()
    print("Call ended and RAM wiped.")