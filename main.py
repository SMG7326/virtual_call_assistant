from analyzer import analyze_line
from db import end_call, get_call_summary, save_alert, save_line, start_call
from stt import stream_live_transcript


def run_live_call() -> None:
    start_call()
    print("Call started (RAM DB active). Listening live... Press Ctrl+C to end call.\n")

    try:
        for raw_text in stream_live_transcript(device="pulse"):
            result = analyze_line(raw_text)

            save_line(
                raw_text=raw_text,
                translated_text=result["translated_text"],
                org_name=result["org_name"],
                signals=result["signals"],
                risk_score=result["risk_score"],
                risk_level=result["risk_level"],
                agreement=result["agreement"],
            )

            print(f"[RAW]   {raw_text}")
            print(f"[TRANS] {result['translated_text']}")
            print(
                f"[META]  Org: {result['org_name']} | "
                f"Risk: {result['risk_level']} ({result['risk_score']}) | "
                f"Signals: {result['signals']}"
            )

            if result["risk_level"] == "HIGH_RISK":
                alert_msg = f"High risk from {result['org_name']}: {raw_text}"
                save_alert("HIGH_RISK", alert_msg)
                print(f"!!! ALERT [HIGH_RISK]: {alert_msg}")

            if result["agreement"]:
                agr_msg = f"Verbal commitment detected: '{result['agreement']}'"
                save_alert("AGREEMENT", agr_msg)
                print(f"*** ALERT [AGREEMENT]: {agr_msg}")

            print("-" * 60)

    except KeyboardInterrupt:
        print("\nCall ended by user.")
    finally:
        print("\nFINAL CALL SUMMARY:")
        print(get_call_summary())
        end_call()
        print("RAM database wiped.")


if __name__ == "__main__":
    run_live_call()