from analyzer import analyze_line
from db import end_call, get_call_summary, save_alert, save_line, start_call

def run_demo():
    start_call()

    sample_lines = [
        "SBI se bol raha hoon, account block hoga, OTP bata",
        "Theek hai bhej dunga, I agree to pay 5000",
    ]

    for line in sample_lines:
        result = analyze_line(line)
        save_line(
            raw_text=line,
            translated_text=result["translated_text"],
            org_name=result["org_name"],
            signals=result["signals"],
            risk_score=result["risk_score"],
            risk_level=result["risk_level"],
            agreement=result["agreement"],
        )

        if result["risk_level"] == "HIGH_RISK":
            save_alert("HIGH_RISK", f"High risk from {result['org_name']}: {line}")

        if result["agreement"]:
            save_alert("AGREEMENT", f"Verbal commitment detected: '{result['agreement']}'")

    print("CALL SUMMARY:")
    print(get_call_summary())
    end_call()

if __name__ == "__main__":
    run_demo()