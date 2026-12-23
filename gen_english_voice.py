import asyncio
import edge_tts

ENGLISH_CLIPS = {
    "clip1_imposter_otp": (
        "Hello, I am calling from SBI security team. "
        "Your account will be blocked today. Please share the OTP immediately."
    ),
    "clip2_commercial_agree": (
        "We have a special credit card plan with zero annual fee. "
        "Yes, I agree to pay five thousand rupees today."
    ),
    "clip3_cross_line_a": "Hello, this is the cyber crime department calling you.",
    "clip4_cross_line_b": "There is a warrant against your parcel.",
    "clip5_cross_line_c": "Send your UPI PIN right now to resolve this.",
}


async def generate_all() -> None:
    for name, sentence in ENGLISH_CLIPS.items():
        filename = f"{name}.mp3"
        # Clear Indian English neural voice
        communicate = edge_tts.Communicate(sentence, "en-IN-PrabhatNeural")
        await communicate.save(filename)
        print(f"Saved {filename}: {sentence}")


if __name__ == "__main__":
    asyncio.run(generate_all())