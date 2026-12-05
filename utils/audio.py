"""
audio.py
--------
Converts recognized sign-language text into speech audio (MP3), preferring
gTTS (requires internet) and falling back to the fully offline pyttsx3
engine if gTTS fails (no network, quota, etc).
"""

import os
import uuid

AUDIO_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static", "audio"
)
os.makedirs(AUDIO_DIR, exist_ok=True)


def _generate_with_gtts(text: str, filepath: str) -> bool:
    try:
        from gtts import gTTS
        tts = gTTS(text=text, lang="en")
        tts.save(filepath)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[audio] gTTS failed ({exc}); falling back to pyttsx3.")
        return False


def _generate_with_pyttsx3(text: str, filepath: str) -> bool:
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.save_to_file(text, filepath)
        engine.runAndWait()
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[audio] pyttsx3 failed ({exc}).")
        return False


def text_to_speech(text: str) -> str:
    """
    Generate speech audio for `text` and return the *relative* static path
    (e.g. 'audio/xyz.mp3') that the frontend can use to play/download it.
    Raises RuntimeError if both engines fail.
    """
    filename = f"{uuid.uuid4().hex}.mp3"
    filepath = os.path.join(AUDIO_DIR, filename)

    ok = _generate_with_gtts(text, filepath)
    if not ok:
        ok = _generate_with_pyttsx3(text, filepath)

    if not ok or not os.path.exists(filepath):
        raise RuntimeError("Both gTTS and pyttsx3 failed to generate audio.")

    return f"audio/{filename}"
