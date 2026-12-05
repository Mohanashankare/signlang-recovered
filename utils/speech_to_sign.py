import os, re

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIGN_DIR = os.path.join(BASE_DIR, "static", "sign_videos")

# Add phrases here when you have phrase-level videos.
PHRASE_ALIASES = {
    "hi": "hello",
    "hii": "hello",
    "hey": "hello",
    "thanks": "thank",
    "thank you": "thank_you",
    "good morning": "good_morning",
    "good night": "good_night",
}

def normalize(text):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text)

def video_for(name):
    path = os.path.join(SIGN_DIR, f"{name}.mp4")
    if os.path.isfile(path):
        return f"/static/sign_videos/{name}.mp4"
    return None

def text_to_sign_assets(text):
    text = normalize(text)
    videos, missing = [], []

    # Prefer a complete phrase video when available.
    phrase_key = PHRASE_ALIASES.get(text, text)
    phrase_video = video_for(phrase_key.replace(" ", "_"))
    if phrase_video:
        videos.append({"word": text, "url": phrase_video})
        return {
            "videos": videos,
            "missing_words": [],
            "message": "Complete phrase video found."
        }

    # Otherwise use individual word videos.
    for raw_word in text.split():
        word = PHRASE_ALIASES.get(raw_word, raw_word)
        url = video_for(word.replace(" ", "_"))
        if url:
            videos.append({"word": raw_word, "url": url})
        else:
            missing.append(raw_word)

    message = "Videos prepared."
    if missing:
        message = "Some words do not have sign videos yet. Add them to static/sign_videos/."
    return {"videos": videos, "missing_words": missing, "message": message}
