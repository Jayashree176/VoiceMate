from pathlib import Path

import joblib

MODEL_DIR = Path(__file__).resolve().parent

# -------------------------------
# Load models
# -------------------------------
intent_model = joblib.load(MODEL_DIR / "intent_model.pkl")
target_model = joblib.load(MODEL_DIR / "target_model.pkl")
vectorizer = joblib.load(MODEL_DIR / "vectorizer.pkl")

# -------------------------------
# Rule-based (UPDATED FORMAT)
# -------------------------------
def rule_based(text):
    text = text.lower()

    if "open" in text and "chrome" in text:
        return "OPEN", "CHROME"

    if "open" in text and ("whatsapp" in text or "whats app" in text):
        return "OPEN", "WHATSAPP"

    if "open" in text and "youtube" in text:
        return "OPEN", "YOUTUBE"

    if "open" in text and ("contact" in text or "phonebook" in text):
        return "OPEN", "CONTACTS"

    if "open" in text and "settings" in text:
        return "OPEN", "SETTINGS"

    if "close" in text and "chrome" in text:
        return "CLOSE", "CHROME"

    if "play" in text and "music" in text:
        return "PLAY", "MUSIC"

    if "stop" in text and "music" in text:
        return "STOP", "MUSIC"

    return None

# -------------------------------
# Prediction
# -------------------------------
def predict(text):
    text = text.lower().strip()

    # Rule-based first
    rule = rule_based(text)
    if rule:
        intent, target = rule
        return f"{intent}_{target}"

    # ML fallback
    X = vectorizer.transform([text])

    intent = intent_model.predict(X)[0]
    target = target_model.predict(X)[0]

    return f"{intent}_{target}"
