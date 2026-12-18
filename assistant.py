import speech_recognition as sr
import webbrowser
import pyautogui
import os
from predict_fast import predict

# ---------------- LISTEN ----------------
def listen():
    r = sr.Recognizer()

    with sr.Microphone() as source:
        print("🎤 Listening...")
        try:
            audio = r.listen(source, timeout=5, phrase_time_limit=5)
        except sr.WaitTimeoutError:
            print("⏱️ Timeout")
            return ""
        except KeyboardInterrupt:
            print("\n🛑 Interrupted")
            return "exit"

    try:
        text = r.recognize_google(audio)
        print("You said:", text)
        return text.lower()
    except:
        print("❌ Could not understand")
        return ""
# ---------------- RULE ENGINE ----------------
def rule_based(text):
    text = text.lower()

    # 🔍 Google search
    if "search" in text:
        query = text.replace("search", "").replace("google", "").strip()
        if query:
            return ("SEARCH", query)

    # 🪟 Window control
    if "minimize" in text:
        return ("MINIMIZE_WINDOW", None)

    # 🪟 Window control (FIXED)
    if "minimize" in text or "minimise" in text:
        return ("MINIMIZE_WINDOW", None)
    
    if "maximize" in text or "maximise" in text:
        return ("MAXIMIZE_WINDOW", None)

    if "close" in text and "whatsapp" in text:
        return ("CLOSE_WHATSAPP", None)

    return None

# ---------------- EXECUTION ----------------
def execute(intent, text=None):

    if intent == "OPEN_WHATSAPP":
        os.startfile(r"C:\Program Files\WindowsApps\5319275A.WhatsAppDesktop_2.2611.102.0_x64__cv1g1gvanyjgm\WhatsApp.Root.exe")

    elif intent == "CLOSE_WHATSAPP":
        os.system("taskkill /f /im WhatsApp.Root.exe")

    elif intent == "OPEN_CHROME":
        os.startfile(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

    elif intent == "CLOSE_CHROME":
        os.system("taskkill /im chrome.exe")
    
    elif intent == "OPEN_SETTINGS":
        os.system("start ms-settings:")

    elif intent == "OPEN_YOUTUBE":
        webbrowser.open("https://www.youtube.com")

    elif intent == "MINIMIZE_WINDOW":
        pyautogui.hotkey("win", "down")

    elif intent == "MAXIMIZE_WINDOW":
        pyautogui.hotkey("win", "up")

    elif intent == "OPEN_START_MENU":
        pyautogui.press("win")

    elif intent == "CLOSE_START_MENU":
        pyautogui.press("esc")

    elif intent == "PLAY_MUSIC":
        print("🎵 Playing music")

    elif intent == "STOP_MUSIC":
        print("⏹️ Stopping music")

    elif intent == "SEARCH":
        webbrowser.open(f"https://www.google.com/search?q={text}")

    else:
        print("❌ Unknown command")

# ---------------- MAIN LOOP ----------------
while True:
    text = listen()

    if text in ["exit", "quit", "stop"]:
        print("👋 Exiting...")
        break

    if not text:
        continue

    rule = rule_based(text)

    if rule:
        intent, query = rule
        print("Intent:", intent)
        execute(intent, query)
    else:
        intent = predict(text)
        print("Intent:", intent)
        execute(intent)