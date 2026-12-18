import cv2
import base64
import os
import pyttsx3
import speech_recognition as sr
from google.genai import Client, types

# 🔊 TTS
engine = pyttsx3.init()

# 🎤 Speech recognizer
recognizer = sr.Recognizer()

# 🔑 API key
api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise Exception("Set GEMINI_API_KEY or GOOGLE_API_KEY")

client = Client(api_key=api_key)

# 📷 Capture image
def capture_image():
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    if ret:
        cv2.imwrite("frame.jpg", frame)
    cap.release()
    return "frame.jpg"

# 🔄 Encode image
def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

# 🧠 Gemini description

def describe_image(image_path, retries=5):
    image_b64 = encode_image(image_path)

    part = types.Part.from_bytes(
        data=base64.b64decode(image_b64),
        mime_type="image/jpeg"
    )

    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=["Describe this scene clearly.", part]
            )

            if response.candidates:
                return response.candidates[0].content.parts[0].text

            return "No description returned."

        except Exception as e:
            print(f"⚠️ Attempt {attempt+1} failed:", e)

            # exponential backoff
            time.sleep(2 ** attempt)

    return "❌ Failed after multiple retries. Try again later."

# 🎤 Listen for user command
def listen_command():
    with sr.Microphone() as source:
        print("\n🎤 Listening...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

    try:
        command = recognizer.recognize_google(audio).lower()
        print("🗣 You said:", command)
        return command
    except:
        return ""

# 🔁 Main loop (EVENT BASED)
print("VoiceMate Ready... Say 'describe scene' to capture image.\n")

while True:
    command = listen_command()

    if "describe" in command or "what do you see" in command:
        print("📸 Capturing image...")
        img_path = capture_image()

        print("🧠 Analyzing...")
        description = describe_image(img_path)

        print("📌", description)

        engine.say(description)
        engine.runAndWait()

    elif "exit" in command or "stop" in command:
        print("Stopping assistant...")
        break