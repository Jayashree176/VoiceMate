import speech_recognition as sr
import pyttsx3
from groq import Groq
import time

time.sleep(0.3)
# 🔑 Setup Groq
client = Groq(api_key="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")

# 🔊 Setup Text-to-Speech
engine = pyttsx3.init()


def speak(text):
    print("AI:", text)

    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 160)
        engine.setProperty('volume', 1.0)

        engine.say(text)
        engine.runAndWait()
        engine.stop()

        time.sleep(0.3)

    except Exception as e:
        print("Speech Error:", e)
        
# 🎤 Speech to Text
def listen():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("\nListening...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

    try:
        text = recognizer.recognize_google(audio)
        print("You:", text)
        return text
    except Exception as e:
        print("Error:", e)
        return None

# 🧠 AI Response (Groq)
def get_ai_response(user_text):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",   # ✅ latest working model
        messages=[
            {"role": "system", "content": "You are a helpful voice assistant."},
            {"role": "user", "content": user_text}
        ]
    )
    return response.choices[0].message.content

# 🔁 Main Loop
print("🎤 Voice Assistant Started (Say 'exit' to stop)")

while True:
    user_input = listen()

    if user_input:
        if "exit" in user_input.lower():
            speak("Goodbye!")
            break

        reply = get_ai_response(user_input)
        reply = " " + reply
        speak(reply)