import tkinter as tk
from assistant import listen, execute, rule_based
from predict_fast import predict

def run_assistant():
    text = listen()

    if not text:
        output_label.config(text="❌ Could not understand")
        return

    user_text.set(f"You said: {text}")

    rule = rule_based(text)

    if rule:
        intent, query = rule
    else:
        intent = predict(text)
        query = None

    intent_text.set(f"Intent: {intent}")
    execute(intent, query)


# GUI Setup
root = tk.Tk()
root.title("Voice Assistant")
root.geometry("400x300")

title = tk.Label(root, text="🎤 Voice Assistant", font=("Arial", 16))
title.pack(pady=10)

user_text = tk.StringVar()
intent_text = tk.StringVar()

user_label = tk.Label(root, textvariable=user_text, wraplength=350)
user_label.pack(pady=10)

intent_label = tk.Label(root, textvariable=intent_text, fg="blue")
intent_label.pack(pady=10)

listen_button = tk.Button(root, text="🎙️ Start Listening", command=run_assistant)
listen_button.pack(pady=20)

output_label = tk.Label(root, text="")
output_label.pack()

root.mainloop()