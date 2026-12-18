from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# ✅ LOAD MODEL + TOKENIZER (GLOBAL)
tokenizer = AutoTokenizer.from_pretrained("model")
model = AutoModelForSequenceClassification.from_pretrained("model")

def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)

    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    confidence, pred = torch.max(probs, dim=1)

    print("DEBUG →", model.config.id2label[pred.item()], confidence.item())

    if confidence.item() < 0.25:
        return "UNKNOWN"

    return model.config.id2label[pred.item()]


# ✅ OPTIONAL: test mode
if __name__ == "__main__":
    while True:
        text = input("Enter command: ")

        if text.lower() in ["exit", "quit"]:
            break

        print("Intent:", predict(text))