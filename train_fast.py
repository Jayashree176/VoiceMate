import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("data/dataset.csv")
df = df.dropna(subset=["text", "intent", "target"])

X = df["text"].str.lower().str.strip()
y_intent = df["intent"]
y_target = df["target"]

print(f"📊 Total samples: {len(df)}")
print("Intent classes:", y_intent.nunique())
print("Target classes:", y_target.nunique())

# -------------------------------
# 2. Train-Test Split (IMPORTANT FIX)
# -------------------------------
X_train, X_test, y_intent_train, y_intent_test, y_target_train, y_target_test = train_test_split(
    X, y_intent, y_target,
    test_size=0.3,
    random_state=42,
    stratify=y_intent   # better balance
)

# -------------------------------
# 3. Vectorization
# -------------------------------
vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    max_features=5000
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -------------------------------
# 4. Train Models
# -------------------------------
intent_model = LinearSVC()
target_model = LinearSVC()

intent_model.fit(X_train_vec, y_intent_train)
target_model.fit(X_train_vec, y_target_train)

# -------------------------------
# 5. Evaluation
# -------------------------------
intent_pred = intent_model.predict(X_test_vec)
target_pred = target_model.predict(X_test_vec)

intent_acc = accuracy_score(y_intent_test, intent_pred)
target_acc = accuracy_score(y_target_test, target_pred)

print("\n🎯 Intent Accuracy :", round(intent_acc, 4))
print("🎯 Target Accuracy :", round(target_acc, 4))

# Combined accuracy
combined_pred = [f"{i}_{t}" for i, t in zip(intent_pred, target_pred)]
combined_true = [f"{i}_{t}" for i, t in zip(y_intent_test, y_target_test)]

combined_acc = sum(p == t for p, t in zip(combined_pred, combined_true)) / len(combined_pred)

print("🚀 Final Combined Accuracy:", round(combined_acc, 4))

# -------------------------------
# 6. Save Models
# -------------------------------
joblib.dump(intent_model, "intent_model.pkl")
joblib.dump(target_model, "target_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\n💾 Models + vectorizer saved successfully!")