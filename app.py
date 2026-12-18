from flask import Flask, request, render_template
from predict_fast import predict

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    if request.method == "POST":
        text = request.form["text"]
        intent = predict(text)
        result = f"Intent: {intent}"
    return render_template("index.html", result=result)

app.run(debug=True)