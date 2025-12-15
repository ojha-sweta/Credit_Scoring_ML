from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    age = income = loan = None

    if request.method == "POST":
        age = int(request.form["age"])
        income = float(request.form["income"])
        loan = float(request.form["loan"])

        input_data = np.array([[age, income, loan]])

        proba = model.predict_proba(input_data)[0][1]

        if proba > 0.7:
            result = f"❌ High Risk ({proba*100:.2f}% chance of default)"
        elif proba > 0.4:
            result = f"⚠️ Medium Risk ({proba*100:.2f}% chance of default)"
        else:
            result = f"✅ Low Risk ({proba*100:.2f}% chance of default)"

    return render_template(
        "index.html",
        result=result,
        age=age,
        income=income,
        loan=loan
    )

if __name__ == "__main__":
    app.run(debug=True)
