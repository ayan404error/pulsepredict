from flask import Flask, request, render_template, send_file
import joblib
from reportlab.platypus import SimpleDocTemplate, Paragraph

app = Flask(__name__)

model = joblib.load("models/diabetes.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    f = request.form

    features = [
        float(f["glucose"]),
        float(f["bp"]),
        float(f["skin"]),
        float(f["insulin"]),
        float(f["bmi"]),
        float(f["dpf"]),
        float(f["age"])
    ]

    risk = model.predict_proba([features])[0][1] * 100
    return render_template("index.html", result=round(risk,2))

@app.route("/report", methods=["POST"])
def report():
    result = request.form["result"]

    doc = SimpleDocTemplate("report.pdf")
    content = [Paragraph(f"Diabetes Risk: {result}%", None)]
    doc.build(content)

    return send_file("report.pdf", as_attachment=True)

if __name__ == "__main__":
    app.run()
