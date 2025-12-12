from flask import Flask, request, jsonify, render_template_string
import mlflow.pyfunc
import pandas as pd

MODEL_NAME = "BestRFModel"
MODEL_VERSION = "1"
MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_VERSION}"

model = mlflow.pyfunc.load_model(MODEL_URI)

app = Flask(__name__)

HTML = """
<h2>MLOps Demo — Predict</h2>
<p>Nhập 20 features, cách nhau bằng dấu phẩy:</p>
<form action="/predict" method="post">
<textarea name="features" rows="4" cols="60">0.1,0.2,1.5,...</textarea><br><br>
<button type="submit">Predict</button>
</form>
"""

@app.route("/")
def home():
    return HTML

@app.route("/predict", methods=["POST"])
def predict():
    raws = request.form["features"]
    try:
        values = [float(v.strip()) for v in raws.split(",")]
    except:
        return "Input không hợp lệ, phải là số cách nhau bằng dấu phẩy."

    df = pd.DataFrame([values])
    pred = model.predict(df)
    return jsonify({"prediction": int(pred[0])})

if __name__ == "__main__":
    # Ép chạy trên port 5050 — luôn trống!
    app.run(host="0.0.0.0", port=5050)
