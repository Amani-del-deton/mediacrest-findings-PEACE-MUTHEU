from flask import Flask, render_template, request, jsonify
from model import predict_risk

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    probability, factors = predict_risk(data)

    return jsonify({
        "probability": probability,
        "factors": factors
    })

if __name__ == "__main__":
    app.run(debug=True)