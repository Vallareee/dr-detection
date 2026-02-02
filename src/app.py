from flask import Flask, request, jsonify
from flask_cors import CORS # type: ignore
from tensorflow.keras.models import load_model # type: ignore
import numpy as np
from PIL import Image
import io

# Class labels (same as your folder names)
class_labels = ["mild", "moderate", "no_DR", "proliferate_DR", "severe"]

# Load trained model
model = load_model("models/dr_model.h5", compile=False)

app = Flask(__name__)
CORS(app)

def preprocess_image(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize((224, 224))
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0)

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    x = preprocess_image(file.read())

    preds = model.predict(x)[0]
    pred_class = int(np.argmax(preds))
    confidence = float(np.max(preds))

    return jsonify({
        "class_index": pred_class,
        "class_label": class_labels[pred_class],
        "confidence": confidence
    })

if __name__ == "__main__":
    app.run(debug=True)
