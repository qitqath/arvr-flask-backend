from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = Flask(__name__)

# === Load Models ===
print("🔹 Loading models...")
gender_interpreter = tf.lite.Interpreter(model_path="models/model_lite_gender_q.tflite")
emotion_interpreter = tf.lite.Interpreter(model_path="models/model_emo2.tflite")

gender_interpreter.allocate_tensors()
emotion_interpreter.allocate_tensors()

print("Models loaded successfully!")

# === Get Input/Output Details ===
gender_input = gender_interpreter.get_input_details()[0]
gender_output = gender_interpreter.get_output_details()[0]
emotion_input = emotion_interpreter.get_input_details()[0]
emotion_output = emotion_interpreter.get_output_details()[0]

GENDER_LABELS = ["Male", "Female"]
EMOTION_LABELS = ["Happy", "Sad", "Surprised", "Fearful", "Angry", "Disgusted", "Neutral"]

def preprocess_image(image_bytes, size):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize(size)
    arr = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

@app.route("/")
def home():
    return jsonify({"message": "🎉 AR/VR Flask Backend is Running!"})

@app.route("/predict/gender", methods=["POST"])
def predict_gender():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image = request.files["image"].read()
    input_data = preprocess_image(image, (128, 128))

    gender_interpreter.set_tensor(gender_input["index"], input_data)
    gender_interpreter.invoke()
    output = gender_interpreter.get_tensor(gender_output["index"])[0]

    idx = int(np.argmax(output))
    confidence = float(output[idx])

    return jsonify({
        "model": "model_lite_gender_q.tflite",
        "gender": GENDER_LABELS[idx],
        "confidence": round(confidence, 4)
    })

@app.route("/predict/emotion", methods=["POST"])
def predict_emotion():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image = request.files["image"].read()
    input_data = preprocess_image(image, (224, 224))

    emotion_interpreter.set_tensor(emotion_input["index"], input_data)
    emotion_interpreter.invoke()
    output = emotion_interpreter.get_tensor(emotion_output["index"])[0]

    idx = int(np.argmax(output))
    confidence = float(output[idx])

    return jsonify({
        "model": "model_emo2.tflite",
        "emotion": EMOTION_LABELS[idx],
        "confidence": round(confidence, 4)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
