from flask import Flask, request, jsonify, render_template
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

# Initialize Flask app
app = Flask(__name__)

# Load your trained model
MODEL_PATH = 'D:\MiniProject\my_model.h5'  # Update this path
model = tf.keras.models.load_model(MODEL_PATH)

# Define class labels
CLASS_LABELS = {
    0: 'Healthy',
    1: 'Brown Spot',
    2: 'Leaf Blast',
}

# Preprocess the uploaded image
def preprocess_image(image_path, target_size):
    img = load_img(image_path, target_size=target_size)
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # Normalize
    return img_array

# Define prediction route
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    # Save the uploaded file
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    file_path = os.path.join("uploads", file.filename)
    file.save(file_path)

    try:
        # Preprocess the image
        target_size = model.input_shape[1:3]
        preprocessed_image = preprocess_image(file_path, target_size)

        # Predict using the model
        predictions = model.predict(preprocessed_image)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])

        # Get the class label
        disease_label = CLASS_LABELS.get(predicted_class, "Unknown")
        os.remove(file_path)  # Clean up the uploaded file

        # Return result
        return jsonify({
            "disease": disease_label,
            "confidence": f"{confidence * 100:.2f}%"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Render the HTML file
@app.route('/')
def index():
    return render_template('index.html')

# Run the app
if __name__ == '__main__':
    os.makedirs("uploads", exist_ok=True)
    app.run(debug=True)
