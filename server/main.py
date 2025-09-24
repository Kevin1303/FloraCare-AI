from flask import Flask, request, jsonify
import tensorflow as tf
from tensorflow.keras.models import load_model  # type: ignore
from flask_cors import CORS
import numpy as np
from PIL import Image
import io

app = Flask(__name__)
CORS(app)

floracare_model = load_model('FloraCareFinal.keras')

disease_classes = [
    'Pepper Bell Bacterial Spot', 'Pepper Bell Healthy', 'Potato Early Blight', 'Potato Late Blight', 'Potato Healthy',
    'Tomato Bacterial Spot', 'Tomato Early Blight', 'Tomato Late Blight', 'Tomato Leaf Mold', 'Tomato Septoria Leaf Spot',
    'Tomato Spider Mites', 'Tomato Target Spot', 'Tomato Yellow Leaf Curl Virus', 'Tomato Mosaic Virus', 'Tomato Healthy'
]

@app.route('/')
def home():
    return "Welcome to FloraCare!"

@app.route('/process-image', methods=['POST'])
def process_image():
    try:
        file = request.files['file']
        image = Image.open(io.BytesIO(file.read()))  
        image = image.resize((250, 250)) 
        image = np.array(image) / 255.0  
        image = image.reshape(1, 250, 250, 3)  

        prediction = floracare_model.predict(image)
        predicted_class_index = np.argmax(prediction, axis=1)[0]
        predicted_disease = disease_classes[predicted_class_index]
    
        return jsonify({'prediction': predicted_disease})
    
    except Exception as e:
        print(f"Error occurred: {e}") 
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
