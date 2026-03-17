from flask import Flask, render_template, request, send_from_directory
from tensorflow.keras.models import load_model
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

    # Initialize Flask app
app = Flask(__name__)

    # Load the trained model
model = load_model('models/model.h5')

    # Class labels, symptoms, and precautions
class_labels = ['pituitary', 'glioma', 'notumor', 'meningioma']

symptoms = {
        'pituitary': [
            "Headaches and vision problems.",
            "Hormonal imbalances and fatigue.",
            "Unexplained weight gain or loss."
        ],
        'glioma': [
            "Seizures and persistent headaches.",
            "Cognitive and memory issues.",
            "Weakness in limbs or loss of coordination."
        ],
        'meningioma': [
            "Changes in vision or hearing.",
            "Frequent headaches or nausea.",
            "Difficulty in concentrating or speaking."
        ],
        'notumor': []  # No symptoms for this category
    }

precautions = {
        'pituitary': [
            "Regular MRI scans to monitor tumor growth.",
            "Medications to control hormone levels.",
            "Surgery or radiation therapy if needed."
        ],
        'glioma': [
            "Follow a healthy diet and exercise regularly.",
            "Radiation and chemotherapy if recommended.",
            "Regular check-ups with a neurologist."
        ],
        'meningioma': [
            "Monitor tumor size with periodic imaging.",
            "Avoid radiation exposure where possible.",
            "Surgery may be needed for large tumors."
        ],
        'notumor': []  # No precautions needed
    }

    # Define the uploads folder
UPLOAD_FOLDER = './uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

    # Helper function to predict tumor type
def predict_tumor(image_path):
        IMAGE_SIZE = 128
        img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
        img_array = img_to_array(img) / 255.0  # Normalize pixel values
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

        predictions = model.predict(img_array)
        predicted_class_index = np.argmax(predictions, axis=1)[0]
        confidence_score = np.max(predictions, axis=1)[0]

        tumor_type = class_labels[predicted_class_index]
        return tumor_type, confidence_score, symptoms[tumor_type], precautions[tumor_type]

    # Route for the main page (index.html)
@app.route('/', methods=['GET', 'POST'])
def index():
        if request.method == 'POST':
            # Handle file upload
            file = request.files['file']
            if file:
                # Save the file
                file_location = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
                file.save(file_location)

                # Predict the tumor
                tumor_type, confidence, symptoms_list, precaution_list = predict_tumor(file_location)

                return render_template('index.html', 
                                    tumor_type=tumor_type, 
                                    confidence=f"{confidence*100:.2f}%", 
                                    file_path=f'/uploads/{file.filename}', 
                                    symptoms_list=symptoms_list,  # Updated variable name to match HTML
                                    precaution_list=precaution_list)

        return render_template('index.html', tumor_type=None)

    # Route to serve uploaded files
@app.route('/uploads/<filename>')
def get_uploaded_file(filename):
        return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
        app.run(debug=True)