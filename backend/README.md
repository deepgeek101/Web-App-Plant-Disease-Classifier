# Plant Disease Classifier - Backend

FastAPI backend for the Plant Disease Classifier application.

## Features

- 🚀 Fast inference using pre-trained Keras model
- 🖼️ Image preprocessing with Pillow
- 📊 Returns top predictions with confidence scores
- 🔒 CORS enabled for frontend integration
- 📝 Comprehensive logging

## Setup

### 1. Create Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 3. Add Your Model

Place your `plant_model.h5` file in the `backend` directory.

### 4. Run the Server

```powershell
uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`

## API Endpoints

### `GET /`
Root endpoint with API information

### `GET /health`
Health check endpoint

### `POST /predict`
Upload an image for disease prediction

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: file (image file)

**Response:**
```json
{
  "success": true,
  "prediction": {
    "disease": "Tomato___Late_blight",
    "confidence": 0.95
  },
  "top_predictions": [
    {
      "disease": "Tomato___Late_blight",
      "confidence": 0.95
    },
    {
      "disease": "Tomato___Early_blight",
      "confidence": 0.03
    },
    {
      "disease": "Tomato___Septoria_leaf_spot",
      "confidence": 0.01
    }
  ]
}
```

### `GET /classes`
Get all disease classes the model can predict

## Interactive API Documentation

Once the server is running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Model Requirements

- Input shape: 224×224×3 (RGB image)
- Output: Softmax probabilities for each class
- Format: Keras .h5 file

## Configuration

Update the `CLASS_NAMES` list in `main.py` to match your model's classes if different from the default PlantVillage dataset classes.
