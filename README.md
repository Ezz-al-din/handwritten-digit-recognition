# 🖊️ Handwritten Digit Recognition API

A **production-ready FastAPI backend** that uses a **Convolutional Neural Network (CNN)** trained on the **MNIST dataset** to recognize handwritten digits (`0-9`) from uploaded images.

---

## ✨ Features

* 🔍 **CNN Model** – 2-block ConvNet with BatchNorm & Dropout (~99% MNIST accuracy)
* 🌐 **RESTful API** – File upload & Base64 canvas support
* 📊 **Swagger UI** – Auto-generated interactive API docs at `/docs`
* 🔒 **CORS Ready** – Configured for seamless frontend integration
* ⚡ **Fast & Lightweight** – Uvicorn ASGI server with optimized inference pipeline

---

## 📁 Project Structure

```
digit-recognition-api/
│
├── main.py                  # FastAPI application & endpoints
├── model.py                 # CNN architecture definition & loader
├── train.py                 # MNIST training script
├── requirements.txt         # Python dependencies
├── models/                  # Directory for saved model (auto-created)
│   └── digit_cnn_model.h5
└── README.md
```

---

## 🛠️ Prerequisites

* Python **3.9+**
* `pip` package manager
* ~500MB free disk space (for TensorFlow & model weights)

---

## 🚀 Quick Start

### 1️⃣ Clone & Setup

```bash
git clone <your-repo-url>
cd digit-recognition-api

python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 📦 requirements.txt

```
fastapi>=0.104.0
uvicorn>=0.24.0
tensorflow>=2.15.0
pillow>=10.0.0
numpy>=1.24.0
pydantic>=2.0.0
```

### 3️⃣ Train the Model

```bash
python train.py
```

✅ This will:

* Download the MNIST dataset
* Train the CNN model
* Save the model to `models/digit_cnn_model.h5`

### 4️⃣ Run the API Server

```bash
python main.py
```

🌐 Server: http://localhost:8000
📖 Swagger Docs: http://localhost:8000/docs

---

## 🔌 API Endpoints

| Method | Endpoint          | Description                        |
| ------ | ----------------- | ---------------------------------- |
| GET    | `/`               | Welcome message                    |
| GET    | `/health`         | Check API & model status           |
| GET    | `/classes`        | List supported digit classes (0–9) |
| POST   | `/predict`        | Upload image file (PNG/JPG/JPEG)   |
| POST   | `/predict/base64` | Send base64-encoded image          |

---

## 🧪 Example API Usage

### Predict Digit (Image Upload)

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@digit.png"
```

### Response

```json
{
  "predicted_digit": 7,
  "confidence": 0.98
}
```

### Predict Digit (Base64)

```bash
curl -X POST "http://localhost:8000/predict/base64" \
     -H "Content-Type: application/json" \
     -d '{
           "image_base64": "base64_encoded_string"
         }'
```

---

## 🧠 Model Architecture

* 2 Convolutional Blocks
* Batch Normalization
* MaxPooling
* Dropout
* Dense Layers
* Softmax Output (10 classes)

**Dataset:** MNIST
**Accuracy:** ~99%

---

## 🔒 CORS Configuration

CORS is enabled to allow frontend apps (React, Vue, Angular, etc.) to connect.

Example in `main.py`:

```python
origins = ["*"]
```

---

## 📌 Future Improvements

* 🧠 Model optimization (ONNX / TensorRT)
* ☁️ Docker deployment
* 📊 Logging & monitoring
* 🔐 Authentication

--


