# Crop Disease Prediction System

An end-to-end AI-powered web application that allows farmers and agronomists to upload a photo of a crop leaf and receive an instant disease diagnosis, confidence score, and recommended treatment steps.

## System Architecture

This project is divided into a React frontend and a FastAPI backend powered by ONNX Runtime for high-performance, CPU-friendly inference.

1.  **Frontend**: React (Vite) SPA that handles image uploads and displays results.
2.  **Backend**: FastAPI server that preprocesses images and runs inference using ONNX Runtime.
3.  **Model**: EfficientNet-B0 trained on the PlantVillage dataset (38 classes).

## Setup & Installation

### Option 1: Docker Compose (Recommended)

The easiest way to run the entire system is using Docker Compose. This will build both the frontend and backend containers and wire them together.

```bash
cd docker
docker-compose up --build
```
- Frontend will be available at: `http://localhost:8080`
- Backend API will be available at: `http://localhost:8000`

### Option 2: Local Development

If you prefer to run the services locally without Docker:

**1. Start the Backend API**
```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

**2. Start the Frontend**
```bash
# In a new terminal
npm install
npm run dev
```
The frontend will be available at `http://localhost:5173`.

## Model Training

If you want to retrain the model from scratch on your own GPU:

**1. Download the Dataset**
Ensure you have your `kaggle.json` credentials configured.
```bash
cd training
python download_dataset.py
```

**2. Train the Model**
The training script uses a two-phase transfer learning approach (freezing the backbone for 5 epochs, then fine-tuning the whole network).
```bash
python train.py
```
*Note: Depending on your GPU, training on all 54,000 images takes approximately 1-2 hours.*

**3. Evaluate & Export**
Once training is complete, generate the confusion matrix and export the PyTorch model to ONNX for production serving.
```bash
python evaluate.py
python export_onnx.py
```

## Disease Knowledge Base

The system currently supports 38 crop/disease combinations. The exact treatment and symptom recommendations are stored in `backend/disease_info.json`. You can edit this file to update the agricultural advice without needing to retrain the model.
