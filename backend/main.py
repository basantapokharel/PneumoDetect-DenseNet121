from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import numpy as np
import cv2
import base64
import io
import os
from utils import get_last_conv_layer, generate_gradcam
from fastapi.responses import FileResponse



app = FastAPI(title="Pneumonia Detection API")

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Device Configuration
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Classes
CLASSES = ["NORMAL", "PNEUMONIA"]

# Image Transform
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Load Model
def load_model():
    try:
        # Initialize DenseNet121 architecture
        model = models.densenet121(weights=None)
        num_features = model.classifier.in_features
        model.classifier = torch.nn.Linear(num_features, len(CLASSES))
        
        # Load trained weights
        model_path = "../model/best_model.pth"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
        
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        model.eval()
        print("Model loaded successfully!")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        raise

model = load_model()

@app.get("/")
async def root():
    return {
        "message": "Pneumonia Detection API",
        "status": "running",
        "device": device,
        "endpoints": {
            "predict": "/predict - POST with image file"
        }
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Validate file type
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read and process image
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Save original image for Grad-CAM
        original_img = img.copy()
        
        # Transform image
        img_tensor = test_transform(img)
        
        # Make prediction
        with torch.no_grad():
            output = model(img_tensor.unsqueeze(0).to(device))
            probs = torch.softmax(output, dim=1)
            pred_class_idx = probs.argmax().item()
            confidence = probs[0][pred_class_idx].item()
        
        pred_class = CLASSES[pred_class_idx]
        
        # Generate Grad-CAM
        gradcam_img = generate_gradcam(model, img_tensor, device)
        
        # Convert Grad-CAM to base64
        _, buffer = cv2.imencode('.png', cv2.cvtColor(gradcam_img, cv2.COLOR_RGB2BGR))
        gradcam_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Convert original image to base64
        img_buffer = io.BytesIO()
        original_img.save(img_buffer, format='PNG')
        img_base64 = base64.b64encode(img_buffer.getvalue()).decode('utf-8')
        
        return JSONResponse({
            "prediction": pred_class,
            "confidence": float(confidence),
            "probabilities": {
                "NORMAL": float(probs[0][0].item()),
                "PNEUMONIA": float(probs[0][1].item())
            },
            "gradcam": f"data:image/png;base64,{gradcam_base64}",
            "original_image": f"data:image/png;base64,{img_base64}"
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "device": device,
        "model_loaded": model is not None
    }

@app.get("/favicon.ico")
async def favicon():
    return FileResponse("favicon.ico")
