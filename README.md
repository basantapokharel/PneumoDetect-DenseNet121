# PneumoDetect-DenseNet121

**PneumoDetect-DenseNet121** is a deep learning-based application for **pneumonia detection** from chest X-ray images. The system uses a **DenseNet-121** model trained on labeled X-ray datasets to classify images as **NORMAL** or **PNEUMONIA**. It also provides **Grad-CAM visualizations** to highlight regions in the lung images that contributed to the prediction.

---
## 🔹 Model Overview
- **Architecture:** DenseNet-121 (modified for binary classification)  
- **Input size:** 224 × 224 RGB images  
- **Output classes:** 
  - `NORMAL`  
  - `PNEUMONIA`

### **Training Parameters**
- **Loss Function:** Weighted CrossEntropyLoss  
- **Optimizer:** Adam, learning rate = 0.0005  
- **Learning Rate Scheduler:** ReduceLROnPlateau (monitors recall)  
- **Batch size:** 16
- **Epochs:** Up to 25 (with early stopping on recall)  
- **Early Stopping:** Triggered if recall does not improve for 5 consecutive epochs  

### **Evaluation Metrics**

During training, the model tracks:
- Accuracy (train/test)  
- **Recall (Sensitivity)** – crucial for medical detection  
- Precision  
- F1-score  

### **Model Checkpoint**

- The **best model** is saved as `best_model.pth` based on **highest recall**.  

---

## 🔹 Grad-CAM

- Grad-CAM heatmaps highlight **lung regions** that influenced the prediction.  
- Helps medical professionals visualize **areas of interest** in chest X-rays.  

---

## 🔹 Output Example

For an uploaded X-ray image, the API returns:

```json
{
  "prediction": "PNEUMONIA",
  "confidence": 0.95,
  "probabilities": {
    "NORMAL": 0.05,
    "PNEUMONIA": 0.95
  },
  "gradcam": "data:image/png;base64,...",
  "original_image": "data:image/png;base64,..."
}
```

---

## 🔹 Weights & Training Logs

- Training was logged using Weights & Biases (WandB)
under project: pneumonia-densenet-ultimate
https://wandb.ai/pokharelbasanta38-khwopa-college-of-engineering/pneumonia-densenet-ultimate

## 🔹 Training result

- Train Acc=0.9364, Test Acc=0.9071, Recall=0.9564, F1=0.9279
🔥 Best model updated based on recall in epoch 6. Recall decreased upto epoch 11 so early stopping was triggered.


## 🔹 Installation & Setup

1. **Clone the repository**
```bash
git clone https://github.com/basantapokharel/PneumoDetect-DenseNet121.git
cd PneumoDetect-DenseNet121

2. **Set up Python environment**
python -m venv pneumodetect-densenet121
# Windows
pneumodetect-densenet121\Scripts\activate
# Linux/Mac
source pneumodetect-densenet121/bin/activate

3. **Install dependencies**
pip install -r requirements.txt

4. **Run backend server**
cd backend
python run.py
API will be available at: http://localhost:8000

5. **Run frontend**
Open your HTML file (e.g., index.html) in a browser (you can use Live Server in VSCode).