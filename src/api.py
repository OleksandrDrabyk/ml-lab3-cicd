import json
import os
import time

import torch
import torchaudio
from fastapi import FastAPI, HTTPException, UploadFile

from src.model import CLASSES, AudioCNN

app = FastAPI(title="Audio Classification API", version="1.0.0")

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.pt")
METRICS_PATH = os.getenv("METRICS_PATH", "artifacts/metrics.json")

# Глобальне завантаження моделі та трансформера
model = AudioCNN()
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
model.eval()

transform = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_mels=64)

# Зчитування метрик
metrics_data = {"accuracy": 0.0}
if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, "r") as f:
        metrics_data = json.load(f)

@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.get("/model-info")
async def model_info():
    model_size_kb = os.path.getsize(MODEL_PATH) / 1024 if os.path.exists(MODEL_PATH) else 0
    return {
        "architecture": "AudioCNN",
        "classes": CLASSES,
        "model_size_kb": round(model_size_kb, 2),
        "accuracy": metrics_data.get("accuracy", 0.0),
        "model_version": "1.0.0"
    }

@app.post("/predict")
@app.post("/predict")
def predict_audio(file: UploadFile):
    if not file.filename.endswith((".wav", ".mp3")):
        raise HTTPException(
            status_code=400,
            detail="Invalid file format. Only .wav or .mp3 are supported.",
        )

    start_time = time.perf_counter()
    temp_file = f"/tmp/temp_{file.filename}"

    try:
        with open(temp_file, "wb") as f:
            f.write(file.file.read())
            
        waveform, sample_rate = torchaudio.load(temp_file)
        if sample_rate != 16000:
            waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
            
        spec = transform(waveform)
        spec = spec.unsqueeze(0) 
        
        with torch.no_grad():
            output = model(spec)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            confidence, predicted_idx = torch.max(probabilities, 0)
            
            label = CLASSES[predicted_idx.item()]
            prob_dict = {CLASSES[i]: round(probabilities[i].item(), 3) for i in range(len(CLASSES))}
            
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        
        return {
            "label": label,
            "confidence": round(confidence.item(), 3),
            "probabilities": prob_dict,
            "latency_ms": latency_ms,
            "model_version": "1.0.0"
        }
        
    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)