import os
import shutil
import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from model_helper import load_medical_model, generate_gradcam, overlay_heatmap

app = FastAPI()

# MUKHYAM: Browser block cheyakunda ee logic undali
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory="."), name="outputs")

# Load Model
MODEL_PATH = "../models/pneumonia_model.h5"
model = load_medical_model(MODEL_PATH)

@app.post("/predict")
async def predict_medical_scan(file: UploadFile = File(...), category: str = Form(...)):
    print(f"Received Request: {category}") # Terminal lo idi kanapadali
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        img = cv2.imread(temp_path)
        img_resized = cv2.resize(img, (224, 224))
        img_array = np.expand_dims(img_resized, axis=0) / 255.0
        
        prediction_raw = model.predict(img_array)[0][0]
        result = f"{category.split(' ')[0]} Anomaly Detected" if prediction_raw > 0.5 else f"Normal {category.split(' ')[0]}"
        confidence = float(prediction_raw if prediction_raw > 0.5 else (1 - prediction_raw))
        
        heatmap = generate_gradcam(img_array, model)
        output_img = overlay_heatmap(heatmap, temp_path)
        
        out_filename = f"res_{file.filename}"
        cv2.imwrite(out_filename, output_img)
        os.remove(temp_path)
        
        return JSONResponse(content={
            "status": "Success",
            "verdict": result,
            "confidence_score": f"{confidence * 100:.2f}%",
            "processed_image_url": f"http://127.0.0.1:8000/outputs/{out_filename}"
        })
    except Exception as e:
        print(f"Error: {e}")
        return JSONResponse(status_code=500, content={"status": "Error", "message": str(e)})

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)