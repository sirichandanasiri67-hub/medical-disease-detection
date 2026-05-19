# MedAI | Universal Diagnostic Dashboard

An advanced medical imaging diagnostic web application that utilizes Deep Learning to analyze medical radiographs (X-rays) and generate AI-powered heatmaps (Grad-CAM) to assist in clinical decision-making. 

This project features a completely decoupled architecture, separating a high-performance **FastAPI backend** from a lightweight, responsive **HTML5/CSS3/JavaScript frontend dashboard**.

---

## 🛠️ Technology Stack 

### 1. Frontend Layer (User Interface)
* **HTML5:** Framework for the dashboard layout, structurally defining upload sections, language toggles, and visualization panels.
* **CSS3:** Custom futuristic dark-theme styles utilizing Flexbox and Grid Layouts for a professional medical UI.
* **JavaScript (ES6 Fetch API):** Handles asynchronous client-side operations. It packages user inputs and files into a `FormData` object, dispatches them to the backend API without freezing the UI, and renders the incoming data dynamically.

### 2. Backend Layer (AI & Processing Engine)
* **FastAPI (Python):** Chosen for its exceptional speed, native asynchronous handling, and automatic documentation support. It acts as the pipeline coordinator.
* **TensorFlow / Keras:** Orchestrates the core Deep Learning pipeline, loading the pre-trained `.h5` model architecture to evaluate incoming scans.
* **OpenCV (cv2) & NumPy:** Handles crucial matrix and image transformations, resizing inputs to match the network profile and managing data normalization.

---

## 🔄 Core Architecture & Output Pipeline 

When a user uploads a radiograph and clicks **"Execute Diagnostic Pipeline"**, the system triggers a 5-stage processing pipeline:



### Stage 1: Asynchronous Dispatch (Frontend)
The client-side JavaScript reads the selected image file via the `FileReader API` and encapsulates it along with the metadata (Specialty Category) into a web payload. A non-blocking asynchronous `POST` request is then made to the endpoint:
`POST http://127.0.0.1:8000/predict`

### Stage 2: Digital Signal Preprocessing (Backend)
Upon intercepting the stream, OpenCV decompresses the file and converts the matrix grid into the standard color space. The image matrix is then mathematically conditioned:
- **Spatial Alignment:** Resized down to a uniform $224 \times 224$ matrix size.
- **Normalization:** Feature scaling maps the $0-255$ pixel value values down into a $0.0 - 1.0$ floating-point array by dividing the entire layer by $255.0$.

### Stage 3: Deep Learning Inference (The Verdict)
The normalized array is injected into the loaded neural network via `model.predict()`. The network computes an activation output score between $0$ and $1$:
- If Output Probability **> 0.5**: Flags a **Diagnostic Anomaly**.
- If Output Probability **<= 0.5**: Flags a **Normal Structural Pattern**.
- A **Confidence Score** percentage is mathematically computed relative to the decision threshold.

### Stage 4: Explainable AI via Grad-CAM (Heatmap Logic)
To ensure the model is auditable, **Grad-CAM (Gradient-weighted Class Activation Mapping)** is executed:
1. The system extracts the activation maps from the **Last Convolutional Layer** of the network.
2. It computes the gradients of the score with respect to those feature maps to evaluate feature importance.
3. A 2D heat-intensity map is rendered, specifying exactly which pixels triggered the prediction.
4. Using OpenCV, this heatmap is colorized (Jet colormap) and blended with the original X-ray to generate the final **AI Heatmap Image**.



### Stage 5: Synchronous UI Rendering
The backend writes the generated heatmap to a local buffer and responds to the frontend with a structured **JSON payload**:
```json
{
  "status": "Success",
  "verdict": "Pulmonary Anomaly Detected",
  "confidence_score": "94.82%",
  "processed_image_url": "[http://127.0.0.1:8000/outputs/res_scan.jpg](http://127.0.0.1:8000/outputs/res_scan.jpg)"
}
