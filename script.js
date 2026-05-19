async function analyze() {
    const fileInput = document.getElementById('imageInput');
    const category = document.getElementById('category').value;
    const btn = document.getElementById('analyzeBtn');

    if (!fileInput.files[0]) {
        alert("Please select an image first!");
        return;
    }

    btn.innerText = "Analyzing...";
    btn.disabled = true;

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    formData.append("category", category);

    console.log("Attempting to connect to backend...");

    try {
        // 127.0.0.1 and 8000 port are hardcoded for stability
        const response = await fetch("http://127.0.0.1:8000/predict", { 
            method: "POST", 
            mode: "cors", // Explicitly enable CORS
            body: formData 
        });
        
        const data = await response.json();

        if (data.status === "Success") {
            document.getElementById('verdict').innerText = data.verdict;
            document.getElementById('confidence').innerText = "Confidence: " + data.confidence_score;
            document.getElementById('resultImg').src = data.processed_image_url + "?v=" + Date.now();
            document.getElementById('resultImg').style.display = 'block';
            document.getElementById('results').style.display = 'block';
        }
    } catch (error) {
        console.error("Connection Error:", error);
        alert("CRITICAL ERROR: Connection Refused.\n\nPlease check: \n1. Is Python terminal running?\n2. Did you enable CORS in app.py?");
    } finally {
        btn.innerText = "Execute Diagnostic Pipeline";
        btn.disabled = false;
    }
}