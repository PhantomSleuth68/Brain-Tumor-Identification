document.addEventListener("DOMContentLoaded", () => {
    // API Endpoint Configurations
    const API_BASE = window.location.origin;
    const API_HEALTH = `${API_BASE}/health`;
    const API_PREDICT = `${API_BASE}/api/predict`;

    // DOM Elements
    const backendStatus = document.getElementById("backend-status");
    const dropZone = document.getElementById("drop-zone");
    const fileInput = document.getElementById("file-input");
    const previewImage = document.getElementById("preview-image");
    const dropZonePrompt = dropZone.querySelector(".drop-zone-prompt");
    const analyzeBtn = document.getElementById("analyze-btn");
    const resetBtn = document.getElementById("reset-btn");
    const resultsPlaceholder = document.getElementById("results-placeholder");
    const resultsContent = document.getElementById("results-content");
    
    // Result details elements
    const predictedClassBadge = document.getElementById("predicted-class-badge");
    const predictionConfidence = document.getElementById("prediction-confidence");
    const probabilityBars = document.getElementById("probability-bars");
    const classDescription = document.getElementById("class-description");
    const classRecommendation = document.getElementById("class-recommendation");

    let selectedFile = null;

    // 1. Verify Backend Connectivity
    async function checkApiHealth() {
        try {
            const response = await fetch(API_HEALTH);
            if (response.ok) {
                const data = await response.json();
                backendStatus.className = "status-indicator online";
                backendStatus.querySelector(".indicator-text").textContent = "API Operational";
                
                // If model is not trained, alert clinician
                if (!data.model_trained) {
                    backendStatus.querySelector(".indicator-text").textContent = "API Online (No Model)";
                    backendStatus.className = "status-indicator offline";
                }
            } else {
                throw new Error("HTTP Status Error");
            }
        } catch (error) {
            console.error("Backend connection failed:", error);
            backendStatus.className = "status-indicator offline";
            backendStatus.querySelector(".indicator-text").textContent = "API Offline";
        }
    }

    // Run health check initially and poll every 10 seconds
    checkApiHealth();
    setInterval(checkApiHealth, 10000);

    // 2. Drag & Drop Event Handlers
    ["dragenter", "dragover"].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.add("dragover");
        }, false);
    });

    ["dragleave", "drop"].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.remove("dragover");
        }, false);
    });

    dropZone.addEventListener("drop", (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleFile(files[0]);
        }
    });

    // 3. File Browser Click Handlers
    dropZone.addEventListener("click", () => {
        fileInput.click();
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    // 4. File Processing & Preview
    function handleFile(file) {
        // Validate it's an image
        if (!file.type.startsWith("image/")) {
            alert("Please upload a valid image file (PNG/JPG).");
            return;
        }

        selectedFile = file;

        // Show image preview
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            previewImage.classList.remove("hidden");
            dropZonePrompt.classList.add("hidden");
            
            // Enable Analyze button
            analyzeBtn.classList.remove("btn-disabled");
            analyzeBtn.disabled = false;
            
            // Show clear button
            resetBtn.classList.remove("hidden");
        };
        reader.readAsDataURL(file);
    }

    // 5. Reset UI
    function resetUI() {
        selectedFile = null;
        fileInput.value = "";
        previewImage.src = "";
        previewImage.classList.add("hidden");
        dropZonePrompt.classList.remove("hidden");
        
        analyzeBtn.classList.add("btn-disabled");
        analyzeBtn.disabled = true;
        
        resetBtn.classList.add("hidden");
        
        resultsContent.classList.add("hidden");
        resultsPlaceholder.classList.remove("hidden");
    }

    resetBtn.addEventListener("click", (e) => {
        e.stopPropagation(); // Avoid triggering dropzone file click
        resetUI();
    });

    // 6. Predict / Inference Execution
    analyzeBtn.addEventListener("click", async () => {
        if (!selectedFile) return;

        // Show loader state
        const loader = analyzeBtn.querySelector(".btn-loader");
        const btnText = analyzeBtn.querySelector("span:first-child");
        
        loader.classList.remove("hidden");
        btnText.textContent = "Analyzing...";
        analyzeBtn.disabled = true;
        analyzeBtn.classList.add("btn-disabled");
        resetBtn.disabled = true;
        resetBtn.classList.add("btn-disabled");

        const formData = new FormData();
        formData.append("file", selectedFile);

        try {
            const response = await fetch(API_PREDICT, {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.detail || "Prediction request failed.");
            }

            const data = await response.json();
            renderReport(data);

        } catch (error) {
            console.error("Analysis Error:", error);
            alert(`Analysis failed: ${error.message}`);
        } finally {
            // Restore button state
            loader.classList.add("hidden");
            btnText.textContent = "Analyze Scan";
            analyzeBtn.disabled = false;
            analyzeBtn.classList.remove("btn-disabled");
            resetBtn.disabled = false;
            resetBtn.classList.remove("btn-disabled");
        }
    });

    // 7. Render Report Outputs
    function renderReport(data) {
        // Swap placeholder and content
        resultsPlaceholder.classList.add("hidden");
        resultsContent.classList.remove("hidden");

        // Set class badge text
        const cleanedClass = data.predicted_class.replace("_", " ");
        predictedClassBadge.textContent = cleanedClass;
        
        // Color code predicted class badge
        if (data.predicted_class === "no_tumor") {
            predictedClassBadge.style.backgroundColor = "var(--accent-success)";
        } else if (data.predicted_class === "glioma_tumor") {
            predictedClassBadge.style.backgroundColor = "var(--accent-danger)";
        } else {
            predictedClassBadge.style.backgroundColor = "var(--accent-purple)";
        }

        // Set confidence value
        const confidencePercent = (data.confidence * 100).toFixed(1);
        predictionConfidence.textContent = `${confidencePercent}%`;

        // Render explanation details
        classDescription.textContent = data.description;
        classRecommendation.textContent = data.recommendation;

        // Clear and populate all probability bars
        probabilityBars.innerHTML = "";
        
        // Sort probabilities so the highest is displayed first
        const sortedProbs = [...data.probabilities].sort((a, b) => b.confidence - a.confidence);

        sortedProbs.forEach((item, index) => {
            const cleanLabel = item.label.replace("_", " ");
            const percent = (item.confidence * 100).toFixed(1);
            
            const isHighest = index === 0;

            const barWrapper = document.createElement("div");
            barWrapper.className = `bar-wrapper ${isHighest ? 'highest' : ''}`;
            
            barWrapper.innerHTML = `
                <div class="bar-labels">
                    <span class="bar-name">${cleanLabel}</span>
                    <span class="bar-percent">${percent}%</span>
                </div>
                <div class="bar-bg">
                    <div class="bar-fill" style="width: 0%"></div>
                </div>
            `;
            
            probabilityBars.appendChild(barWrapper);
            
            // Trigger animation in next frame
            setTimeout(() => {
                const fill = barWrapper.querySelector(".bar-fill");
                if (fill) fill.style.width = `${percent}%`;
            }, 50);
        });
    }
});
