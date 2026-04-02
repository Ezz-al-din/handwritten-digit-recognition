// Configuration
const API_URL = 'http://localhost:8000';

// Canvas setup
const canvas = document.getElementById('drawingCanvas');
const ctx = canvas.getContext('2d');
let isDrawing = false;

// Initialize canvas
ctx.fillStyle = 'white';
ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.strokeStyle = 'black';
ctx.lineWidth = 15;
ctx.lineCap = 'round';
ctx.lineJoin = 'round';

// Drawing functions
function startPosition(e) {
    isDrawing = true;
    draw(e);
}

function endPosition() {
    isDrawing = false;
    ctx.beginPath();
}

function draw(e) {
    if (!isDrawing) return;
    
    const rect = canvas.getBoundingClientRect();
    const x = (e.clientX || e.touches[0].clientX) - rect.left;
    const y = (e.clientY || e.touches[0].clientY) - rect.top;
    
    ctx.lineTo(x, y);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x, y);
}

// Event listeners for drawing
canvas.addEventListener('mousedown', startPosition);
canvas.addEventListener('mouseup', endPosition);
canvas.addEventListener('mousemove', draw);
canvas.addEventListener('touchstart', startPosition);
canvas.addEventListener('touchend', endPosition);
canvas.addEventListener('touchmove', draw);

// Clear canvas
document.getElementById('clearBtn').addEventListener('click', () => {
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    document.getElementById('resultContainer').style.display = 'none';
});

// Predict from canvas
document.getElementById('predictBtn').addEventListener('click', async () => {
    showLoading(true);
    
    try {
        // Convert canvas to base64
        const imageData = canvas.toDataURL('image/png');
        
        // Send to API
        const response = await fetch(`${API_URL}/predict/base64`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ image: imageData })
        });
        
        if (!response.ok) {
            throw new Error('Prediction failed');
        }
        
        const result = await response.json();
        displayResult(result);
        
    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        showLoading(false);
    }
});

// Upload image prediction
// Upload image prediction - DEBUG VERSION
document.getElementById('imageUpload').addEventListener('change', async (e) => {
    console.log('📁 Upload event triggered'); // 👈 Debug log
    
    const file = e.target.files[0];
    if (!file) {
        console.warn('⚠️ No file selected');
        return;
    }
    
    console.log('📄 File:', file.name, file.type, file.size); // 👈 Debug log
    showLoading(true);
    
    // Show preview
    const preview = document.getElementById('uploadPreview');
    const reader = new FileReader();
    
    reader.onload = (event) => {
        preview.innerHTML = `<img src="${event.target.result}" alt="Uploaded image" style="max-width:100px;border-radius:4px;">`;
    };
    reader.readAsDataURL(file);
    
    try {
        const formData = new FormData();
        formData.append('file', file);
        
        console.log('📤 Sending request to:', `${API_URL}/predict`); // 👈 Debug log
        
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            body: formData
            // ❌ Don't set Content-Type header - browser sets it automatically with boundary
        });
        
        // 👇 Critical: Log response details BEFORE checking ok
        console.log('📥 Response status:', response.status, response.statusText);
        const responseText = await response.text(); // Read as text first for debugging
        console.log('📥 Response body preview:', responseText.substring(0, 200));
        
        if (!response.ok) {
            throw new Error(`HTTP ${response.status}: ${responseText}`);
        }
        
        // Parse JSON only after confirming success
        const result = JSON.parse(responseText);
        console.log('✅ Prediction result:', result);
        
        displayResult(result);
        
    } catch (error) {
        console.error('❌ Upload prediction failed:', error); // 👈 Full error in console
        alert(`Error: ${error.message}\n\nCheck console (F12) for details.`);
    } finally {
        showLoading(false);
        // Reset input so same file can be selected again
        e.target.value = '';
    }
});

// Display result
function displayResult(result) {
    document.getElementById('predictedDigit').textContent = result.predicted_digit;
    document.getElementById('confidence').textContent = `${(result.confidence * 100).toFixed(1)}%`;
    
    // Display probability bars
    const barsContainer = document.getElementById('probabilityBars');
    barsContainer.innerHTML = '';
    
    result.all_probabilities.forEach((prob, index) => {
        const item = document.createElement('div');
        item.className = 'probability-item';
        item.innerHTML = `
            <div class="digit">${index}</div>
            <div class="bar-container">
                <div class="bar" style="width: ${prob * 100}%"></div>
            </div>
            <div style="font-size: 0.8rem; color: #666;">${(prob * 100).toFixed(1)}%</div>
        `;
        barsContainer.appendChild(item);
    });
    
    document.getElementById('resultContainer').style.display = 'block';
}

// Show/hide loading
function showLoading(show) {
    document.getElementById('loading').style.display = show ? 'block' : 'none';
    document.getElementById('predictBtn').disabled = show;
}

// Check API health on load
window.addEventListener('load', async () => {
    try {
        const response = await fetch(`${API_URL}/health`);
        const health = await response.json();
        
        if (!health.model_loaded) {
            alert('⚠️ Model not loaded! Please run train.py first.');
        }
    } catch (error) {
        alert('⚠️ Cannot connect to API. Make sure backend is running on port 8000.');
    }
});