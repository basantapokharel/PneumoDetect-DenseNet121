 const API_URL = 'http://localhost:8000';

        const uploadBox = document.getElementById('uploadBox');
        const fileInput = document.getElementById('fileInput');
        const analyzeBtn = document.getElementById('analyzeBtn');
        const loading = document.getElementById('loading');
        const results = document.getElementById('results');
        const error = document.getElementById('error');

        let selectedFile = null;

        // Upload box click
        uploadBox.addEventListener('click', () => {
            fileInput.click();
        });

        // File selection
        fileInput.addEventListener('change', (e) => {
            handleFile(e.target.files[0]);
        });

        // Drag and drop
        uploadBox.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadBox.classList.add('dragover');
        });

        uploadBox.addEventListener('dragleave', () => {
            uploadBox.classList.remove('dragover');
        });

        uploadBox.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadBox.classList.remove('dragover');
            handleFile(e.dataTransfer.files[0]);
        });

        // Handle file
        function handleFile(file) {
            if (!file) return;
            
            if (!file.type.startsWith('image/')) {
                showError('Please select a valid image file (JPG, PNG, JPEG)');
                return;
            }
            
            selectedFile = file;
            
            // Update UI
            const uploadContent = uploadBox.querySelector('.upload-content');
            uploadContent.innerHTML = `
                <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M9 11l3 3L22 4"></path>
                    <path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"></path>
                </svg>
                <h3>Image Selected</h3>
                <p>${file.name}</p>
                <p class="file-types">Click to choose a different image</p>
            `;
            
            analyzeBtn.disabled = false;
            hideError();
            hideResults();
        }

        // Analyze button
        analyzeBtn.addEventListener('click', async () => {
            if (!selectedFile) return;
            
            showLoading();
            hideError();
            hideResults();
            
            try {
                const formData = new FormData();
                formData.append('file', selectedFile);
                
                const response = await fetch(`${API_URL}/predict`, {
                    method: 'POST',
                    body: formData
                });
                
                if (!response.ok) {
                    const errorData = await response.json();
                    throw new Error(errorData.detail || 'Prediction failed');
                }
                
                const data = await response.json();
                displayResults(data);
                
            } catch (err) {
                console.error('Error:', err);
                showError(err.message || 'Failed to analyze image. Please check if the backend server is running on http://localhost:8000');
            } finally {
                hideLoading();
            }
        });

        // Display results
        function displayResults(data) {
            // Prediction
            const predictionValue = document.getElementById('predictionValue');
            predictionValue.textContent = data.prediction;
            predictionValue.style.color = data.prediction === 'NORMAL' ? '#48bb78' : '#f56565';
            
            // Confidence
            document.getElementById('confidenceValue').textContent = 
                (data.confidence * 100).toFixed(2) + '%';
            
            // Probabilities
            const normalProb = data.probabilities.NORMAL * 100;
            const pneumoniaProb = data.probabilities.PNEUMONIA * 100;
            
            document.getElementById('normalProb').textContent = normalProb.toFixed(2) + '%';
            document.getElementById('pneumoniaProb').textContent = pneumoniaProb.toFixed(2) + '%';
            
            document.getElementById('normalBar').style.width = normalProb + '%';
            document.getElementById('pneumoniaBar').style.width = pneumoniaProb + '%';
            
            // Images
            document.getElementById('originalImg').src = data.original_image;
            document.getElementById('gradcamImg').src = data.gradcam;
            
            // Show results
            results.classList.add('active');
            
            // Scroll to results
            setTimeout(() => {
                results.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }, 100);
        }

        // Show/hide functions
        function showLoading() {
            loading.classList.add('active');
        }

        function hideLoading() {
            loading.classList.remove('active');
        }

        function showError(message) {
            document.getElementById('errorMessage').textContent = message;
            error.classList.add('active');
        }

        function hideError() {
            error.classList.remove('active');
        }

        function hideResults() {
            results.classList.remove('active');
        }

        // Check API health on load
        window.addEventListener('load', async () => {
            try {
                const response = await fetch(`${API_URL}/health`);
                if (!response.ok) throw new Error();
                console.log('✅ Backend API is running');
            } catch (err) {
                console.warn('⚠️ Backend API is not responding. Make sure the server is running on http://localhost:8000');
            }
        });