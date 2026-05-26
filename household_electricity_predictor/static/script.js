document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('prediction-form');
    const submitBtn = document.getElementById('submit-btn');
    const btnText = submitBtn.querySelector('.btn-text');
    const loader = submitBtn.querySelector('.loader');
    
    const resultContainer = document.getElementById('result-container');
    const predictedBillEl = document.getElementById('predicted-bill');
    const resetBtn = document.getElementById('reset-btn');
    
    const errorContainer = document.getElementById('error-container');
    const errorMessage = document.getElementById('error-message');

    // Handle form submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // Hide previous results/errors
        resultContainer.classList.add('hidden');
        errorContainer.classList.add('hidden');
        
        // Update UI to loading state
        btnText.classList.add('hidden');
        loader.classList.remove('hidden');
        submitBtn.disabled = true;

        // Gather data
        const appliances = document.getElementById('appliances').value;
        const usageHours = document.getElementById('usage_hours').value;
        const householdSize = document.getElementById('household_size').value;

        const payload = {
            appliances: parseFloat(appliances),
            usage_hours: parseFloat(usageHours),
            household_size: parseFloat(householdSize)
        };

        try {
            // Send request to Flask backend
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(payload)
            });

            const data = await response.json();

            if (response.ok && data.success) {
                // Success: update and show result
                animateValue(predictedBillEl, 0, data.prediction, 1000);
                form.classList.add('hidden');
                resultContainer.classList.remove('hidden');
            } else {
                // API Error
                showError(data.error || 'Failed to calculate bill. Please try again.');
            }
        } catch (error) {
            // Network/Execution Error
            showError('Network error. Ensure the server is running and try again.');
            console.error('Error:', error);
        } finally {
            // Restore button state
            btnText.classList.remove('hidden');
            loader.classList.add('hidden');
            submitBtn.disabled = false;
        }
    });

    // Reset Form
    resetBtn.addEventListener('click', () => {
        resultContainer.classList.add('hidden');
        form.reset();
        form.classList.remove('hidden');
        
        // Small animation effect on reset
        form.style.animation = 'none';
        form.offsetHeight; /* trigger reflow */
        form.style.animation = 'fadeIn 0.5s ease forwards';
    });

    // Helper: Show Error
    function showError(message) {
        errorMessage.textContent = message;
        errorContainer.classList.remove('hidden');
    }

    // Helper: Animate number counting up
    function animateValue(obj, start, end, duration) {
        let startTimestamp = null;
        const step = (timestamp) => {
            if (!startTimestamp) startTimestamp = timestamp;
            const progress = Math.min((timestamp - startTimestamp) / duration, 1);
            
            // easeOutQuart
            const easeProgress = 1 - Math.pow(1 - progress, 4);
            const current = start + easeProgress * (end - start);
            
            obj.innerHTML = current.toFixed(2);
            
            if (progress < 1) {
                window.requestAnimationFrame(step);
            } else {
                obj.innerHTML = end.toFixed(2);
            }
        };
        window.requestAnimationFrame(step);
    }
});
