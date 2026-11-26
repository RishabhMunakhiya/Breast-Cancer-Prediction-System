/**
 * Breast Cancer Prediction System - Client-Side Logic & Button Handlers
 */

document.addEventListener('DOMContentLoaded', function () {
    // Enable Bootstrap tooltips if loaded
    if (typeof bootstrap !== 'undefined' && bootstrap.Tooltip) {
        const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
        tooltipTriggerList.map(function (tooltipTriggerEl) {
            return new bootstrap.Tooltip(tooltipTriggerEl);
        });
    }

    // Buttons
    const btnFillBenign = document.getElementById('btnFillBenign');
    const btnFillMalignant = document.getElementById('btnFillMalignant');
    const btnClearForm = document.getElementById('btnClearForm');
    const predictForm = document.getElementById('predictForm');
    const submitBtn = document.getElementById('submitBtn');

    // 1. Load Benign Sample Button
    if (btnFillBenign) {
        btnFillBenign.addEventListener('click', function (e) {
            e.preventDefault();
            loadSampleData('benign', this);
        });
    }

    // 2. Load Malignant Sample Button
    if (btnFillMalignant) {
        btnFillMalignant.addEventListener('click', function (e) {
            e.preventDefault();
            loadSampleData('malignant', this);
        });
    }

    // 3. Clear Form Button
    if (btnClearForm) {
        btnClearForm.addEventListener('click', function (e) {
            e.preventDefault();
            if (predictForm) {
                const inputs = predictForm.querySelectorAll('input[type="number"]');
                inputs.forEach(input => {
                    input.value = '';
                    input.classList.remove('is-invalid', 'is-valid');
                });
                showToast('Form cleared successfully.', 'info');
            }
        });
    }

    // Fetch and populate sample dataset
    async function loadSampleData(sampleType, triggerBtn) {
        const originalHtml = triggerBtn.innerHTML;
        triggerBtn.innerHTML = `<span class="spinner-border spinner-border-sm me-1" role="status" aria-hidden="true"></span> Loading...`;
        triggerBtn.disabled = true;

        try {
            const response = await fetch(`/api/samples?type=${sampleType}`);
            if (!response.ok) {
                throw new Error(`HTTP error ${response.status}`);
            }
            const data = await response.json();

            if (data.status === 'success' && data.features) {
                let count = 0;
                Object.keys(data.features).forEach(fieldId => {
                    const input = document.getElementById(fieldId);
                    if (input) {
                        input.value = data.features[fieldId];
                        input.classList.remove('is-invalid');
                        input.classList.add('is-valid');
                        // Trigger change/input events for consistency
                        input.dispatchEvent(new Event('input', { bubbles: true }));
                        input.dispatchEvent(new Event('change', { bubbles: true }));
                        count++;
                    }
                });

                showToast(
                    `Loaded verified ${sampleType.toUpperCase()} sample (${count} fields). Click 'Predict Result' to analyze!`,
                    sampleType === 'malignant' ? 'warning' : 'success'
                );
            } else {
                showToast('Failed to load sample dataset.', 'danger');
            }
        } catch (error) {
            console.error('Error loading sample data:', error);
            showToast('Unable to connect to server for sample data.', 'danger');
        } finally {
            triggerBtn.innerHTML = originalHtml;
            triggerBtn.disabled = false;
        }
    }

    // 4. Form Submit Handler & Validation
    if (predictForm) {
        predictForm.addEventListener('submit', function (e) {
            const inputs = predictForm.querySelectorAll('input[type="number"]');
            let hasError = false;
            let firstInvalid = null;

            inputs.forEach(input => {
                const valStr = input.value.trim();
                const val = parseFloat(valStr);

                if (valStr === '' || isNaN(val)) {
                    input.classList.add('is-invalid');
                    hasError = true;
                    if (!firstInvalid) firstInvalid = input;
                } else if (val < 0) {
                    input.classList.add('is-invalid');
                    hasError = true;
                    if (!firstInvalid) firstInvalid = input;
                } else {
                    input.classList.remove('is-invalid');
                }
            });

            if (hasError) {
                e.preventDefault();
                showToast('Please provide valid numbers for all 30 fields.', 'danger');
                if (firstInvalid) {
                    firstInvalid.focus();
                    firstInvalid.scrollIntoView({ behavior: 'smooth', block: 'center' });
                }
                return false;
            }

            // Valid submission: update button UI without cancelling the submit event
            if (submitBtn) {
                submitBtn.innerHTML = `
                    <span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>
                    Analyzing Measurements...
                `;
                // Allow the form to submit naturally before disabling
                setTimeout(() => {
                    submitBtn.disabled = true;
                }, 100);
            }
            return true;
        });
    }

    // 5. Print Report Button
    const btnPrintReport = document.getElementById('btnPrintReport');
    if (btnPrintReport) {
        btnPrintReport.addEventListener('click', function () {
            window.print();
        });
    }
});

// Toast Notification Helper (Clean Theme)
function showToast(message, type = 'info') {
    let container = document.getElementById('toastContainer');
    if (!container) {
        container = document.createElement('div');
        container.id = 'toastContainer';
        container.style.position = 'fixed';
        container.style.bottom = '24px';
        container.style.right = '24px';
        container.style.zIndex = '9999';
        document.body.appendChild(container);
    }

    const toast = document.createElement('div');
    toast.className = `alert alert-${type} shadow-sm`;
    toast.style.minWidth = '280px';
    toast.style.maxWidth = '420px';
    toast.style.borderRadius = '10px';
    toast.style.border = '1px solid rgba(0,0,0,0.1)';
    toast.style.animation = 'fadeIn 0.2s ease';
    toast.innerHTML = `
        <div class="d-flex align-items-center justify-content-between">
            <div class="small fw-medium">${message}</div>
            <button type="button" class="btn-close ms-2" onclick="this.parentElement.parentElement.remove()" style="font-size: 0.75rem;"></button>
        </div>
    `;

    container.appendChild(toast);
    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transition = 'opacity 0.3s ease';
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}
