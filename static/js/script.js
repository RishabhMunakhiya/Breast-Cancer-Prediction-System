/**
 * Breast Cancer Prediction System
 * Interactive Client-Side Logic & Sample Loaders
 */

document.addEventListener('DOMContentLoaded', function () {
    // Enable Bootstrap tooltips if bootstrap is loaded
    if (typeof bootstrap !== 'undefined' && bootstrap.Tooltip) {
        const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
        tooltipTriggerList.map(function (tooltipTriggerEl) {
            return new bootstrap.Tooltip(tooltipTriggerEl);
        });
    }

    // Quick Fill Preset Data Buttons
    const btnFillBenign = document.getElementById('btnFillBenign');
    const btnFillMalignant = document.getElementById('btnFillMalignant');
    const btnClearForm = document.getElementById('btnClearForm');
    const predictForm = document.getElementById('predictForm');
    const submitBtn = document.getElementById('submitBtn');

    if (btnFillBenign) {
        btnFillBenign.addEventListener('click', function () {
            loadSampleData('benign', this);
        });
    }

    if (btnFillMalignant) {
        btnFillMalignant.addEventListener('click', function () {
            loadSampleData('malignant', this);
        });
    }

    if (btnClearForm) {
        btnClearForm.addEventListener('click', function () {
            if (predictForm) {
                predictForm.reset();
                showToast('Form cleared successfully', 'info');
            }
        });
    }

    // Loading Preset Data from API
    async function loadSampleData(sampleType, triggerBtn) {
        const originalText = triggerBtn.innerHTML;
        triggerBtn.innerHTML = `<span class="spinner-border spinner-border-sm" role="status" aria-hidden="true"></span> Loading...`;
        triggerBtn.disabled = true;

        try {
            const response = await fetch(`/api/samples?type=${sampleType}`);
            const data = await response.json();

            if (data.status === 'success' && data.features) {
                Object.keys(data.features).forEach(fieldId => {
                    const input = document.getElementById(fieldId);
                    if (input) {
                        input.value = data.features[fieldId];
                        input.classList.remove('is-invalid');
                        input.classList.add('is-valid');
                    }
                });

                showToast(
                    `Loaded verified ${sampleType.toUpperCase()} reference case into all 30 fields!`,
                    sampleType === 'malignant' ? 'warning' : 'success'
                );
            } else {
                showToast('Failed to fetch reference case.', 'danger');
            }
        } catch (error) {
            console.error('Preset loading error:', error);
            showToast('Network error while fetching sample data.', 'danger');
        } finally {
            triggerBtn.innerHTML = originalText;
            triggerBtn.disabled = false;
        }
    }

    // Form Submission Handler & Validation
    if (predictForm) {
        predictForm.addEventListener('submit', function (e) {
            const inputs = predictForm.querySelectorAll('input[type="number"]');
            let hasError = false;
            let firstInvalid = null;

            inputs.forEach(input => {
                const val = parseFloat(input.value);
                if (input.value.trim() === '' || isNaN(val)) {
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
                showToast('Please provide valid positive numbers for all 30 biomarker fields.', 'danger');
                if (firstInvalid) {
                    firstInvalid.focus();
                    firstInvalid.scrollIntoView({ behavior: 'smooth', block: 'center' });
                }
                return;
            }

            // Valid submission - show spinner
            if (submitBtn) {
                submitBtn.disabled = true;
                submitBtn.innerHTML = `
                    <span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>
                    Running Logistic Regression Model...
                `;
            }
        });
    }

    // Print Report Button
    const btnPrintReport = document.getElementById('btnPrintReport');
    if (btnPrintReport) {
        btnPrintReport.addEventListener('click', function () {
            window.print();
        });
    }
});

// Toast Notification Helper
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
    toast.className = `alert alert-${type} shadow-lg`;
    toast.style.minWidth = '280px';
    toast.style.borderRadius = '12px';
    toast.style.border = '1px solid rgba(0, 240, 255, 0.3)';
    toast.style.backdropFilter = 'blur(10px)';
    toast.style.animation = 'fadeIn 0.3s ease';
    toast.innerHTML = `
        <div class="d-flex align-items-center justify-content-between">
            <div>${message}</div>
            <button type="button" class="btn-close btn-close-white ms-3" onclick="this.parentElement.parentElement.remove()"></button>
        </div>
    `;

    container.appendChild(toast);
    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transition = 'opacity 0.4s ease';
        setTimeout(() => toast.remove(), 400);
    }, 4500);
}
