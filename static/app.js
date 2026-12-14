const form = document.getElementById('prediction-form');
const button = document.getElementById('predict-button');
const status = document.getElementById('model-status');
const statusCopy = document.getElementById('status-copy');
const placeholder = document.getElementById('result-placeholder');
const valuePanel = document.getElementById('result-value');
const predictionNumber = document.getElementById('prediction-number');
const predictionWarning = document.getElementById('prediction-warning');
const errorPanel = document.getElementById('result-error');

async function updateHealth() {
  try {
    const response = await fetch('/api/health');
    const data = await response.json();
    if (data.model_ready) {
      status.classList.add('ready');
      statusCopy.textContent = 'KNN model ready';
    } else {
      status.classList.add('error');
      statusCopy.textContent = 'Model not trained — run train.py';
    }
  } catch (_) {
    status.classList.add('error');
    statusCopy.textContent = 'API unavailable';
  }
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!form.reportValidity()) return;
  errorPanel.classList.add('hidden');
  valuePanel.classList.add('hidden');
  placeholder.classList.add('hidden');
  button.disabled = true;
  button.querySelector('span:first-child').textContent = 'Calculating…';

  const body = Object.fromEntries(new FormData(form).entries());
  for (const key of Object.keys(body)) body[key] = Number(body[key]);
  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await response.json();
    if (!response.ok) {
      const missing = data.missing_fields?.length ? ` Missing: ${data.missing_fields.join(', ')}.` : '';
      throw new Error((data.error || 'Prediction failed.') + missing);
    }
    predictionNumber.textContent = Number(data.prediction_ms).toLocaleString(undefined, {
      minimumFractionDigits: 3,
      maximumFractionDigits: 3,
    });
    predictionWarning.textContent = (data.warnings || []).join(' ');
    valuePanel.classList.remove('hidden');
  } catch (error) {
    errorPanel.textContent = error.message || 'Could not reach the prediction service.';
    errorPanel.classList.remove('hidden');
  } finally {
    button.disabled = false;
    button.querySelector('span:first-child').textContent = 'Estimate runtime';
  }
});

updateHealth();
