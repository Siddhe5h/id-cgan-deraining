"""
app.py — Interactive Web Demo for ID-CGAN De-raining
=====================================================
Run: python app.py
Open: http://localhost:5000

Faculty can upload any image live during your SCE presentation
and see de-raining happen in real time in the browser.

Requirements: pip install flask
"""

from flask import Flask, request, jsonify, send_file, render_template_string
import torch
import torchvision.transforms as T
import numpy as np
from PIL import Image
import base64
import io
import os
import sys

# Add parent dir to path so we can import our modules
sys.path.insert(0, os.path.dirname(__file__))
from model   import Generator, DeeperGenerator
from dataset import add_rain, denorm
from metrics import evaluate

app = Flask(__name__)

# ── Load model ────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Try Rain100H checkpoint first, then Rain100L
CKPT_CANDIDATES = [
    os.path.join(os.path.dirname(__file__), 'checkpoints_rain100h', 'best_model.pth'),
    os.path.join(os.path.dirname(__file__), 'checkpoints_rain100h', 'ckpt_epoch100.pth'),
    os.path.join(os.path.dirname(__file__), 'checkpoints', 'ckpt_epoch50.pth'),
]

MODEL_TYPE = 'Generator'  # default
CKPT_PATH = None
for path in CKPT_CANDIDATES:
    if os.path.isfile(path):
        CKPT_PATH = path
        break

if CKPT_PATH:
    ckpt = torch.load(CKPT_PATH, map_location=device)
    MODEL_TYPE = ckpt.get('model_type', 'Generator')
    print(f"[INFO] Detected model type: {MODEL_TYPE}")
else:
    print("[INFO] No checkpoint found — using untrained model (demo mode)")

# Instantiate the correct model
if MODEL_TYPE == 'DeeperGenerator':
    G = DeeperGenerator().to(device)
    MODEL_LABEL = 'Rain100H · DeeperGenerator'
else:
    G = Generator().to(device)
    MODEL_LABEL = 'Rain100L · Generator'

if CKPT_PATH:
    missing, unexpected = G.load_state_dict(ckpt['G'], strict=False)
    if missing:
        print(f"[WARN] Missing keys (new layers, randomly initialised): {missing}")
    if unexpected:
        print(f"[WARN] Unexpected keys (ignored): {unexpected}")
    print(f"[INFO] Loaded checkpoint from {CKPT_PATH}")
G.eval()

print(f"[INFO] Running on: {device}")


# ── Helper functions ──────────────────────────────────────
def pil_to_b64(img: Image.Image, fmt='PNG') -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def safe_float(val):
    """Convert inf / nan to None so json.dumps doesn't break."""
    import math
    if val is None:
        return None
    if math.isinf(val) or math.isnan(val):
        return None
    return round(float(val), 6)


def process_image(pil_img: Image.Image, add_synthetic_rain: bool = False):
    """Run the full pipeline on a PIL image."""
    original = pil_img.convert('RGB').resize((256, 256))

    if add_synthetic_rain:
        rainy = add_rain(original, num_streaks=1000, streak_len=35, intensity=0.65)
    else:
        rainy = original  # treat input as already rainy

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3)
    ])
    rainy_t = transform(rainy).unsqueeze(0).to(device)

    with torch.no_grad():
        derained_t = G(rainy_t)

    derained_arr = denorm(derained_t.squeeze(0))
    derained_img = Image.fromarray(derained_arr)

    # Metrics
    metrics = evaluate(
        np.array(original),
        np.array(rainy),
        derained_arr,
        verbose=False
    )

    return original, rainy, derained_img, metrics


# ── HTML Template ─────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ID-CGAN: Image De-raining Demo</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #0d0f1a;
    --surface: #151828;
    --border: #252840;
    --accent: #4f8ef7;
    --accent2: #38e8b5;
    --warn: #f7724f;
    --text: #e8eaf0;
    --muted: #7880a0;
    --card: #1a1e30;
  }

  * { margin: 0; padding: 0; box-sizing: border-box; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'Inter', sans-serif;
    min-height: 100vh;
  }

  /* ── Header ── */
  header {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 18px 40px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  header h1 {
    font-family: 'Space Mono', monospace;
    font-size: 1.1rem;
    color: var(--accent);
    letter-spacing: 0.05em;
  }
  header .badge {
    font-size: 0.75rem;
    padding: 4px 12px;
    border-radius: 20px;
    background: rgba(79,142,247,0.15);
    border: 1px solid rgba(79,142,247,0.3);
    color: var(--accent);
  }

  /* ── Main layout ── */
  main {
    max-width: 1200px;
    margin: 40px auto;
    padding: 0 24px;
  }

  .subtitle {
    text-align: center;
    margin-bottom: 36px;
  }
  .subtitle h2 {
    font-size: 1.8rem;
    font-weight: 600;
    margin-bottom: 8px;
  }
  .subtitle p {
    color: var(--muted);
    font-size: 0.9rem;
  }
  .subtitle .paper-link {
    color: var(--accent);
    text-decoration: none;
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
  }

  /* ── Upload zone ── */
  .upload-zone {
    border: 2px dashed var(--border);
    border-radius: 16px;
    padding: 48px;
    text-align: center;
    cursor: pointer;
    transition: all 0.2s;
    background: var(--surface);
    margin-bottom: 28px;
    position: relative;
  }
  .upload-zone:hover, .upload-zone.drag-over {
    border-color: var(--accent);
    background: rgba(79,142,247,0.05);
  }
  .upload-zone input[type=file] {
    position: absolute; inset: 0; opacity: 0; cursor: pointer;
  }
  .upload-icon { font-size: 3rem; margin-bottom: 12px; }
  .upload-zone h3 { font-size: 1.1rem; margin-bottom: 6px; }
  .upload-zone p  { color: var(--muted); font-size: 0.85rem; }

  /* ── Controls ── */
  .controls {
    display: flex;
    gap: 12px;
    align-items: center;
    flex-wrap: wrap;
    margin-bottom: 32px;
  }
  .toggle-group {
    display: flex;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
  }
  .toggle-group label {
    padding: 10px 20px;
    cursor: pointer;
    font-size: 0.85rem;
    transition: all 0.15s;
    color: var(--muted);
  }
  .toggle-group input[type=radio] { display: none; }
  .toggle-group input:checked + label {
    background: var(--accent);
    color: white;
  }

  .btn {
    padding: 11px 28px;
    border-radius: 10px;
    border: none;
    font-size: 0.9rem;
    font-family: 'Inter', sans-serif;
    cursor: pointer;
    transition: all 0.15s;
    font-weight: 600;
  }
  .btn-primary {
    background: var(--accent);
    color: white;
  }
  .btn-primary:hover { background: #3a7ae0; transform: translateY(-1px); }
  .btn-primary:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }
  .btn-outline {
    background: transparent;
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .btn-outline:hover { border-color: var(--accent); color: var(--accent); }

  /* ── Results grid ── */
  .results {
    display: none;
    gap: 16px;
    margin-bottom: 32px;
  }
  .results.visible { display: grid; grid-template-columns: repeat(3, 1fr); }

  .result-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
  }
  .result-card .label {
    padding: 12px 16px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .label-rainy  { color: var(--warn); }
  .label-clean  { color: var(--accent2); }
  .label-orig   { color: var(--accent); }

  .result-card img {
    width: 100%;
    aspect-ratio: 1;
    object-fit: cover;
    display: block;
  }

  /* ── Metrics panel ── */
  .metrics-panel {
    display: none;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px;
    margin-bottom: 32px;
  }
  .metrics-panel.visible { display: block; }
  .metrics-panel h3 {
    font-family: 'Space Mono', monospace;
    font-size: 0.9rem;
    color: var(--muted);
    margin-bottom: 20px;
    letter-spacing: 0.08em;
  }
  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
  }
  .metric-item {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
  }
  .metric-item .name {
    font-size: 0.75rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 8px;
  }
  .metric-item .values {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .metric-val {
    font-family: 'Space Mono', monospace;
    font-size: 1rem;
    font-weight: 700;
  }
  .metric-val.before { color: var(--warn); }
  .metric-val.after  { color: var(--accent2); }
  .metric-arrow { color: var(--muted); font-size: 0.8rem; }
  .metric-gain {
    font-size: 0.75rem;
    padding: 2px 8px;
    border-radius: 20px;
    background: rgba(56,232,181,0.12);
    color: var(--accent2);
    font-family: 'Space Mono', monospace;
  }

  /* ── Loading overlay ── */
  .loading {
    display: none;
    text-align: center;
    padding: 40px;
    color: var(--muted);
  }
  .loading.visible { display: block; }
  .spinner {
    width: 40px; height: 40px;
    border: 3px solid var(--border);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    margin: 0 auto 16px;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* ── How it works ── */
  .how-it-works {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px 32px;
    margin-bottom: 32px;
  }
  .how-it-works h3 {
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    color: var(--muted);
    letter-spacing: 0.08em;
    margin-bottom: 20px;
  }
  .flow {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  .flow-step {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 20px;
    font-size: 0.82rem;
    text-align: center;
  }
  .flow-step .step-num {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: var(--accent);
    margin-bottom: 4px;
  }
  .flow-arrow { color: var(--muted); font-size: 1.2rem; }

  /* ── Footer ── */
  footer {
    text-align: center;
    padding: 24px;
    color: var(--muted);
    font-size: 0.8rem;
    border-top: 1px solid var(--border);
  }

  @media (max-width: 700px) {
    .results.visible { grid-template-columns: 1fr; }
    .metrics-grid    { grid-template-columns: 1fr; }
    .flow            { flex-direction: column; }
  }
</style>
</head>
<body>

<header>
  <h1>ID-CGAN // De-raining Demo</h1>
  <span class="badge">{{ model_label }}</span>
</header>

<main>
  <div class="subtitle">
    <h2>Image De-raining Using Conditional GAN</h2>
    <p>Upload any image · Add synthetic rain · Watch the Generator remove it</p>
    <br>
    <a class="paper-link" href="https://arxiv.org/abs/1701.05957" target="_blank">
      arXiv:1701.05957 · Zhang, Sindagi, Patel (2017)
    </a>
  </div>

  <!-- Upload -->
  <div class="upload-zone" id="uploadZone">
    <input type="file" id="fileInput" accept="image/*">
    <div class="upload-icon">🌧️</div>
    <h3>Drop an image here or click to upload</h3>
    <p>JPG, PNG, BMP · Any photo works · Max 10MB</p>
  </div>

  <!-- Controls -->
  <div class="controls">
    <div class="toggle-group">
      <input type="radio" name="mode" id="modeSynth" value="synth" checked>
      <label for="modeSynth">➕ Add Synthetic Rain</label>
      <input type="radio" name="mode" id="modeReal" value="real">
      <label for="modeReal">📷 Image is Already Rainy</label>
    </div>
    <button class="btn btn-primary" id="runBtn" disabled onclick="runModel()">
      ▶ Run De-raining
    </button>
    <button class="btn btn-outline" onclick="resetAll()">↺ Reset</button>
  </div>

  <!-- Loading -->
  <div class="loading" id="loading">
    <div class="spinner"></div>
    <p>Generator is processing...</p>
  </div>

  <!-- Results -->
  <div class="results" id="results">
    <div class="result-card">
      <div class="label label-rainy">🌧 Rainy Input</div>
      <img id="imgRainy" src="" alt="Rainy">
    </div>
    <div class="result-card">
      <div class="label label-clean">✨ De-rained Output</div>
      <img id="imgDerained" src="" alt="De-rained">
    </div>
    <div class="result-card">
      <div class="label label-orig">🖼 Original / Clean</div>
      <img id="imgOriginal" src="" alt="Original">
    </div>
  </div>

  <!-- Metrics -->
  <div class="metrics-panel" id="metricsPanel">
    <h3>// EVALUATION METRICS</h3>
    <div class="metrics-grid">
      <div class="metric-item">
        <div class="name">PSNR (dB) ↑ Higher is better</div>
        <div class="values">
          <span class="metric-val before" id="psnrBefore">—</span>
          <span class="metric-arrow">→</span>
          <span class="metric-val after"  id="psnrAfter">—</span>
          <span class="metric-gain"       id="psnrGain">—</span>
        </div>
      </div>
      <div class="metric-item">
        <div class="name">SSIM ↑ Higher is better</div>
        <div class="values">
          <span class="metric-val before" id="ssimBefore">—</span>
          <span class="metric-arrow">→</span>
          <span class="metric-val after"  id="ssimAfter">—</span>
          <span class="metric-gain"       id="ssimGain">—</span>
        </div>
      </div>
      <div class="metric-item">
        <div class="name">MAE (px) ↓ Lower is better</div>
        <div class="values">
          <span class="metric-val before" id="maeBefore">—</span>
          <span class="metric-arrow">→</span>
          <span class="metric-val after"  id="maeAfter">—</span>
        </div>
      </div>
    </div>
  </div>

  <!-- How it works -->
  <div class="how-it-works">
    <h3>// HOW IT WORKS — ID-CGAN PIPELINE</h3>
    <div class="flow">
      <div class="flow-step">
        <div class="step-num">INPUT</div>
        Rainy Image (x)
      </div>
      <span class="flow-arrow">→</span>
      <div class="flow-step">
        <div class="step-num">GENERATOR G</div>
        U-Net Encoder-Decoder<br>+ Skip Connections
      </div>
      <span class="flow-arrow">→</span>
      <div class="flow-step">
        <div class="step-num">OUTPUT</div>
        De-rained Image G(x)
      </div>
      <span class="flow-arrow">→</span>
      <div class="flow-step">
        <div class="step-num">DISCRIMINATOR D</div>
        PatchGAN<br>Real vs Fake?
      </div>
      <span class="flow-arrow">→</span>
      <div class="flow-step">
        <div class="step-num">LOSS</div>
        L = λ·L_GAN + L_MSE
      </div>
    </div>
  </div>
</main>

<footer>
  ID-CGAN · arXiv:1701.05957 · VIIT Pune · Dept. of E&TC Engineering · IVP SCE
</footer>

<script>
  let selectedFile = null;

  const uploadZone = document.getElementById('uploadZone');
  const fileInput  = document.getElementById('fileInput');
  const runBtn     = document.getElementById('runBtn');

  // Drag & drop
  uploadZone.addEventListener('dragover',  e => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
  uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
  uploadZone.addEventListener('drop', e => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) handleFile(file);
  });

  fileInput.addEventListener('change', e => {
    if (e.target.files[0]) handleFile(e.target.files[0]);
  });

  function handleFile(file) {
    selectedFile = file;
    runBtn.disabled = false;

    // Preview in upload zone
    const reader = new FileReader();
    reader.onload = ev => {
      uploadZone.innerHTML = `
        <img src="${ev.target.result}" style="max-height:180px;border-radius:8px;margin-bottom:10px;display:block;margin-left:auto;margin-right:auto;">
        <p style="color:var(--accent2);font-size:0.85rem;">✅ ${file.name} ready</p>
        <input type="file" id="fileInput" accept="image/*" style="position:absolute;inset:0;opacity:0;cursor:pointer;">
      `;
      document.getElementById('fileInput').addEventListener('change', e => {
        if (e.target.files[0]) handleFile(e.target.files[0]);
      });
    };
    reader.readAsDataURL(file);
  }

  async function runModel() {
    if (!selectedFile) return;

    const mode = document.querySelector('input[name=mode]:checked').value;

    document.getElementById('loading').classList.add('visible');
    document.getElementById('results').classList.remove('visible');
    document.getElementById('metricsPanel').classList.remove('visible');
    runBtn.disabled = true;

    const formData = new FormData();
    formData.append('image', selectedFile);
    formData.append('synth_rain', mode === 'synth' ? 'true' : 'false');

    try {
      const res = await fetch('/process', { method: 'POST', body: formData });
      const data = await res.json();

      if (data.error) { alert('Error: ' + data.error); return; }

      document.getElementById('imgRainy').src    = 'data:image/png;base64,' + data.rainy;
      document.getElementById('imgDerained').src = 'data:image/png;base64,' + data.derained;
      document.getElementById('imgOriginal').src = 'data:image/png;base64,' + data.original;

      const m = data.metrics;
      const fmt = (v, decimals, suffix='') => v == null ? 'N/A' : v.toFixed(decimals) + suffix;
      const fmtGain = (v, decimals, suffix='') => v == null ? 'N/A' : (v >= 0 ? '+' : '') + v.toFixed(decimals) + suffix;

      document.getElementById('psnrBefore').textContent = fmt(m.psnr_before, 2, ' dB');
      document.getElementById('psnrAfter').textContent  = fmt(m.psnr_after, 2, ' dB');
      document.getElementById('psnrGain').textContent   = fmtGain(m.psnr_gain, 2, ' dB');
      document.getElementById('ssimBefore').textContent = fmt(m.ssim_before, 4);
      document.getElementById('ssimAfter').textContent  = fmt(m.ssim_after, 4);
      document.getElementById('ssimGain').textContent   = fmtGain(m.ssim_gain, 4);
      document.getElementById('maeBefore').textContent  = fmt(m.mae_before, 1);
      document.getElementById('maeAfter').textContent   = fmt(m.mae_after, 1);

      document.getElementById('results').classList.add('visible');
      document.getElementById('metricsPanel').classList.add('visible');
    } catch (err) {
      alert('Something went wrong: ' + err.message);
    } finally {
      document.getElementById('loading').classList.remove('visible');
      runBtn.disabled = false;
    }
  }

  function resetAll() {
    selectedFile = null;
    runBtn.disabled = true;
    document.getElementById('results').classList.remove('visible');
    document.getElementById('metricsPanel').classList.remove('visible');
    location.reload();
  }
</script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML, model_label=MODEL_LABEL)


@app.route('/process', methods=['POST'])
def process():
    try:
        file       = request.files['image']
        synth_rain = request.form.get('synth_rain', 'true').lower() == 'true'

        pil_img = Image.open(file.stream).convert('RGB')
        original, rainy, derained, metrics = process_image(pil_img, synth_rain)

        safe_metrics = {k: safe_float(v) for k, v in metrics.items()}

        return jsonify({
            'original' : pil_to_b64(original),
            'rainy'    : pil_to_b64(rainy),
            'derained' : pil_to_b64(derained),
            'metrics'  : safe_metrics
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*50)
    print("  ID-CGAN De-raining Web Demo")
    print("  Open in browser: http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=False, host='0.0.0.0', port=5000)
