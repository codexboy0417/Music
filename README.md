# 🔮 DreamForge AI — Full-Stack Image Studio

A cyberpunk-themed AI image generation studio powered by **Stable Diffusion v1.5** and a **Flask** backend, with a fully wired cyberpunk frontend.

---

## 📁 Project Structure

```
dreamforge_app/
├── app.py                  ← Flask backend (API + server)
├── requirements.txt        ← Python dependencies
├── templates/
│   └── index.html          ← Full frontend (all features wired)
├── static/
│   └── generated/          ← Generated images saved here (auto-created)
└── README.md               ← This file
```

---

## 🖥️ Run Locally in VS Code

### Step 1 — Prerequisites
- Python 3.10+ installed
- VS Code with the **Python extension**
- A GPU with CUDA (strongly recommended) OR you can run on CPU (very slow)

### Step 2 — Create a Virtual Environment
Open VS Code terminal (`Ctrl+` ` `) and run:

```bash
# Create venv
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

> ⚠️ **PyTorch Note:** For GPU support, install the CUDA-enabled build first:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```
> Then run `pip install -r requirements.txt`

### Step 4 — Run the App
```bash
python app.py
```

Open your browser at: **http://localhost:5000**

The **first image generation** will download the SD v1.5 model (~4GB) from HuggingFace automatically — this is a one-time download.

### Step 5 — VS Code Launch Config (optional)
Create `.vscode/launch.json`:
```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "DreamForge Backend",
      "type": "python",
      "request": "launch",
      "program": "${workspaceFolder}/app.py",
      "env": { "FLASK_ENV": "development" },
      "console": "integratedTerminal"
    }
  ]
}
```
Then press **F5** to run.

---

## ⚙️ Environment Variables (optional)

| Variable       | Default                                  | Description                              |
|----------------|------------------------------------------|------------------------------------------|
| `SD_MODEL_ID`  | `runwayml/stable-diffusion-v1-5`         | HuggingFace model ID to use              |
| `PORT`         | `5000`                                   | Port the Flask server listens on         |

Example:
```bash
SD_MODEL_ID=stabilityai/stable-diffusion-2-1 python app.py
```

---

## 🌐 Free Deployment Options

### Option A — Google Colab (Easiest, Free GPU!)
1. Upload this project folder to Google Drive
2. In a Colab notebook (GPU runtime):
```python
!pip install flask flask-cors pyngrok diffusers transformers accelerate torch safetensors pillow scipy ftfy
from pyngrok import ngrok
import subprocess, threading

def run():
    subprocess.run(["python", "/content/drive/MyDrive/dreamforge_app/app.py"])

threading.Thread(target=run).start()

import time; time.sleep(5)
tunnel = ngrok.connect(5000)
print("🔮 DreamForge URL:", tunnel.public_url)
```
3. Share the ngrok URL — it's your live app with free T4 GPU!

---

### Option B — Hugging Face Spaces (Free, Persistent)
1. Create a [HuggingFace Space](https://huggingface.co/new-space)
2. Choose **Docker** SDK
3. Create a `Dockerfile`:
```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 7860
ENV PORT=7860
CMD ["python", "app.py"]
```
4. Push your files. HF Spaces gives you **free CPU** (slow) or **paid GPU**.
5. Your app URL: `https://huggingface.co/spaces/YOUR_USERNAME/dreamforge`

---

### Option C — Render.com (Free Tier, CPU)
1. Push your project to a **GitHub repo**
2. Go to [render.com](https://render.com) → New → Web Service
3. Connect your GitHub repo
4. Settings:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT`
   - **Free tier:** CPU only (slow generation, but works)
5. Add environment variable `SD_MODEL_ID` = your chosen model

---

### Option D — RunPod / Vast.ai (Cheap GPU Cloud)
For fast GPU generation at low cost:
1. Rent a GPU pod (A5000/3090 ~$0.20/hr)
2. Upload files, run `python app.py`
3. Expose port 5000 — done!

---

## 🎮 Frontend Features

| Feature | Status | Description |
|---------|--------|-------------|
| Prompt input | ✅ Connected | Sends to SD pipeline |
| Negative prompt | ✅ Connected | Passed to pipeline |
| Style chips | ✅ Connected | Appends to prompt |
| Steps slider | ✅ Connected | Controls inference steps |
| Guidance scale | ✅ Connected | CFG scale |
| Seed control | ✅ Connected | Reproducible generation |
| Dimension select | ✅ Connected | 512/768 image sizes |
| Batch generation | ✅ Connected | 1–4 images at once |
| Surprise Me | ✅ Connected | Random prompt from API |
| History panel | ✅ Connected | Lists saved images |
| Download image | ✅ Connected | Direct PNG download |
| Zoom overlay | ✅ Connected | Fullscreen view |
| Copy prompt | ✅ Connected | Clipboard copy |
| Rerun with seed | ✅ Connected | Lock seed, re-generate |
| Delete history | ✅ Connected | Removes from disk |
| Canvas mode | ✅ Working | Drag-and-arrange images |
| 3D tilt drag | ✅ Working | Mouse-drag 3D effect |
| Floating toolbar | ✅ Working | Hover toolbar on image |
| Particle system | ✅ Working | Mouse-interactive bg |
| Status indicator | ✅ Connected | GPU/CPU status |
| Keyboard shortcut | ✅ Working | Ctrl+Enter to generate |
| Toast notifications | ✅ Working | Success/error alerts |

---

## 📝 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Main UI |
| GET | `/api/status` | GPU/model status |
| POST | `/api/generate` | Generate image(s) |
| GET | `/api/random_prompt` | Get random prompt |
| GET | `/api/history` | List past generations |
| DELETE | `/api/delete/<id>` | Delete an image |
| GET | `/static/generated/<file>` | Serve image file |
