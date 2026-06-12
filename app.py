"""
DreamForge AI Image Studio — Flask Backend
Wraps Stable Diffusion v1.5 (or any HuggingFace SD model) with a REST API
that the DreamForge frontend connects to.
"""

import os
import gc
import io
import uuid
import base64
import random
import logging
from datetime import datetime
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ─── App Setup ────────────────────────────────────────────────────────────────
app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

OUTPUT_DIR = Path("static/generated")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Global Pipeline (lazy-loaded on first request) ──────────────────────────
pipe = None
DEVICE = None
DTYPE = None
MODEL_LOADED = False
LOAD_ERROR = None

RANDOM_PROMPTS = [
    "A cyberpunk city at midnight, neon reflections on wet streets, cinematic lighting, 8k ultra detailed",
    "An ancient dragon made of crystallized light, floating above misty mountains, fantasy art, highly detailed",
    "A lone astronaut sitting on the edge of a crater on Mars, Earth visible in the sky, photorealistic",
    "A futuristic laboratory filled with glowing potions and AI robots, steampunk meets sci-fi",
    "An enchanted forest at golden hour, giant glowing mushrooms, magical creatures, Studio Ghibli style",
    "A mechanical whale breaching from a storm-tossed neon ocean, concept art, epic scale",
    "Portrait of a warrior queen in obsidian armor, fierce expression, dramatic rim lighting, oil painting",
    "A tiny village inside a giant snow globe, swirling blizzard, cozy warm lights inside, magical realism",
    "Deep sea bioluminescent creatures surrounding a sunken spaceship, otherworldly, ultra detailed",
    "A time traveler's study filled with clocks from every era, warm amber light, photorealistic detail",
]


def load_pipeline():
    """Lazy-load the Stable Diffusion pipeline on first generation request."""
    global pipe, DEVICE, DTYPE, MODEL_LOADED, LOAD_ERROR

    if MODEL_LOADED:
        return True, None
    if LOAD_ERROR:
        return False, LOAD_ERROR

    try:
        import torch
        from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        DTYPE  = torch.float16 if DEVICE == "cuda" else torch.float32

        log.info(f"Loading SD pipeline on {DEVICE.upper()} ({DTYPE}) …")

        MODEL_ID = os.environ.get("SD_MODEL_ID", "runwayml/stable-diffusion-v1-5")

        pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=DTYPE,
            safety_checker=None,      # disable for speed; re-enable for production
            requires_safety_checker=False,
        )
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            algorithm_type="dpmsolver++",
            use_karras_sigmas=True,
        )
        pipe = pipe.to(DEVICE)

        # Memory optimisations
        pipe.enable_vae_slicing()
        try:
            pipe.enable_xformers_memory_efficient_attention()
            log.info("xformers memory-efficient attention enabled ✓")
        except Exception:
            pipe.enable_attention_slicing()
            log.info("Attention slicing enabled ✓ (xformers not available)")

        MODEL_LOADED = True
        log.info("Pipeline ready ✓")
        return True, None

    except Exception as exc:
        LOAD_ERROR = str(exc)
        log.error(f"Pipeline load failed: {exc}")
        return False, LOAD_ERROR


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    """Health-check: returns GPU info and model status."""
    try:
        import torch
        gpu_available = torch.cuda.is_available()
        gpu_name      = torch.cuda.get_device_name(0) if gpu_available else "CPU"
        vram_total    = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if gpu_available else 0
        vram_free     = round(torch.cuda.memory_reserved(0) / 1e9, 1) if gpu_available else 0
    except ImportError:
        gpu_available = False
        gpu_name      = "torch not installed"
        vram_total    = 0
        vram_free     = 0

    return jsonify({
        "status":        "ok",
        "model_loaded":  MODEL_LOADED,
        "load_error":    LOAD_ERROR,
        "device":        gpu_name,
        "gpu_available": gpu_available,
        "vram_total_gb": vram_total,
        "vram_free_gb":  vram_free,
    })


@app.route("/api/generate", methods=["POST"])
def api_generate():
    """
    POST /api/generate
    Body (JSON):
      prompt          str   required
      negative_prompt str   optional  default ""
      steps           int   1–50      default 20
      guidance_scale  float 1–20      default 7.5
      seed            int   -1=random default -1
      width           int   256–1024  default 512
      height          int   256–1024  default 512
      num_images      int   1–4       default 1
    Returns:
      { images: [{ id, url, seed, timestamp }], meta: {...} }
    """
    ok, err = load_pipeline()
    if not ok:
        return jsonify({"error": f"Model not loaded: {err}"}), 503

    data = request.get_json(force=True, silent=True) or {}

    prompt          = str(data.get("prompt", "")).strip()
    negative_prompt = str(data.get("negative_prompt", "blurry, low quality, deformed, ugly")).strip()
    steps           = max(1,  min(50,   int(data.get("steps",          20))))
    guidance_scale  = max(1.0, min(20.0, float(data.get("guidance_scale", 7.5))))
    seed            = int(data.get("seed", -1))
    width           = max(256, min(1024,  int(data.get("width",  512))))  # round to 64
    height          = max(256, min(1024,  int(data.get("height", 512))))
    num_images      = max(1,  min(4,     int(data.get("num_images", 1))))

    # Snap to multiples of 64 (SD requirement)
    width  = (width  // 64) * 64
    height = (height // 64) * 64

    if not prompt:
        return jsonify({"error": "prompt is required"}), 400

    if seed == -1:
        seed = random.randint(0, 2**32 - 1)

    log.info(f"Generating {num_images}x image | steps={steps} cfg={guidance_scale} seed={seed}")
    log.info(f"Prompt: {prompt[:80]}…")

    try:
        import torch

        generators = [
            torch.Generator(DEVICE).manual_seed(seed + i)
            for i in range(num_images)
        ]

        result = pipe(
            prompt              = [prompt] * num_images,
            negative_prompt     = [negative_prompt] * num_images,
            generator           = generators,
            num_inference_steps = steps,
            guidance_scale      = guidance_scale,
            width               = width,
            height              = height,
        )

        images_out = []
        for i, img in enumerate(result.images):
            img_id   = str(uuid.uuid4())[:8]
            filename = f"{img_id}.png"
            filepath = OUTPUT_DIR / filename
            img.save(filepath, format="PNG")

            images_out.append({
                "id":        img_id,
                "url":       f"/static/generated/{filename}",
                "seed":      seed + i,
                "timestamp": datetime.utcnow().isoformat(),
            })

        # Free VRAM cache after generation
        if DEVICE == "cuda":
            import torch
            torch.cuda.empty_cache()
        gc.collect()

        return jsonify({
            "images": images_out,
            "meta": {
                "prompt":          prompt,
                "negative_prompt": negative_prompt,
                "steps":           steps,
                "guidance_scale":  guidance_scale,
                "width":           width,
                "height":          height,
                "device":          DEVICE,
            }
        })

    except Exception as exc:
        log.error(f"Generation error: {exc}")
        return jsonify({"error": str(exc)}), 500


@app.route("/api/random_prompt")
def api_random_prompt():
    """Return a random curated prompt."""
    return jsonify({"prompt": random.choice(RANDOM_PROMPTS)})


@app.route("/api/history")
def api_history():
    """Return list of previously generated images (newest first)."""
    files = sorted(OUTPUT_DIR.glob("*.png"), key=os.path.getmtime, reverse=True)
    history = []
    for f in files[:50]:   # cap at 50
        stat = f.stat()
        history.append({
            "id":        f.stem,
            "url":       f"/static/generated/{f.name}",
            "timestamp": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "size_kb":   round(stat.st_size / 1024, 1),
        })
    return jsonify({"history": history})


@app.route("/api/delete/<image_id>", methods=["DELETE"])
def api_delete(image_id):
    """Delete a generated image by its id."""
    # Sanitise: only alphanumeric + hyphens allowed in id
    safe_id = "".join(c for c in image_id if c.isalnum() or c == "-")
    filepath = OUTPUT_DIR / f"{safe_id}.png"
    if filepath.exists():
        filepath.unlink()
        return jsonify({"deleted": safe_id})
    return jsonify({"error": "not found"}), 404


@app.route("/static/generated/<path:filename>")
def serve_generated(filename):
    return send_from_directory(OUTPUT_DIR, filename)


# ─── Entrypoint ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info(f"DreamForge backend starting on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
