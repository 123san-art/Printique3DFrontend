# ==============================================================
# 🚀 app.py — Full Printique Backend (Fixed)
# ==============================================================

from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import os, json, torch, trimesh
from pathlib import Path
from PIL import Image, ImageEnhance, ImageOps
from shap_e.models.download import load_model, load_config
from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
from shap_e.diffusion.sample import sample_latents
from shap_e.util.notebooks import decode_latent_mesh

# ==============================================================
# 🔹 Flask setup
# ==============================================================
app = Flask(_name_, static_folder="static", template_folder="templates")
CORS(app)

OUT_DIR = Path("/content/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================================================
# 🔹 Load Shap-E models
# ==============================================================
print("🚀 Loading Shap-E models...")
xm = load_model("transmitter", device=DEVICE)
model_text = load_model("text300M", device=DEVICE)
model_image = load_model("image300M", device=DEVICE)
diffusion = diffusion_from_config(load_config("diffusion"))
print("✅ Shap-E models loaded.")

# ==============================================================
# 🔹 Utility
# ==============================================================
def preprocess_image(image_path, save_path="/content/preprocessed_input.png"):
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) / 2, (h - s) / 2
    img = img.crop((left, top, left + s, top + s)).resize((512, 512))
    img = ImageEnhance.Contrast(img).enhance(1.2)
    img = ImageEnhance.Brightness(img).enhance(1.1)
    img = ImageOps.equalize(img)
    img.save(save_path)
    return save_path


def generate_mesh(prompt, image=None, model_type="text"):
    model_to_use = model_text if model_type == "text" else model_image
    model_kwargs = {"texts": [prompt]}
    if image:
        model_kwargs["images"] = [image]

    latents = sample_latents(
        batch_size=1,
        model=model_to_use,
        diffusion=diffusion,
        guidance_scale=15.0,
        model_kwargs=model_kwargs,
        clip_denoised=True,
        use_fp16=torch.cuda.is_available(),
        use_karras=True,
        karras_steps=64,
        sigma_min=1e-3,
        sigma_max=160,
        s_churn=0,
    )
    tri_mesh = decode_latent_mesh(xm, latents[0]).tri_mesh()
    mesh = trimesh.Trimesh(vertices=tri_mesh.verts, faces=tri_mesh.faces, process=False)

    ply_path = OUT_DIR / "generated_model.ply"
    mesh.export(ply_path)
    return str(ply_path)


# ==============================================================
# 🔹 Routes
# ==============================================================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate():
    if "image" in request.files:
        image_file = request.files["image"]
        image_path = f"/content/{image_file.filename}"
        image_file.save(image_path)
        image = Image.open(preprocess_image(image_path))
        prompt = request.form.get("text_prompt", "a simple 3D object")
        model_type = "image"
    else:
        prompt = request.form.get("text_prompt", "a simple 3D object")
        image = None
        model_type = "text"

    ply_path = generate_mesh(prompt, image=image, model_type=model_type)
    model_url = f"/download/{Path(ply_path).name}"
    return jsonify({"model_url": model_url})


@app.route("/download/<filename>")
def download(filename):
    path = OUT_DIR / filename
    if not path.exists():
        return "File not found", 404
    return send_file(path, as_attachment=False)


if _name_ == "_main_":
    app.run(host="0.0.0.0",port=5000)
