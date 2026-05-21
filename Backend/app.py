import os
import io
import traceback
from flask import Flask, request, jsonify, send_file, send_from_directory
from PIL import Image, ImageFilter, ImageEnhance
import torch
import math
import numpy as np
from torchvision import transforms
import scipy.signal

try:
    from model import HybridTransformer
    MODEL_DEFINED = True
except Exception as e:
    print(f"❌ Cannot import HybridTransformer: {e}")
    traceback.print_exc()
    MODEL_DEFINED = False

BACKEND_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)

app = Flask(__name__, static_folder=PROJECT_ROOT, static_url_path='')
MODEL_PATH = os.path.join(BACKEND_DIR, 'deblur_best_model_1.pth')
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model              = None
MODEL_LOAD_SUCCESS = False


def load_model():
    global model, MODEL_LOAD_SUCCESS
    if not MODEL_DEFINED:
        return
    print(f"Loading HybridTransformer on {DEVICE} ...")
    try:
        temp_model = HybridTransformer(embedding_dim=256)
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        temp_model.load_state_dict(state_dict, strict=True)
        model = temp_model.to(DEVICE).eval()
        MODEL_LOAD_SUCCESS = True
        print(f"✅ Model loaded successfully on [{DEVICE}]")
    except Exception as e:
        print(f"❌ Model load failed: {e}")
        traceback.print_exc()

load_model()


def run_model_once(tensor):
    with torch.no_grad():
        out = model(tensor)
    return out.clamp(0, 1)


def process_image(img: Image.Image, iterations: int = 1) -> Image.Image:
    """Run model only — no post-processing filters that cause artifacts."""
    original_w, original_h = img.size

    target_h   = math.ceil(original_h / 32) * 32
    target_w   = math.ceil(original_w / 32) * 32
    pad_top    = (target_h - original_h) // 2
    pad_bottom = target_h - original_h - pad_top
    pad_left   = (target_w - original_w) // 2
    pad_right  = target_w - original_w - pad_left

    to_tensor = transforms.Compose([
        transforms.Pad((pad_left, pad_top, pad_right, pad_bottom), fill=0),
        transforms.ToTensor(),
    ])

    tensor = to_tensor(img).unsqueeze(0).to(DEVICE)

    for _ in range(iterations):
        tensor = run_model_once(tensor)

    tensor = tensor[:, :,
                    pad_top  : pad_top  + original_h,
                    pad_left : pad_left + original_w]

    return transforms.ToPILImage()(tensor.squeeze(0).cpu().clamp(0, 1))


@app.route('/')
def index():
    return send_from_directory(PROJECT_ROOT, 'index.html')


@app.route('/deblur', methods=['POST'])
def deblur():
    if not MODEL_LOAD_SUCCESS or model is None:
        return jsonify({'error': 'Model not loaded.'}), 503

    if 'image' not in request.files:
        return jsonify({'error': "Missing 'image' field."}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected.'}), 400

    try:
        iterations = int(request.form.get('iterations', 1))
        iterations = max(1, min(iterations, 5))
    except ValueError:
        iterations = 1

    try:
        img    = Image.open(file.stream).convert("RGB")
        result = process_image(img, iterations=iterations)
        buf = io.BytesIO()
        result.save(buf, format="PNG")
        buf.seek(0)
        return send_file(buf, mimetype='image/png')
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)