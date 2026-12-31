"""Streamlit demo: score one patch of an uploaded CT slice."""
import json
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw

from preprocessing import crop_patch, hu_image, normalize_ct

HERE = Path(__file__).parent


@st.cache_resource
def load():
    from tensorflow import keras
    model = keras.models.load_model(HERE / "models" / "model.keras")
    cfg = json.loads((HERE / "models" / "model_config.json").read_text())
    return model, cfg


st.title("Lung CT nodule patch classifier")
st.warning("Student project, not a medical device. It does not diagnose cancer. "
           "Upload only public, de-identified scans.")

if not (HERE / "models" / "model.keras").exists():
    st.error("No model found. Run the notebook, then add the models folder to the repository.")
    st.stop()
model, cfg = load()

upload = st.file_uploader("CT slice (DICOM)")
if upload is None:
    st.stop()
try:
    image = normalize_ct(hu_image(upload), cfg["hu_center"], cfg["hu_width"])
except Exception:
    st.error("Could not read this file as a DICOM image.")
    st.stop()

if image.ndim != 2:
    st.error("Please upload a single CT slice, not a SEG or colour file.")
    st.stop()
h, w = image.shape
size = cfg["patch_size"]
x = st.slider("X (column)", 0, w - 1, w // 2)
y = st.slider("Y (row)", 0, h - 1, h // 2)

view = Image.fromarray((image * 255).astype("uint8")).convert("RGB")
ImageDraw.Draw(view).rectangle(
    [x - size // 2, y - size // 2, x + size // 2, y + size // 2], outline=(255, 60, 60), width=2)
patch = crop_patch(image, x, y, size)

left, right = st.columns([3, 1])
left.image(view, caption="Selected region", width="stretch")
right.image(patch, caption="Model input", clamp=True, width="stretch")

score = float(model.predict(patch[None, ..., None], verbose=0)[0, 0])
right.metric("Nodule score", f"{score:.2f}")
right.write("Above threshold" if score >= cfg["threshold"] else "Below threshold")
right.caption(f"Threshold {cfg['threshold']:.2f}. The score is not a calibrated probability.")

m = cfg["test_metrics"]
with st.expander("How well was this model tested?"):
    st.write(f"{m['n']} test patches from {cfg['test_patients']} patient(s).")
    st.json(m)
