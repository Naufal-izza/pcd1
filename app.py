import streamlit as st
from PIL import Image
from ultralytics import YOLO
from collections import Counter
from pathlib import Path

st.set_page_config(
    page_title="Deteksi Penyakit Daun Tomat",
    page_icon="🍅",
    layout="centered",
)
st.title("Deteksi Penyakit Daun Tomat")
st.caption("Model: YOLOv8s (CSPDarknet) - 100 Epoch")

MODEL_PATH = Path(__file__).parent / "best.pt"

@st.cache_resource
def load_model(path: str):
    return YOLO(path)

if not MODEL_PATH.exists():
    st.error(
        f"File model tidak ditemukan di `{MODEL_PATH}`. "
        "Pastikan `best.pt` berada satu folder dengan `app.py`."
    )
    st.stop()

model = load_model(str(MODEL_PATH))

conf_threshold = st.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.25,
    step=0.05,
)
uploaded_file = st.file_uploader(
    "Upload foto daun tomat",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Gambar Asli")
        st.image(image)

    with st.spinner("Mendeteksi penyakit..."):
        results = model.predict(source=image, conf=conf_threshold, verbose=False)
        result = results[0]
        # result.plot() menghasilkan BGR, dibalik ke RGB
        annotated_rgb = result.plot()[:, :, ::-1]

    with col2:
        st.subheader("Hasil Deteksi")
        st.image(annotated_rgb)

    boxes = result.boxes
    if boxes is not None and len(boxes) > 0:
        st.subheader("Ringkasan Deteksi")
        labels = [model.names[int(cls_id)] for cls_id in boxes.cls.tolist()]
        for label, count in Counter(labels).items():
            st.write(f"- **{label}**: {count} area terdeteksi")

        st.subheader("Detail Confidence")
        rows = [
            {
                "Kelas": model.names[int(c)],
                "Confidence": f"{float(s) * 100:.2f}%",
            }
            for c, s in zip(boxes.cls.tolist(), boxes.conf.tolist())
        ]
        st.dataframe(rows)
    else:
        st.info(
            "Tidak ada penyakit yang terdeteksi pada threshold ini. "
            "Coba turunkan nilai slider."
        )