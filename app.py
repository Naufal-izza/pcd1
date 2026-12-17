import io
from collections import Counter
from pathlib import Path
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

st.set_page_config(page_title="Deteksi Penyakit Daun Tomat", page_icon="🍅", layout="wide")

st.markdown(
    """<style>
.stApp { background-color: #fcfdfb; color: #1a2b1e; }
[data-testid="stSidebar"] { background-color: #edf6ef; border-right: 1px solid #c5e1cb; }
.tomato-banner {
    background: linear-gradient(120deg, #b8281c 0%, #d93829 52%, #22703d 100%);
    padding: 1.4rem 1.8rem;
    border-radius: 14px;
    margin-bottom: 1.1rem;
    box-shadow: 0 6px 18px rgba(184, 40, 28, 0.14);
}
.tomato-banner h1 { color: #ffffff !important; margin: 0 0 0.25rem 0; font-size: 1.85rem; }
.tomato-banner p { color: #f4faf5 !important; margin: 0; font-size: 0.95rem; }
[data-testid="stMetric"] {
    background-color: #ffffff;
    border: 1px solid #c5e1cb;
    border-left: 5px solid #22703d;
    border-radius: 10px;
    padding: 12px 16px;
}
[data-testid="stMetricLabel"] { color: #22703d !important; font-weight: 600; }
[data-testid="stMetricValue"] { color: #b8281c !important; }
[data-testid="stFileUploaderDropzone"] {
    background-color: #f4faf5;
    border: 1.5px dashed #22703d;
    border-radius: 10px;
}
.stDownloadButton > button {
    background-color: #d93829;
    color: #ffffff;
    border: none;
    border-radius: 8px;
}
.stDownloadButton > button:hover { background-color: #b8281c; color: #ffffff; }
h2, h3 { color: #184f2b; }
</style>""",
    unsafe_allow_html=True,
)

MODEL_PATH = Path(__file__).parent / "best.pt"

INFO_PENYAKIT = {
    "late blight": "Bercak basah cokelat kehitaman yang cepat melebar. Pangkas daun sakit dan kurangi kelembapan.",
    "early blight": "Bercak cokelat berbentuk lingkaran konsentris pada daun tua. Buang daun bawah dan jaga jarak tanam.",
    "bacterial spot": "Bintik kecil hitam/cokelat basah pada daun. Hindari menyiram daun dan sterilkan alat pangkas.",
    "leaf mold": "Bercak kuning di atas daun dan jamur zaitun di bawahnya. Perbaiki sirkulasi udara.",
    "septoria": "Bercak bulat kecil berpusat abu-abu bertepi cokelat. Bersihkan sisa daun gugur dan siram ke akar.",
    "target spot": "Bercak cokelat berpola cincin samar. Jaga ventilasi dan buang daun yang terinfeksi berat.",
    "spider mite": "Bintik kuning halus akibat tungau. Semprot bagian bawah daun dengan air atau minyak nimba.",
    "yellow leaf curl": "Daun menggulung dan menguning akibat virus dari kutu kebul. Kendalikan hama dan pisahkan tanaman sakit.",
    "mosaic": "Pola belang hijau muda-tua akibat virus. Sterilkan alat kebun dan pisahkan tanaman terinfeksi.",
    "leaf miner": "Garis putih berkelok akibat larva penggorok daun. Petik daun parah dan pasang perangkap kuning.",
    "healthy": "Daun tampak sehat tanpa gejala penyakit. Pertahankan penyiraman dan pemupukan rutin.",
}

def cari_info(label):
    teks = label.lower().replace("_", " ")
    for kunci, desc in INFO_PENYAKIT.items():
        if kunci in teks or kunci.replace(" ", "") in teks.replace(" ", ""):
            return desc
    return "Periksa kondisi fisik daun secara langsung dan pisahkan jika gejala mulai menyebar."

def gambar_kotak(img, boxes, names):
    w, h = img.size
    pad = 36
    canvas = Image.new("RGB", (w + pad * 2, h + pad * 2), "white")
    canvas.paste(img, (pad, pad))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=max(14, min(22, w // 32)))
    except TypeError:
        font = ImageFont.load_default()

    for coords, cls_id, score in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
        label = str(names[int(cls_id)])
        teks = f"{label} {float(score) * 100:.1f}%"
        warna = "#22703d" if ("healthy" in label.lower() or "sehat" in label.lower()) else "#d93829"
        x1, y1, x2, y2 = [int(v) + pad for v in coords]
        draw.rectangle([x1, y1, x2, y2], outline=warna, width=4)
        bbox = draw.textbbox((0, 0), teks, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        lx = max(2, min(x1, canvas.width - tw - 14))
        ly = max(2, y1 - th - 10)
        draw.rectangle([lx, ly, lx + tw + 10, ly + th + 6], fill=warna)
        draw.text((lx + 5, ly + 3 - bbox[1]), teks, fill="white", font=font)
    return canvas

@st.cache_resource
def load_model(path):
    return YOLO(path)

if not MODEL_PATH.exists():
    st.error("File `best.pt` tidak ditemukan satu folder dengan `app.py`.")
    st.stop()

model = load_model(str(MODEL_PATH))
daftar_kelas = list(model.names.values())

st.markdown(
    '<div class="tomato-banner">'
    "<h1>🍅 Deteksi Penyakit Daun Tomat</h1>"
    "<p>Model: YOLOv8s (CSPDarknet) • 100 Epoch • Pengolahan Citra Digital</p>"
    "</div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("🌿 Pengaturan")
    conf = st.slider("Confidence Threshold", 0.10, 0.95, 0.25, 0.05)
    st.divider()
    st.write(f"**Jumlah kelas:** {len(daftar_kelas)}")
    with st.expander("Daftar kelas model"):
        st.write("\n".join(f"- `{k}`" for k in daftar_kelas))

uploaded = st.file_uploader("Upload foto daun tomat", type=["jpg", "jpeg", "png", "webp"])

if uploaded is None:
    st.info("Upload foto daun tomat yang jelas dan terang untuk mulai mendeteksi.")
else:
    image = Image.open(uploaded).convert("RGB")
    with st.spinner("Mendeteksi..."):
        boxes = model.predict(source=image, conf=conf, verbose=False)[0].boxes
        has_det = boxes is not None and len(boxes) > 0
        hasil_img = gambar_kotak(image, boxes, model.names) if has_det else image

    labels = [str(model.names[int(c)]) for c in boxes.cls.tolist()] if has_det else []
    confs = [float(s) * 100 for s in boxes.conf.tolist()] if has_det else []
    is_sehat = has_det and all("healthy" in l.lower() or "sehat" in l.lower() for l in labels)

    m1, m2, m3 = st.columns(3)
    m1.metric("Status", "Sehat" if is_sehat else ("Terindikasi Penyakit" if has_det else "Tidak Terdeteksi"))
    m2.metric("Jumlah Area", len(labels))
    m3.metric("Confidence Tertinggi", f"{max(confs):.1f}%" if confs else "-")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Gambar Asli")
        st.image(image)
    with col2:
        st.subheader("Hasil Deteksi")
        st.image(hasil_img)

    if has_det:
        buf = io.BytesIO()
        hasil_img.save(buf, format="PNG")
        st.download_button("Download Hasil (.png)", buf.getvalue(), "hasil_deteksi.png", "image/png")

        st.subheader("Detail & Penanganan")
        st.dataframe([{"Kelas": l, "Confidence (%)": round(c, 2)} for l, c in zip(labels, confs)], hide_index=True)
        for lbl, jml in Counter(labels).items():
            if "healthy" in lbl.lower() or "sehat" in lbl.lower():
                st.success(f"**{lbl}** ({jml} area): {cari_info(lbl)}")
            else:
                st.error(f"**{lbl}** ({jml} area): {cari_info(lbl)}")
    else:
        st.info("Belum ada deteksi di threshold ini. Coba turunkan slider di sidebar.")
