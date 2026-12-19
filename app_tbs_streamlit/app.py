import gc
import hashlib
import io
import os
from datetime import datetime

import cv2
import gdown
import keras
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras import layers

# =====================================================================
# 1. KONFIGURASI
# =====================================================================
st.set_page_config(
    page_title="SawitScan - Klasifikasi Kematangan TBS Sawit",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="collapsed",
)

tf.config.set_visible_devices([], "GPU")

DRIVE_FILE_ID = "1qBOpW704HxPfnD8QLULZf0uc0GMyZsM4"
MODEL_PATH = "best_efficientnet_b4_cbam_clean.h5"
IMG_SIZE = 380
MAX_SIDE = 1280  # gambar upload diperkecil dulu agar pemrosesan cepat
CLASS_NAMES = ["Busuk", "Matang", "Mentah", "Terlalu masak"]
PAGES = ["Beranda", "Klasifikasi", "Riwayat", "Panduan"]

CLASS_INFO = {
    "Mentah": {
        "color": "#15803d",
        "desc": "Belum mencapai kematangan, warna dominan hitam/ungu tua.",
        "note": "Buah belum matang sempurna. Tunda pemanenan.",
    },
    "Matang": {
        "color": "#b45309",
        "desc": "Warna merah-oranye merata, berondolan mulai lepas.",
        "note": "Kondisi matang optimal untuk dipanen dan diolah.",
    },
    "Terlalu masak": {
        "color": "#92400e",
        "desc": "Melewati batas optimal, banyak berondolan lepas.",
        "note": "Melewati batas kematangan optimal. Segera olah.",
    },
    "Busuk": {
        "color": "#b91c1c",
        "desc": "Kualitas menurun, tampak membusuk atau berjamur.",
        "note": "Kualitas menurun, kadar asam lemak bebas (ALB) tinggi.",
    },
}

st.session_state.setdefault("nav", "Beranda")
st.session_state.setdefault("history", [])
st.session_state.setdefault("seen", set())


def go(page):
    st.session_state.nav = page


def html(block):
    return "".join(line.strip() for line in block.splitlines())


# =====================================================================
# 2. CSS (simpel, profesional, terbaca jelas di HP)
# =====================================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root { color-scheme: light only; }
html, body, .stApp, [data-testid="stAppViewContainer"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    background: #faf8f2 !important;
    color: #1f2d26 !important;
    -webkit-text-size-adjust: 100%;
    -webkit-font-smoothing: antialiased;
}
#MainMenu, footer, header, [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }
.block-container { max-width: 1100px; padding: 1.2rem 1.2rem 3rem 1.2rem; }

/* teks selalu gelap & tegas (tidak pudar di HP / mode gelap) */
.stMarkdown p, .stMarkdown li, .stMarkdown span, label, [data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] p { color: #1f2d26 !important; opacity: 1 !important; }
[data-testid="stCaptionContainer"], .stCaption, small { color: #4b5d52 !important; opacity: 1 !important; }
h1, h2, h3, h4 { color: #0f3d2a !important; font-weight: 800 !important; letter-spacing: -.01em; }

/* header & navigasi */
.brand { display:flex; align-items:center; gap:12px; padding:4px 0; }
.brand .logo { width:42px; height:42px; border-radius:11px; background:#0f3d2a; display:flex; align-items:center; justify-content:center; font-size:1.3rem; border:2px solid #c9a227; }
.brand b { font-size:1.2rem; color:#0f3d2a; display:block; line-height:1.1; font-weight:800; }
.brand small { color:#4b5d52 !important; font-size:.72rem; }
div[role="radiogroup"] { gap:4px; justify-content:flex-end; flex-wrap:wrap; }
div[role="radiogroup"] label { padding:7px 16px; border-radius:999px; cursor:pointer; }
div[role="radiogroup"] label > div:first-child { display:none; }
div[role="radiogroup"] label p { color:#1f2d26 !important; font-weight:600; font-size:.9rem; }
div[role="radiogroup"] label:has(input:checked) { background:#0f3d2a; }
div[role="radiogroup"] label:has(input:checked) p { color:#f4dd8a !important; }
.navline { height:1px; background:#e4dcc0; margin:8px 0 24px 0; }

/* hero */
.tag { display:inline-block; font-size:.72rem; font-weight:700; letter-spacing:1px; color:#6b5200 !important; background:#f3e6b0; padding:5px 12px; border-radius:999px; margin-bottom:14px; }
.hero-h { font-size:clamp(1.9rem, 5.5vw, 2.9rem); line-height:1.15; color:#0f3d2a; margin:0 0 14px 0; font-weight:800; }
.lead { color:#2f4238 !important; font-size:1.02rem; line-height:1.7; max-width:560px; }

/* kartu */
.panel { background:#fff; border:1px solid #e4dcc0; border-radius:16px; padding:18px 20px; margin-bottom:10px; }
.k { font-size:.72rem; font-weight:700; letter-spacing:.8px; text-transform:uppercase; color:#6b5200 !important; }
.big { font-size:1.8rem; font-weight:800; color:#0f3d2a !important; margin:4px 0 8px 0; line-height:1.15; }
.chip { display:inline-block; color:#fff !important; font-size:.78rem; font-weight:600; padding:4px 14px; border-radius:999px; }
.crow { display:flex; gap:12px; padding:11px 0; border-bottom:1px solid #f0ebd8; align-items:flex-start; }
.crow:last-child { border-bottom:none; }
.dot { width:12px; height:12px; border-radius:50%; margin-top:6px; flex:none; }
.crow b { color:#0f3d2a; font-size:.95rem; }
.crow span { color:#3d5247 !important; font-size:.85rem; display:block; }

/* seksi */
.sec { margin:36px 0 6px 0; font-size:1.45rem; font-weight:800; color:#0f3d2a; }
.sub { color:#3d5247 !important; font-size:.95rem; margin-bottom:16px; max-width:640px; }
.step { background:#fff; border:1px solid #e4dcc0; border-radius:16px; padding:18px 20px; height:100%; }
.step .n { width:30px; height:30px; border-radius:50%; background:#c9a227; color:#0f3d2a; font-weight:800; display:flex; align-items:center; justify-content:center; margin-bottom:10px; }
.step h4 { margin:0 0 4px 0; font-size:1rem; }
.step p { margin:0; color:#3d5247 !important; font-size:.88rem; line-height:1.6; }

/* tombol, uploader */
div.stButton > button, div.stDownloadButton > button { background:#0f3d2a; color:#f4dd8a !important; border:none; border-radius:12px; font-weight:600; padding:.6rem 1.3rem; }
div.stButton > button:hover, div.stDownloadButton > button:hover { background:#c9a227; color:#0f3d2a !important; }
div.stButton > button p, div.stDownloadButton > button p { color:inherit !important; }
button[data-baseweb="tab"] p { font-weight:600; color:#1f2d26 !important; }
div[data-baseweb="tab-highlight"] { background:#c9a227 !important; }
[data-testid="stFileUploaderDropzone"] { background:#fff; border:2px dashed #c9a227; border-radius:14px; }
[data-testid="stExpander"] { background:#fff; border:1px solid #e4dcc0 !important; border-radius:14px; }
.footer { text-align:center; color:#4b5d52 !important; font-size:.8rem; margin-top:48px; padding-top:16px; border-top:1px solid #e4dcc0; }

/* HP */
@media (max-width: 640px) {
    .block-container { padding: .8rem .9rem 2.5rem .9rem; }
    div[role="radiogroup"] { justify-content:flex-start; }
    div[role="radiogroup"] label { padding:6px 12px; }
    .big { font-size:1.5rem; }
    .sec { font-size:1.25rem; margin-top:28px; }
}
</style>
""",
    unsafe_allow_html=True,
)


# =====================================================================
# 3. MODEL (EfficientNet-B4 + CBAM) & GRAD-CAM
# =====================================================================
@keras.saving.register_keras_serializable(package="tbs")
class ChannelMean(layers.Layer):
    def call(self, x):
        return keras.ops.mean(x, axis=-1, keepdims=True)

    def compute_output_shape(self, input_shape):
        return (*input_shape[:-1], 1)


@keras.saving.register_keras_serializable(package="tbs")
class ChannelMax(layers.Layer):
    def call(self, x):
        return keras.ops.max(x, axis=-1, keepdims=True)

    def compute_output_shape(self, input_shape):
        return (*input_shape[:-1], 1)


def cbam_block(inputs, ratio=16):
    ch = inputs.shape[-1]
    dense1 = layers.Dense(ch // ratio, activation="relu")
    dense2 = layers.Dense(ch)
    avg = dense2(dense1(layers.GlobalAveragePooling2D()(inputs)))
    mx = dense2(dense1(layers.GlobalMaxPooling2D()(inputs)))
    ca = layers.Activation("sigmoid")(layers.Add()([avg, mx]))
    ca = layers.Reshape((1, 1, ch))(ca)
    x = layers.Multiply()([inputs, ca])

    avg_s = ChannelMean()(x)
    max_s = ChannelMax()(x)
    sa = layers.Concatenate(axis=-1)([avg_s, max_s])
    sa = layers.Conv2D(1, 7, padding="same", activation="sigmoid", use_bias=False)(sa)
    return layers.Multiply(name="cbam_out")([x, sa])


def build_model():
    base_model = tf.keras.applications.EfficientNetB4(
        include_top=False, weights=None, input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    x = cbam_block(base_model.output)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.6)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    return keras.Model(base_model.input, outputs)


@st.cache_resource
def load_tbs_model():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) < 100_000_000:
        os.remove(MODEL_PATH)

    if not os.path.exists(MODEL_PATH):
        with st.spinner("📥 Mengunduh model AI... Silakan tunggu sebentar."):
            url = f"https://drive.google.com/uc?id={DRIVE_FILE_ID}"
            try:
                gdown.download(url, MODEL_PATH, quiet=False)
            except Exception as e:
                st.error(f"Gagal mengunduh file model: {e}")
                st.stop()

    custom_objs = {"ChannelMean": ChannelMean, "ChannelMax": ChannelMax}
    try:
        return keras.models.load_model(
            MODEL_PATH, custom_objects=custom_objs, compile=False, safe_mode=False
        )
    except Exception:
        model = build_model()
        model.load_weights(MODEL_PATH)
        return model


@st.cache_resource
def get_engine():
    """Bangun fungsi inferensi SEKALI saja (di-cache) dan pemanasan model.

    - predict_step : prediksi cepat untuk batch (tab Batch)
    - gradcam_step : prediksi + Grad-CAM dalam SATU forward pass
    """
    model = load_tbs_model()
    try:
        target_layer = model.get_layer("cbam_out")
    except ValueError:
        conv_layers = [l for l in model.layers if isinstance(l, layers.Conv2D)]
        target_layer = conv_layers[-1] if conv_layers else model.layers[-3]

    grad_model = keras.Model(model.inputs, [target_layer.output, model.output])

    @tf.function(reduce_retracing=True)
    def predict_step(x):
        return model(x, training=False)

    @tf.function(reduce_retracing=True)
    def gradcam_step(x):
        with tf.GradientTape() as tape:
            conv, preds = grad_model(x, training=False)
            idx = tf.argmax(preds[0])
            score = preds[:, idx]
        grads = tape.gradient(score, conv)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        heat = tf.tensordot(conv[0], pooled, axes=[[2], [0]])
        heat = tf.maximum(heat, 0) / (tf.reduce_max(heat) + 1e-10)
        return preds[0], heat, idx

    # pemanasan: permintaan pertama pengguna tidak lagi lambat
    dummy = tf.zeros((1, IMG_SIZE, IMG_SIZE, 3), tf.float32)
    predict_step(dummy)
    gradcam_step(dummy)
    return predict_step, gradcam_step


# =====================================================================
# 4. FUNGSI BANTU
# =====================================================================
def load_image(data):
    """Buka gambar, perbaiki rotasi foto HP, dan perkecil jika terlalu besar."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    return im


def prep(image):
    resized = image.resize((IMG_SIZE, IMG_SIZE))
    return resized, np.array(resized).astype(np.float32)


def quality_issues(image):
    issues = []
    if min(image.size) < 224:
        issues.append("Resolusi gambar kecil (< 224 px), detail bisa hilang.")

    g = cv2.resize(cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY), (IMG_SIZE, IMG_SIZE))
    if g.mean() < 50:
        issues.append("Gambar terlalu gelap. Gunakan pencahayaan lebih terang.")
    elif g.mean() > 215:
        issues.append("Gambar terlalu terang / overexposed.")
    if cv2.Laplacian(g, cv2.CV_64F).var() < 60:
        issues.append("Gambar terlihat buram. Pastikan fokus kamera tepat pada TBS.")
    return issues


def is_out_of_domain(probs, thr):
    s = np.sort(probs)[::-1]
    top = float(s[0]) * 100
    margin = float(s[0] - s[1]) * 100
    return (top < thr) or (margin < 12.0 and top < 60.0)


def make_heat_images(img_resized, heatmap, cmap_name, alpha):
    cmap = {
        "JET": cv2.COLORMAP_JET,
        "VIRIDIS": cv2.COLORMAP_VIRIDIS,
        "PLASMA": cv2.COLORMAP_PLASMA,
    }[cmap_name]
    h = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
    h = cv2.GaussianBlur(h, (15, 15), 0)
    colored = cv2.applyColorMap(np.uint8(255 * np.clip(h, 0, 1)), cmap)
    base = cv2.cvtColor(np.array(img_resized), cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(base, 1 - alpha, colored, alpha, 0)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB), cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def log_history(source, name, label, conf, key):
    if key in st.session_state.seen:
        return
    st.session_state.seen.add(key)
    st.session_state.history.append({
        "Waktu": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "Sumber": source,
        "File": name,
        "Kelas": label,
        "Kepercayaan (%)": "-" if conf is None else f"{round(conf, 2)}%",
    })


def build_pdf(name, label, conf, note, probs, imgs):
    from fpdf import FPDF

    def clean(t):
        return str(t).encode("latin-1", "replace").decode("latin-1")

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Laporan Klasifikasi Kematangan TBS Sawit", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0, 6, f"Tanggal: {datetime.now():%d-%m-%Y %H:%M}   |   File: {clean(name)}",
        new_x="LMARGIN", new_y="NEXT",
    )
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, f"Kelas Prediksi: {label}   ({conf:.2f}%)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6, clean(f"Catatan: {note}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    for (title, im), x in zip(imgs, (10, 75, 140)):
        pdf.image(Image.fromarray(im), x=x, y=pdf.get_y() + 6, w=58)
        pdf.set_xy(x, pdf.get_y())
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(58, 5, title)
    pdf.set_y(pdf.get_y() + 70)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Probabilitas Tiap Kelas", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for n, p in zip(CLASS_NAMES, probs):
        pdf.cell(0, 6, f"- {n}: {p * 100:.2f}%", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(
        0, 5, "Hasil prediksi bersifat pendukung keputusan. Sistem: EfficientNet-B4 + CBAM + Grad-CAM."
    )
    return bytes(pdf.output())


def file_key(data):
    return hashlib.md5(data).hexdigest()


def render_single(image, name, key, source, engine, cfg):
    _, gradcam_step = engine
    cmap_name, alpha, thr = cfg

    for msg in quality_issues(image):
        st.warning("📷 " + msg)

    resized, arr = prep(image)
    with st.spinner("🔍 Menganalisis citra..."):
        probs_t, heat_t, idx_t = gradcam_step(tf.convert_to_tensor(arr[None]))
    probs, heatmap, idx = probs_t.numpy(), heat_t.numpy(), int(idx_t.numpy())

    if is_out_of_domain(probs, thr):
        a, b = st.columns([1, 2])
        a.image(image, caption="Citra yang diunggah", width="stretch")
        b.error(
            "⚠️ **Gambar yang diunggah bukan Tandan Buah Segar (TBS) Kelapa Sawit.**\n\n"
            "Silakan unggah foto TBS yang jelas, utuh, dan memiliki pencahayaan memadai."
        )
        log_history(source, name, "Bukan TBS", None, key)
        return

    label, conf = CLASS_NAMES[idx], float(probs[idx]) * 100
    info = CLASS_INFO[label]
    heat_rgb, over_rgb = make_heat_images(resized, heatmap, cmap_name, alpha)
    log_history(source, name, label, conf, key)

    st.markdown('<div class="sec" style="margin-top:24px">Hasil Prediksi</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1.1, 1, 1.5])
    c1.markdown(
        html(
            f'<div class="panel"><div class="k">Kelas prediksi</div><div class="big">{label}</div>'
            f'<span class="chip" style="background:{info["color"]}">Terdeteksi</span></div>'
        ),
        unsafe_allow_html=True,
    )
    c2.markdown(
        html(
            f'<div class="panel"><div class="k">Tingkat kepercayaan</div><div class="big">{conf:.2f}%</div>'
            f'<span style="color:#3d5247;font-size:.82rem">Confidence score</span></div>'
        ),
        unsafe_allow_html=True,
    )
    c3.markdown(
        html(
            f'<div class="panel"><div class="k">Catatan status</div>'
            f'<div style="margin-top:8px;font-weight:600;color:#0f3d2a;line-height:1.5">{info["note"]}</div></div>'
        ),
        unsafe_allow_html=True,
    )

    with st.expander("Probabilitas semua kelas", expanded=True):
        for n, p in zip(CLASS_NAMES, probs):
            st.progress(float(p), text=f"{n}: {p * 100:.2f}%")

    st.markdown(
        '<div class="sec" style="margin-top:24px">Visualisasi Grad-CAM</div>'
        '<div class="sub">Area berwarna hangat adalah bagian citra yang paling memengaruhi keputusan model.</div>',
        unsafe_allow_html=True,
    )
    v1, v2, v3 = st.columns(3)
    v1.image(image, caption="Citra asli", width="stretch")
    v2.image(heat_rgb, caption=f"Heatmap ({cmap_name})", width="stretch")
    v3.image(over_rgb, caption=f"Overlay ({label})", width="stretch")

    st.write("")
    d1, d2, _ = st.columns([1, 1, 1])
    try:
        pdf_bytes = build_pdf(
            name, label, conf, info["note"], probs,
            [("Citra asli", np.array(resized)), ("Heatmap", heat_rgb), ("Overlay", over_rgb)],
        )
        d1.download_button(
            "📄 Unduh Laporan PDF", pdf_bytes, f"Laporan_{label}.pdf", "application/pdf", key=f"pdf-{key}"
        )
    except ImportError:
        d1.caption("Pasang `fpdf2` untuk laporan PDF.")
    txt = (
        f"LAPORAN KLASIFIKASI TBS SAWIT\nKelas: {label}\nKepercayaan: {conf:.2f}%\n"
        + "".join(f"- {n}: {p * 100:.2f}%\n" for n, p in zip(CLASS_NAMES, probs))
    )
    d2.download_button("📥 Unduh Ringkasan (.txt)", txt, "Hasil_Klasifikasi_TBS.txt", key=f"txt-{key}")


# =====================================================================
# 5. HEADER & NAVIGASI
# =====================================================================
hb, hn = st.columns([1, 2])
hb.markdown(
    html(
        '<div class="brand"><div class="logo">🌴</div><div><b>SawitScan</b>'
        "<small>EfficientNet-B4 · CBAM · Grad-CAM</small></div></div>"
    ),
    unsafe_allow_html=True,
)
hn.radio("Navigasi", PAGES, key="nav", horizontal=True, label_visibility="collapsed")
st.markdown('<div class="navline"></div>', unsafe_allow_html=True)


# =====================================================================
# 6. HALAMAN
# =====================================================================
def page_home():
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.markdown(
            html(
                """
            <div class="tag">DEEP LEARNING · EXPLAINABLE AI</div>
            <div class="hero-h">Kenali kematangan tandan buah sawit dengan cepat.</div>
            <p class="lead">Sistem berbasis web yang memanfaatkan CNN <b>EfficientNet-B4</b> dengan modul
            perhatian <b>CBAM</b> untuk mengklasifikasikan TBS, lengkap dengan <b>Grad-CAM</b>
            agar setiap keputusan model dapat dipahami.</p>"""
            ),
            unsafe_allow_html=True,
        )
        st.write("")
        b1, b2 = st.columns(2)
        b1.button("🚀 Mulai Klasifikasi", on_click=go, args=("Klasifikasi",), key="h1", width="stretch")
        b2.button("📖 Lihat Panduan", on_click=go, args=("Panduan",), key="h2", width="stretch")
    with right:
        rows = "".join(
            f'<div class="crow"><div class="dot" style="background:{CLASS_INFO[n]["color"]}"></div>'
            f'<div><b>{n}</b><span>{CLASS_INFO[n]["desc"]}</span></div></div>'
            for n in ["Mentah", "Matang", "Terlalu masak", "Busuk"]
        )
        st.markdown(
            html(f'<div class="panel"><div class="k" style="margin-bottom:6px">Empat kategori kematangan</div>{rows}</div>'),
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sec">Cara kerja</div>', unsafe_allow_html=True)
    steps = [
        ("1", "Unggah citra", "Pilih atau potret foto TBS dengan objek jelas dan pencahayaan cukup."),
        ("2", "Analisis otomatis", "Model memprediksi kelas, kepercayaan, dan probabilitas tiap kelas."),
        ("3", "Baca penjelasan", "Amati Grad-CAM untuk melihat area yang menentukan keputusan."),
    ]
    for col, (n, t, d) in zip(st.columns(3, gap="medium"), steps):
        col.markdown(
            html(f'<div class="step"><div class="n">{n}</div><h4>{t}</h4><p>{d}</p></div>'),
            unsafe_allow_html=True,
        )


def page_classify():
    st.markdown(
        '<h2 style="margin:0 0 4px 0">Klasifikasi Kematangan TBS</h2>'
        '<div class="sub">Unggah satu gambar, ambil foto dari kamera, atau proses banyak gambar sekaligus.</div>',
        unsafe_allow_html=True,
    )

    with st.spinner("⚡ Menyiapkan model (hanya sekali)..."):
        engine = get_engine()
    predict_step, _ = engine

    with st.expander("⚙️ Pengaturan visualisasi & deteksi"):
        s1, s2, s3 = st.columns(3)
        cmap_name = s1.selectbox("Skema warna heatmap", ["JET", "VIRIDIS", "PLASMA"])
        alpha = s2.slider("Transparansi overlay", 0.1, 0.9, 0.4, 0.05)
        thr = s3.slider(
            "Ambang kepercayaan minimum (%)", 30, 99, 55, 1,
            help="Di bawah ambang ini atau jika kebingungan model tinggi, gambar dianggap bukan TBS.",
        )
    cfg = (cmap_name, alpha, thr)

    t1, t2, t3 = st.tabs(["📁 Satu gambar", "📷 Kamera", "🗂️ Batch"])

    with t1:
        up = st.file_uploader("Unggah citra buah sawit (JPG / PNG)", type=["jpg", "jpeg", "png"], key="single")
        if up is None:
            st.info("Unggah gambar TBS sawit untuk memulai prediksi.")
        else:
            data = up.getvalue()
            render_single(load_image(data), up.name, file_key(data), "Unggah", engine, cfg)

    with t2:
        cam = st.camera_input("Arahkan kamera ke TBS lalu ambil foto")
        if cam is not None:
            data = cam.getvalue()
            render_single(load_image(data), "foto_kamera.jpg", file_key(data), "Kamera", engine, cfg)

    with t3:
        files = st.file_uploader(
            "Unggah banyak citra sekaligus", type=["jpg", "jpeg", "png"],
            accept_multiple_files=True, key="batch",
        )
        if files and st.button("▶️ Proses semua gambar", key="runbatch"):
            rows, bar, no = [], st.progress(0.0, text="Memproses..."), 0
            CHUNK = 8  # prediksi per kelompok agar lebih cepat
            for start in range(0, len(files), CHUNK):
                chunk = files[start:start + CHUNK]
                datas = [f.getvalue() for f in chunk]
                ims = [load_image(d) for d in datas]
                x = tf.convert_to_tensor(np.stack([prep(im)[1] for im in ims]))
                P = predict_step(x).numpy()
                for f, d, im, p in zip(chunk, datas, ims, P):
                    no += 1
                    if is_out_of_domain(p, thr):
                        label, conf, top = "Bukan TBS", "-", None
                    else:
                        top = float(p.max()) * 100
                        label, conf = CLASS_NAMES[int(np.argmax(p))], f"{top:.2f}%"
                    rows.append({
                        "No": no, "File": f.name, "Kelas": label, "Kepercayaan (%)": conf,
                        "Catatan": "; ".join(quality_issues(im)) or "-",
                    })
                    log_history("Batch", f.name, label, top, file_key(d) + "-batch")
                bar.progress(no / len(files), text=f"Memproses {no}/{len(files)}")
            bar.empty()
            st.session_state.batch_df = pd.DataFrame(rows)
            gc.collect()

        df = st.session_state.get("batch_df")
        if df is not None and not df.empty:
            st.markdown('<div class="sec" style="margin-top:20px">Hasil batch</div>', unsafe_allow_html=True)
            st.dataframe(df, width="stretch", hide_index=True)
            st.bar_chart(df["Kelas"].value_counts())
            e1, e2, _ = st.columns([1, 1, 1])
            e1.download_button("⬇️ Unduh CSV", df.to_csv(index=False).encode("utf-8"), "hasil_batch.csv", "text/csv")
            try:
                buf = io.BytesIO()
                df.to_excel(buf, index=False, engine="openpyxl")
                e2.download_button(
                    "⬇️ Unduh Excel", buf.getvalue(), "hasil_batch.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            except Exception:
                e2.caption("Pasang `openpyxl` untuk ekspor Excel.")


def page_history():
    st.markdown(
        '<h2 style="margin:0 0 4px 0">Riwayat Prediksi</h2>'
        '<div class="sub">Semua prediksi pada sesi ini. Riwayat hilang jika halaman dimuat ulang.</div>',
        unsafe_allow_html=True,
    )
    if not st.session_state.history:
        st.info("Belum ada prediksi. Mulai dari halaman Klasifikasi.")
        return
    df = pd.DataFrame(st.session_state.history)
    k1, k2, k3 = st.columns(3)
    k1.metric("Total prediksi", len(df))
    k2.metric("Terdeteksi TBS", int((df["Kelas"] != "Bukan TBS").sum()))
    k3.metric("Bukan TBS", int((df["Kelas"] == "Bukan TBS").sum()))
    c1, c2 = st.columns([1.6, 1], gap="large")
    c1.dataframe(df.iloc[::-1], width="stretch", hide_index=True)
    c2.caption("Jumlah per kelas")
    c2.bar_chart(df["Kelas"].value_counts())
    b1, b2, _ = st.columns([1, 1, 1])
    b1.download_button("⬇️ Unduh CSV", df.to_csv(index=False).encode("utf-8"), "riwayat_prediksi.csv", "text/csv")
    if b2.button("🗑️ Hapus riwayat"):
        st.session_state.history, st.session_state.seen = [], set()
        st.rerun()


def page_guide():
    st.markdown(
        '<h2 style="margin:0 0 4px 0">Panduan & Tentang</h2>'
        '<div class="sub">Tips pengambilan foto, pertanyaan umum, dan batasan sistem.</div>',
        unsafe_allow_html=True,
    )
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("#### 📸 Tips memotret TBS")
        st.markdown(
            "- Pastikan TBS terlihat **utuh** dan memenuhi sebagian besar frame.\n"
            "- Gunakan **cahaya alami** yang merata, hindari bayangan keras dan cahaya belakang.\n"
            "- Jaga kamera tetap **fokus dan stabil** agar tidak buram.\n"
            "- Hindari latar yang ramai atau banyak objek lain."
        )
    with b:
        st.markdown("#### ⚠️ Batasan sistem")
        st.markdown(
            "- Hanya untuk citra **TBS kelapa sawit**; gambar lain akan ditolak.\n"
            "- Akurasi **tidak 100%**; hasil adalah pendukung keputusan, bukan pengganti penilaian ahli."
        )
    st.markdown("#### ❓ Pertanyaan umum")
    faqs = [
        ("Apa itu Grad-CAM?", "Teknik yang menampilkan heatmap area citra yang paling berpengaruh pada keputusan model."),
        ("Mengapa gambar dibilang bukan TBS?", "Model tidak cukup yakin bahwa gambar tersebut TBS sawit."),
    ]
    for q, ans in faqs:
        with st.expander(q):
            st.write(ans)


# =====================================================================
# 7. EKSEKUSI HALAMAN
# =====================================================================
page_map = {
    "Beranda": page_home,
    "Klasifikasi": page_classify,
    "Riwayat": page_history,
    "Panduan": page_guide,
}
page_map[st.session_state.nav]()

st.markdown(
    '<div class="footer">© 2026 SawitScan · Penelitian Skripsi Klasifikasi Kematangan TBS Sawit</div>',
    unsafe_allow_html=True,
)