"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         PNEUMONIA DETECTION — STREAMLIT WEB APPLICATION                     ║
║         ResNet50V2 CNN + Full IP Preprocessing Pipeline                     ║
╚══════════════════════════════════════════════════════════════════════════════╝

Run with:
    streamlit run app.py

Requirements:
    pip install streamlit tensorflow opencv-python-headless numpy matplotlib pillow

File structure expected:
    app.py
    results/best_model.keras      ← your trained model
    (test images uploaded via UI)
"""

import os
import io
import warnings
import time
from pathlib import Path

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st
import tensorflow as tf
from PIL import Image

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Pneumonia Detector",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
#  CUSTOM CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
    /* Dark theme overrides */
    .main { background-color: #0d1117; }
    .stApp { background-color: #0d1117; }
    
    /* Metric cards */
    .metric-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 6px 0;
    }
    .metric-label {
        font-size: 12px;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 28px;
        font-weight: 800;
        margin: 0;
    }
    .metric-sub {
        font-size: 13px;
        color: #8b949e;
        margin-top: 4px;
    }

    /* Prediction banner */
    .pred-pneumonia {
        background: linear-gradient(135deg, #3d0f0f 0%, #5a1a1a 100%);
        border: 2px solid #ff6b6b;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
    }
    .pred-normal {
        background: linear-gradient(135deg, #0f2d1a 0%, #1a3d24 100%);
        border: 2px solid #51cf66;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
    }
    .pred-title {
        font-size: 13px;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 8px;
    }
    .pred-label {
        font-size: 38px;
        font-weight: 900;
        margin: 0;
        line-height: 1.1;
    }

    /* Disclaimer */
    .disclaimer {
        background-color: #1c1f23;
        border-left: 4px solid #ffd43b;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        font-size: 12px;
        color: #8b949e;
        margin-top: 20px;
    }

    /* Step boxes */
    .step-box {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 12px;
        margin: 4px 0;
        font-size: 13px;
    }

    /* Upload area */
    .uploadedFile { border-radius: 8px; }

    div[data-testid="stProgress"] > div > div {
        border-radius: 8px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE CONSTANTS  (MUST match training exactly)
# ══════════════════════════════════════════════════════════════════════════════
IMG_SIZE          = (224, 224)
CLAHE_CLIP_LIMIT  = 3.0
CLAHE_TILE_GRID   = (8, 8)
MEDIAN_KSIZE      = 3
MORPH_OPEN_KSIZE  = (3, 3)
MORPH_CLOSE_KSIZE = (7, 7)
MORPH_OPEN_ITER   = 2
MORPH_CLOSE_ITER  = 1
SOBEL_KSIZE       = 3
CLASS_NAMES       = {0: "NORMAL", 1: "PNEUMONIA"}
CLASS_COLORS      = {0: "#51cf66", 1: "#ff6b6b"}
DEFAULT_MODEL_PATH = "results/best_model.keras"

# ══════════════════════════════════════════════════════════════════════════════
#  PREPROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
def preprocess_image(img_array: np.ndarray) -> tuple:
    """
    Applies the full 8-stage IP pipeline to a (H, W, 3) uint8 RGB image.

    This pipeline is IDENTICAL to the training preprocessing.
    Deviating from these parameters would cause distribution shift
    and unreliable predictions.

    Returns
    -------
    processed  : (224,224,3) float32 [0,1]  — model input tensor
    stages     : dict of intermediate images for display
    otsu_thresh: float
    """
    stages = {}

    # Store original
    stages['Original'] = img_array.copy()

    # Convert RGB → BGR for OpenCV operations
    bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    # Stage 2: Grayscale
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    stages['Grayscale'] = gray.copy()

    # Stage 3: Resize (INTER_AREA — best for downscaling)
    resized = cv2.resize(gray, IMG_SIZE, interpolation=cv2.INTER_AREA)
    stages['Resized 224×224'] = resized.copy()

    # Stage 4: CLAHE
    clahe_obj = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT,
                                  tileGridSize=CLAHE_TILE_GRID)
    img_clahe = clahe_obj.apply(resized)
    stages['CLAHE Enhanced'] = img_clahe.copy()

    # Stage 5: Median Filter
    img_median = cv2.medianBlur(img_clahe, MEDIAN_KSIZE)
    stages['Median Filtered'] = img_median.copy()

    # Stage 6: Otsu Thresholding
    otsu_thresh, img_otsu = cv2.threshold(
        img_median, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    stages['Otsu Threshold'] = img_otsu.copy()

    # Stage 7: Morphological Operations
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_OPEN_KSIZE)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_CLOSE_KSIZE)
    img_open  = cv2.morphologyEx(img_otsu,  cv2.MORPH_OPEN,
                                  k_open,  iterations=MORPH_OPEN_ITER)
    img_morph = cv2.morphologyEx(img_open,  cv2.MORPH_CLOSE,
                                  k_close, iterations=MORPH_CLOSE_ITER)
    stages['Morphology'] = img_morph.copy()

    # Stage 8: Sobel Magnitude
    gx  = cv2.Sobel(img_morph, cv2.CV_64F, 1, 0, ksize=SOBEL_KSIZE)
    gy  = cv2.Sobel(img_morph, cv2.CV_64F, 0, 1, ksize=SOBEL_KSIZE)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    mx  = mag.max()
    sobel = np.uint8(255 * mag / mx) if mx > 0 else np.zeros(IMG_SIZE, np.uint8)
    stages['Sobel Magnitude'] = sobel.copy()

    # Assemble 3-channel output
    ch0 = img_clahe
    ch1 = cv2.bitwise_and(img_clahe, img_clahe, mask=img_morph)
    ch2 = sobel
    stacked   = np.stack([ch0, ch1, ch2], axis=-1)
    processed = stacked.astype(np.float32) / 255.0

    stages['CNN Input (3ch)'] = stacked.copy()

    return processed, stages, float(otsu_thresh)


# ══════════════════════════════════════════════════════════════════════════════
#  GRAD-CAM
# ══════════════════════════════════════════════════════════════════════════════
def generate_gradcam(model, img_tensor: np.ndarray) -> np.ndarray:
    """
    Generates Grad-CAM heatmap for a single preprocessed image tensor.
    img_tensor: float32 (1,224,224,3) in [0,1]
    Returns: float32 (224,224) heatmap in [0,1]
    """
    try:
        # Find last conv layer
        last_conv = None
        for layer in reversed(model.layers):
            if len(layer.output_shape) == 4:
                last_conv = layer.name
                break
        if last_conv is None:
            return None

        grad_model = tf.keras.models.Model(
            inputs  = model.inputs,
            outputs = [model.get_layer(last_conv).output, model.output],
        )

        inp = tf.cast(img_tensor, tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(inp)
            conv_outs, preds = grad_model(inp)
            loss = preds[:, 0]

        grads      = tape.gradient(loss, conv_outs)
        pool_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outs  = conv_outs[0]
        heatmap    = conv_outs @ pool_grads[..., tf.newaxis]
        heatmap    = tf.squeeze(heatmap)
        heatmap    = tf.maximum(heatmap, 0)
        heatmap    = heatmap / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception:
        return None


def overlay_gradcam(gray_img: np.ndarray, heatmap: np.ndarray,
                    alpha: float = 0.45) -> np.ndarray:
    """Overlays Grad-CAM heatmap on grayscale image, returns RGB."""
    hm_resized = cv2.resize(heatmap, (224, 224))
    hm_uint8   = np.uint8(255 * hm_resized)
    hm_color   = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    gray_bgr   = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
    blended    = cv2.addWeighted(gray_bgr, 1 - alpha, hm_color, alpha, 0)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL LOADER (cached)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    """Loads and caches the trained Keras model."""
    p = Path(model_path)
    if not p.exists():
        return None, f"Model file not found: {model_path}"
    try:
        m = tf.keras.models.load_model(str(p))
        return m, None
    except Exception as e:
        return None, str(e)


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
def run_prediction(img_array: np.ndarray, model,
                   threshold: float, show_gradcam: bool) -> dict:
    """Runs full inference pipeline on a (H,W,3) uint8 RGB image array."""
    # Preprocess
    processed, stages, otsu_thresh = preprocess_image(img_array)

    # Model input
    inp  = np.expand_dims(processed, axis=0).astype(np.float32)
    prob = float(model.predict(inp, verbose=0)[0][0])

    pred  = 1 if prob >= threshold else 0
    label = CLASS_NAMES[pred]
    conf  = prob if pred == 1 else (1.0 - prob)

    # Grad-CAM (optional)
    gradcam_overlay = None
    if show_gradcam:
        heatmap = generate_gradcam(model, inp)
        if heatmap is not None:
            gray = stages['Resized 224×224']
            gradcam_overlay = overlay_gradcam(gray, heatmap, alpha=0.45)

    return {
        'label'         : label,
        'prediction'    : pred,
        'probability'   : prob,
        'confidence'    : conf,
        'stages'        : stages,
        'otsu_thresh'   : otsu_thresh,
        'gradcam_overlay': gradcam_overlay,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  MATPLOTLIB FIGURE HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def make_pipeline_figure(stages: dict) -> plt.Figure:
    """Creates a 2×4 grid showing all preprocessing stages."""
    stage_items = [
        ('Original',        None,      False),
        ('CLAHE Enhanced',  'gray',    True),
        ('Median Filtered', 'gray',    True),
        ('Otsu Threshold',  'gray',    True),
        ('Resized 224×224', 'gray',    True),
        ('Morphology',      'gray',    True),
        ('Sobel Magnitude', 'inferno', True),
        ('CNN Input (3ch)', None,      False),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.patch.set_facecolor('#0d1117')
    fig.suptitle("Image Processing Pipeline Stages", fontsize=12,
                 fontweight='bold', color='white', y=1.01)

    for idx, (name, cmap, is_gray) in enumerate(stage_items):
        r, c = divmod(idx, 4)
        ax   = axes[r, c]
        ax.set_facecolor('#161b22')
        img  = stages.get(name)
        if img is not None:
            ax.imshow(img, cmap=cmap, vmin=0, vmax=255 if is_gray else None)
        ax.set_title(name, fontsize=9, color='white', pad=4)
        ax.axis('off')
        for sp in ax.spines.values():
            sp.set_edgecolor('#30363d')

    plt.tight_layout()
    return fig


def fig_to_pil(fig: plt.Figure) -> Image.Image:
    """Converts a matplotlib figure to a PIL Image."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight',
                facecolor='#0d1117')
    buf.seek(0)
    img = Image.open(buf).copy()
    buf.close()
    plt.close(fig)
    return img


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    st.markdown("### Model")
    model_path_input = st.text_input(
        "Model file path",
        value=DEFAULT_MODEL_PATH,
        help="Path to your trained .keras or .h5 model file",
    )

    st.markdown("### Prediction")
    threshold = st.slider(
        "Decision threshold",
        min_value=0.10, max_value=0.90,
        value=0.50, step=0.01,
        help="P(Pneumonia) ≥ threshold → PNEUMONIA. "
             "Lower threshold → higher sensitivity (fewer missed cases).",
    )
    st.caption(f"Currently: P ≥ **{threshold:.2f}** → PNEUMONIA")

    st.markdown("### Display")
    show_pipeline = st.checkbox("Show preprocessing stages", value=True)
    show_gradcam  = st.checkbox("Show Grad-CAM heatmap", value=True)

    st.markdown("---")
    st.markdown("### About the Pipeline")
    pipeline_steps = [
        "① Grayscale conversion",
        "② Resize → 224×224",
        "③ CLAHE  (clip=3.0, tile=8×8)",
        "④ Median filter  (k=3)",
        "⑤ Otsu thresholding",
        "⑥ Morphological open+close",
        "⑦ Sobel magnitude",
        "⑧ 3-channel stack + rescale",
    ]
    for step in pipeline_steps:
        st.markdown(f"<div class='step-box'>{step}</div>",
                    unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ⚠️ Disclaimer")
    st.caption(
        "This tool is for **research purposes only**. "
        "All predictions must be reviewed by a qualified "
        "medical professional. Not for clinical use."
    )


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PAGE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style='text-align:center; padding: 10px 0 20px 0;'>
    <h1 style='font-size:2.4rem; font-weight:900; margin:0;'>
        🫁 Pneumonia Detection
    </h1>
    <p style='color:#8b949e; font-size:1rem; margin-top:8px;'>
        ResNet50V2 CNN · Image Processing Pipeline · Grad-CAM Explainability
    </p>
</div>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
with st.spinner("Loading model..."):
    model, model_error = load_model(model_path_input)

if model_error:
    st.error(f"⚠️ **Model not loaded:** {model_error}")
    st.info(
        "Update the **Model file path** in the sidebar to point to your "
        "`best_model.keras` or `best_model.h5` file, then refresh the page."
    )
    st.stop()

st.success(
    f"✅ Model loaded — **{model.name}** "
    f"({model.count_params():,} parameters)"
)

st.markdown("---")

# ── Upload area ───────────────────────────────────────────────────────────────
st.markdown("### 📤 Upload Chest X-Ray Image")
st.caption("Supported formats: JPG · PNG · BMP · TIFF")

uploaded_files = st.file_uploader(
    "Drop chest X-ray images here or click to browse",
    type=["jpg", "jpeg", "png", "bmp", "tiff"],
    accept_multiple_files=True,
    label_visibility="collapsed",
)

if not uploaded_files:
    st.markdown("""
    <div style='background:#161b22; border:2px dashed #30363d; border-radius:12px;
                padding:40px; text-align:center; color:#8b949e;'>
        <div style='font-size:2.5rem; margin-bottom:12px;'>📁</div>
        <p style='font-size:1rem; margin:0;'>Upload one or more chest X-ray images to begin</p>
        <p style='font-size:0.85rem; margin-top:8px;'>
            Use the <strong>Browse files</strong> button or drag & drop
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Process each uploaded file ────────────────────────────────────────────────
for file_idx, uploaded_file in enumerate(uploaded_files):
    st.markdown("---")
    st.markdown(f"### 🔬 Result {file_idx + 1} of {len(uploaded_files)}: `{uploaded_file.name}`")

    # Decode image
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img_bgr is None:
        st.error(f"❌ Could not decode `{uploaded_file.name}`. "
                 f"Ensure it is a valid image file.")
        continue

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Run inference with progress feedback
    progress_bar = st.progress(0, text="Preprocessing image...")
    time.sleep(0.05)
    progress_bar.progress(25, text="Applying IP pipeline...")

    result = run_prediction(img_rgb, model, threshold, show_gradcam)

    progress_bar.progress(75, text="Running model inference...")
    time.sleep(0.05)
    progress_bar.progress(100, text="Done!")
    time.sleep(0.3)
    progress_bar.empty()

    # ── Prediction banner ─────────────────────────────────────────────────────
    lbl   = result['label']
    prob  = result['probability']
    conf  = result['confidence']
    pred  = result['prediction']
    icon  = "⚠️" if pred == 1 else "✅"
    cls_colour = CLASS_COLORS[pred]
    banner_class = "pred-pneumonia" if pred == 1 else "pred-normal"

    st.markdown(f"""
    <div class="{banner_class}">
        <p class="pred-title">Diagnosis Result</p>
        <p class="pred-label" style="color:{cls_colour};">{icon} {lbl}</p>
        <p style="color:#cccccc; margin:8px 0 0 0; font-size:0.9rem;">
            Threshold: {threshold:.3f} · File: {uploaded_file.name}
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Metric cards ──────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Prediction</p>
            <p class="metric-value" style="color:{cls_colour};">{lbl}</p>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">P(Pneumonia)</p>
            <p class="metric-value" style="color:#4dabf7;">{prob:.4f}</p>
            <p class="metric-sub">Raw sigmoid output</p>
        </div>""", unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Confidence</p>
            <p class="metric-value" style="color:{cls_colour};">{conf*100:.1f}%</p>
            <p class="metric-sub">In predicted class</p>
        </div>""", unsafe_allow_html=True)

    with c4:
        otsu_val = result['otsu_thresh']
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Otsu t*</p>
            <p class="metric-value" style="color:#ffd43b;">{otsu_val:.0f}</p>
            <p class="metric-sub">Auto threshold</p>
        </div>""", unsafe_allow_html=True)

    # ── Probability bar ───────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    bar_col1, bar_col2 = st.columns([3, 1])
    with bar_col1:
        st.markdown("**P(Pneumonia) Probability Bar**")
        st.progress(float(prob))
        bar_html = f"""
        <div style='display:flex; justify-content:space-between;
                    font-size:11px; color:#8b949e; margin-top:2px;'>
            <span>0.0 — Definitely Normal</span>
            <span style='color:#ffd43b;'>▲ Threshold ({threshold:.2f})</span>
            <span>1.0 — Definitely Pneumonia</span>
        </div>"""
        st.markdown(bar_html, unsafe_allow_html=True)
    with bar_col2:
        risk_level = (
            "🔴 HIGH" if prob > 0.75 else
            "🟡 MODERATE" if prob > 0.40 else
            "🟢 LOW"
        )
        st.markdown(f"**Risk Level**<br>{risk_level}", unsafe_allow_html=True)

    # ── Image comparison ──────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    img_col1, img_col2 = st.columns(2)

    with img_col1:
        st.markdown("**📷 Original X-Ray**")
        st.image(img_rgb, use_column_width=True,
                 caption=f"Input: {uploaded_file.name}  "
                         f"({img_rgb.shape[1]}×{img_rgb.shape[0]}px)")

    with img_col2:
        cnn_input = result['stages'].get('CNN Input (3ch)')
        if cnn_input is not None:
            st.markdown("**🔬 Processed CNN Input**  "
                        "`(R=CLAHE | G=Masked | B=Sobel)`")
            st.image(cnn_input, use_column_width=True,
                     caption="3-channel processed image fed to the model")
        else:
            st.markdown("**Processed image unavailable**")

    # ── Grad-CAM ──────────────────────────────────────────────────────────────
    if show_gradcam and result['gradcam_overlay'] is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 🔥 Grad-CAM Explainability")

        gc_col1, gc_col2 = st.columns([1, 1])
        with gc_col1:
            st.image(result['gradcam_overlay'], use_column_width=True,
                     caption="Grad-CAM overlay — red/warm = high attention")
        with gc_col2:
            st.markdown("""
            **How to interpret Grad-CAM:**

            - 🔴 **Red / warm regions** → model attended most heavily to these areas  
            - 🔵 **Blue / cool regions** → low model attention
            
            **For PNEUMONIA predictions:**  
            Attention should concentrate on lung parenchyma, lower lobes, or areas of consolidation.

            **For NORMAL predictions:**  
            Attention should be diffuse or peripheral — no concentrated pathological focus.

            **⚠️ If attention appears on non-lung areas** (e.g., text, bones, equipment), 
            the prediction should be treated with extra caution.
            """)

    # ── Pipeline stages ───────────────────────────────────────────────────────
    if show_pipeline:
        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("🔍 View All Preprocessing Stages", expanded=False):
            pipeline_fig = make_pipeline_figure(result['stages'])
            pipeline_pil = fig_to_pil(pipeline_fig)
            st.image(pipeline_pil, use_column_width=True,
                     caption="Complete 8-stage image processing pipeline")

            st.markdown("""
            | Stage | Operation | Purpose |
            |---|---|---|
            | Original | Raw input | Baseline reference |
            | Grayscale | BGR → Gray | Single-channel for IP ops |
            | Resized 224×224 | INTER_AREA | Standard CNN input size |
            | CLAHE Enhanced | clip=3.0, tile=8×8 | Local contrast enhancement |
            | Median Filtered | ksize=3 | Noise removal, edge preservation |
            | Otsu Threshold | Auto t* | Binary lung segmentation |
            | Morphology | Open(3×3) + Close(7×7) | Mask cleaning |
            | Sobel Magnitude | ksize=3, CV_64F | Omnidirectional edges |
            | CNN Input | 3-channel stack | Final model input |
            """)

    # ── Download result figure ────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("💾 Save Result Figure"):
        plt.rcParams.update({
            'figure.facecolor':'#0d1117', 'axes.facecolor':'#161b22',
            'axes.titlecolor':'white',    'text.color':'white',
            'axes.labelcolor':'white',    'xtick.color':'white',
            'ytick.color':'white',
        })

        fig_save, axes_save = plt.subplots(1, 3, figsize=(15, 5))
        fig_save.suptitle(
            f"Prediction: {lbl}  |  P(Pneumonia)={prob:.4f}  |  "
            f"Confidence={conf*100:.1f}%  |  File: {uploaded_file.name}",
            fontsize=10, color='white', fontweight='bold'
        )
        axes_save[0].imshow(img_rgb);                  axes_save[0].set_title("Original", color='white');    axes_save[0].axis('off')
        axes_save[1].imshow(cnn_input if cnn_input is not None else img_rgb)
        axes_save[1].set_title("CNN Input (3-ch)", color='white'); axes_save[1].axis('off')

        if result['gradcam_overlay'] is not None:
            axes_save[2].imshow(result['gradcam_overlay'])
            axes_save[2].set_title("Grad-CAM", color='white')
        else:
            axes_save[2].text(0.5, 0.5, "Grad-CAM N/A", ha='center',
                               va='center', color='white', transform=axes_save[2].transAxes)
        axes_save[2].axis('off')

        # Add prediction annotation
        colour_map = {'PNEUMONIA': '#ff6b6b', 'NORMAL': '#51cf66'}
        fig_save.text(0.5, -0.02, f"⚠ For research purposes only — not for clinical use",
                      ha='center', fontsize=9, color='#ffd43b', style='italic')

        fig_save.tight_layout()

        out_buf = io.BytesIO()
        fig_save.savefig(out_buf, format='png', dpi=150,
                          bbox_inches='tight', facecolor='#0d1117')
        out_buf.seek(0)
        plt.close(fig_save)

        fname = f"prediction_{Path(uploaded_file.name).stem}.png"
        st.download_button(
            label="⬇️ Download Result PNG",
            data=out_buf,
            file_name=fname,
            mime="image/png",
        )
        st.caption(f"Will save as: {fname}")

    st.markdown("""
    <div class="disclaimer">
    ⚠️ <strong>Medical Disclaimer:</strong> This prediction is generated by a research-grade 
    machine learning model and is intended for educational and research purposes only. 
    It must not be used as a substitute for professional medical diagnosis. 
    Always consult a qualified radiologist or physician for clinical decisions.
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#555; font-size:12px; padding:10px;'>
    Pneumonia Detection System &nbsp;·&nbsp; 
    ResNet50V2 + Image Processing Pipeline &nbsp;·&nbsp;
    CLAHE → Median → Otsu → Morphology → Sobel &nbsp;·&nbsp;
    Research Use Only
</div>
""", unsafe_allow_html=True)
