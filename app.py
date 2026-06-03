import streamlit as st
import cv2
import pandas as pd
from PIL import Image
from datetime import datetime
import io
import av
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Sawit Scan",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# LANGUAGE STRINGS
# ─────────────────────────────────────────────
LANG = {
    "en": {
        "app_name": "Sawit Scan",
        "ready_title": "Ready to Scan",
        "ready_sub": "Select a method to analyze harvest data.",
        "live_scanner": "Live Scanner",
        "live_scanner_sub": "Imbas Langsung",
        "upload": "Upload Image",
        "upload_sub": "Muat Naik",
        "statistics": "Statistics",
        "statistics_sub": "Statistik",
        "ripe": "RIPE",
        "unripe": "UNRIPE",
        "scans": "SCANS",
        "scan_btn": "Scan",
        "history_btn": "History",
        "summary_btn": "Summary",
        "upload_title": "Upload Image / Muat Naik Gambar",
        "upload_prompt": "Tap to capture or upload image",
        "analyze_btn": "Analyze / Analisa",
        "analyzing": "Analyzing...",
        "live_title": "Live Scanner / Imbas Langsung",
        "start_live": "Start Live Scanner",
        "stop_live": "Stop Scanner",
        "confidence": "Confidence",
        "capture_btn": "Capture Frame / Tangkap",
        "stats_title": "Statistics / Statistik",
        "stats_sub": "Overview of palm oil harvest detection data.",
        "total_scans": "TOTAL SCANS",
        "total_ripe": "TOTAL RIPE",
        "total_unripe": "TOTAL UNRIPE",
        "all_time": "All time",
        "of_total": "of total",
        "distribution": "Distribution",
        "confidence_trend": "Confidence Trend",
        "last_7_days": "Last 7 Days",
        "recent_history": "Recent History",
        "view_all": "View All Records",
        "export_csv": "⬇ Export CSV / Eksport CSV",
        "clear_history": "🗑 Clear History / Padam Sejarah",
        "time_col": "Time",
        "source_col": "Source",
        "ripe_col": "Ripe",
        "unripe_col": "Unripe",
        "conf_col": "Confidence",
        "no_history": "No detections yet. Start scanning!",
        "active": "Active",
        "tip_title": "Ready to Scan",
        "tip_body": "Make sure your camera lens is clean and the area has sufficient lighting before scanning palm oil bunches.",
        "no_model": "⚠️ Model file 'best.pt' not found. Please add it to the same folder as app.py.",
        "webcam_error": "Failed to read from webcam. Make sure it is connected.",
        "no_detections": "No objects detected.",
    },
    "ms": {
        "app_name": "Sawit Scan",
        "ready_title": "Bersedia untuk Imbas",
        "ready_sub": "Pilih kaedah untuk menganalisis data tuaian.",
        "live_scanner": "Imbas Langsung",
        "live_scanner_sub": "Live Scanner",
        "upload": "Muat Naik Gambar",
        "upload_sub": "Upload Image",
        "statistics": "Statistik",
        "statistics_sub": "Statistics",
        "ripe": "MASAK",
        "unripe": "MENTAH",
        "scans": "IMBASAN",
        "scan_btn": "Imbas",
        "history_btn": "Sejarah",
        "summary_btn": "Ringkasan",
        "upload_title": "Muat Naik Gambar / Upload Image",
        "upload_prompt": "Ketik untuk tangkap atau muat naik gambar",
        "analyze_btn": "Analisa / Analyze",
        "analyzing": "Menganalisa...",
        "live_title": "Imbas Langsung / Live Scanner",
        "start_live": "Mulakan Imbas Langsung",
        "stop_live": "Hentikan Imbasan",
        "confidence": "Keyakinan",
        "capture_btn": "Tangkap / Capture Frame",
        "stats_title": "Statistik / Statistics",
        "stats_sub": "Gambaran keseluruhan data pengesanan tuaian sawit.",
        "total_scans": "JUMLAH IMBASAN",
        "total_ripe": "JUMLAH MASAK",
        "total_unripe": "JUMLAH MENTAH",
        "all_time": "Sepanjang masa",
        "of_total": "daripada jumlah",
        "distribution": "Taburan",
        "confidence_trend": "Trend Keyakinan",
        "last_7_days": "7 Hari Lepas",
        "recent_history": "Sejarah Terkini",
        "view_all": "Lihat Semua Rekod",
        "export_csv": "⬇ Eksport CSV / Export CSV",
        "clear_history": "🗑 Padam Sejarah / Clear History",
        "time_col": "Masa",
        "source_col": "Sumber",
        "ripe_col": "Masak",
        "unripe_col": "Mentah",
        "conf_col": "Keyakinan",
        "no_history": "Tiada pengesanan lagi. Mula mengimbas!",
        "active": "Aktif",
        "tip_title": "Bersedia untuk Imbasan",
        "tip_body": "Pastikan lensa kamera anda bersih dan persekitaran mempunyai pencahayaan yang cukup sebelum memulakan imbasan tandan kelapa sawit.",
        "no_model": "⚠️ Fail model 'best.pt' tidak dijumpai. Sila tambahkan ke folder yang sama dengan app.py.",
        "webcam_error": "Gagal membaca dari kamera. Pastikan ia disambungkan.",
        "no_detections": "Tiada objek dikesan.",
    },
}

# ─────────────────────────────────────────────
# SESSION STATE INIT
# ─────────────────────────────────────────────
if "lang" not in st.session_state:
    st.session_state.lang = "en"
if "page" not in st.session_state:
    st.session_state.page = "home"
if "history" not in st.session_state:
    st.session_state.history = []
if "ripe_count" not in st.session_state:
    st.session_state.ripe_count = 0
if "unripe_count" not in st.session_state:
    st.session_state.unripe_count = 0
if "total_scans" not in st.session_state:
    st.session_state.total_scans = 0

L = LANG[st.session_state.lang]

# ─────────────────────────────────────────────
# LOAD MODEL (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        from ultralytics import YOLO
        return YOLO("best.pt")
    except Exception:
        return None

model = load_model()

# ─────────────────────────────────────────────
# CSS STYLING  (matches Stitch design)
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Remove default streamlit padding */
.block-container { padding-top: 0.5rem !important; padding-bottom: 0 !important; }
header { display: none !important; }
footer { display: none !important; }

/* ── TOP BAR ── */
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 4px 10px 4px;
    border-bottom: 1px solid #E8E8E8;
    margin-bottom: 18px;
}
.topbar-logo {
    display: flex; align-items: center; gap: 8px;
    font-size: 1.25rem; font-weight: 700; color: #2E7D32;
}
.lang-toggle {
    font-size: 0.85rem; font-weight: 600; color: #2E7D32;
    background: none; border: none; cursor: pointer; letter-spacing: 0.5px;
}

/* ── HERO CARD ── */
.hero-card {
    background: #2E7D32;
    border-radius: 16px;
    padding: 24px 20px;
    color: white;
    margin-bottom: 14px;
    cursor: pointer;
    position: relative;
    overflow: hidden;
}
.hero-card-title { font-size: 1.4rem; font-weight: 700; margin: 8px 0 2px; }
.hero-card-sub   { font-size: 0.9rem; opacity: 0.85; }
.active-badge {
    display: inline-flex; align-items: center; gap: 5px;
    background: rgba(255,255,255,0.25); border-radius: 20px;
    padding: 4px 12px; font-size: 0.75rem; font-weight: 600;
    position: absolute; top: 16px; right: 16px;
}
.active-dot { width: 7px; height: 7px; border-radius: 50%; background: #A5D6A7; }

/* ── MINI CARDS ── */
.mini-card {
    background: white;
    border-radius: 14px;
    padding: 20px 14px;
    text-align: center;
    box-shadow: 0 1px 6px rgba(0,0,0,0.07);
    cursor: pointer;
}
.mini-card-icon { font-size: 1.5rem; margin-bottom: 6px; }
.mini-card-title { font-size: 0.95rem; font-weight: 700; color: #1a1a1a; }
.mini-card-sub   { font-size: 0.78rem; color: #888; }

/* ── STAT COUNTER BAR ── */
.stat-bar {
    display: flex; justify-content: space-around;
    padding: 12px 0; border-top: 1px solid #E8E8E8;
    margin-top: 18px;
}
.stat-item { text-align: center; flex: 1; }
.stat-label { font-size: 0.7rem; font-weight: 600; color: #888; letter-spacing: 0.8px; }
.stat-val   { font-size: 1.4rem; font-weight: 700; }
.stat-val.green  { color: #2E7D32; }
.stat-val.orange { color: #F57C00; }
.stat-val.dark   { color: #1a1a1a; }
.stat-sep { width: 1px; background: #E8E8E8; }

/* ── BOTTOM NAV ── */
.bottom-nav {
    position: fixed; bottom: 0; left: 0; right: 0;
    background: white; border-top: 1px solid #EFEFEF;
    display: flex; justify-content: space-around;
    padding: 10px 0 18px; z-index: 999;
}
.nav-item {
    display: flex; flex-direction: column; align-items: center;
    font-size: 0.72rem; color: #999; gap: 3px; cursor: pointer;
    background: none; border: none;
}
.nav-item.active { color: #2E7D32; font-weight: 600; }
.nav-scan-btn {
    width: 48px; height: 48px; border-radius: 50%;
    background: #2E7D32; color: white;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.2rem; cursor: pointer; border: none;
    margin-top: -18px; box-shadow: 0 2px 8px rgba(46,125,50,0.4);
}

/* ── UPLOAD BOX ── */
.upload-box {
    border: 2px dashed #BDBDBD;
    border-radius: 14px;
    padding: 50px 20px;
    text-align: center;
    color: #9E9E9E;
    margin-bottom: 16px;
    background: #FAFAFA;
}
.upload-box-icon { font-size: 2.5rem; margin-bottom: 8px; }

/* ── PRIMARY BUTTON ── */
.primary-btn {
    background: #2E7D32; color: white;
    border-radius: 30px; border: none;
    width: 100%; padding: 16px;
    font-size: 1rem; font-weight: 600;
    cursor: pointer; margin-bottom: 10px;
}
.outline-btn {
    background: white; color: #D32F2F;
    border-radius: 30px; border: 1.5px solid #D32F2F;
    width: 100%; padding: 14px;
    font-size: 0.95rem; font-weight: 600;
    cursor: pointer;
}

/* ── DETECTION CARD ── */
.det-card {
    background: white;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 10px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.07);
}
.det-badge {
    display: inline-block;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.8rem;
    font-weight: 700;
    margin-bottom: 8px;
}
.badge-ripe   { background: #E8F5E9; color: #2E7D32; }
.badge-unripe { background: #FFF3E0; color: #E65100; }

/* ── METRIC CARDS ── */
.metric-card {
    border-radius: 12px; padding: 14px 16px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.07);
    margin-bottom: 10px;
}
.metric-label { font-size: 0.72rem; font-weight: 700; color: #757575; letter-spacing: 0.8px; }
.metric-icon  { float: right; font-size: 1.2rem; }
.metric-val   { font-size: 2rem; font-weight: 700; margin: 4px 0 2px; }
.metric-sub   { font-size: 0.78rem; color: #9E9E9E; }
.metric-white  { background: white; }
.metric-green  { background: #F1F8E9; }
.metric-orange { background: #FFF8E1; }

/* ── HISTORY TABLE ── */
.hist-row {
    background: white; border-radius: 10px;
    padding: 12px 14px; margin-bottom: 8px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.hist-time   { font-size: 0.85rem; font-weight: 600; color: #1a1a1a; }
.hist-source { font-size: 0.78rem; color: #888; margin-bottom: 6px; }
.hist-badges { display: flex; gap: 8px; }

/* ── TIP CARD ── */
.tip-card {
    background: white; border-radius: 12px;
    padding: 16px; margin: 14px 0;
    box-shadow: 0 1px 6px rgba(0,0,0,0.06);
    display: flex; gap: 12px; align-items: flex-start;
}
.tip-icon { font-size: 1.1rem; color: #2E7D32; margin-top: 2px; }
.tip-title { font-weight: 700; font-size: 0.9rem; margin-bottom: 4px; }
.tip-body  { font-size: 0.82rem; color: #666; line-height: 1.5; }

/* ── PAGE HEADER ── */
.page-header {
    display: flex; align-items: center; gap: 10px;
    padding: 14px 4px 12px; border-bottom: 1px solid #EFEFEF;
    margin-bottom: 16px;
}
.page-header-title { font-size: 1.2rem; font-weight: 700; color: #1a1a1a; }
.back-btn {
    background: none; border: none; font-size: 1.3rem;
    cursor: pointer; color: #1a1a1a; padding: 0;
}

/* spacing for bottom nav */
.page-content { padding-bottom: 80px; }

/* section title */
.section-title {
    font-size: 0.95rem; font-weight: 700;
    color: #1a1a1a; margin: 16px 0 8px;
}
.section-sub { font-size: 0.8rem; color: #9E9E9E; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def add_to_history(source, detections):
    """detections: list of (label, confidence)"""
    ripe   = sum(1 for d in detections if d[0].lower() in ["ripe", "masak"])
    unripe = sum(1 for d in detections if d[0].lower() in ["unripe", "mentah"])
    avg_conf = round(sum(d[1] for d in detections) / len(detections) * 100, 1) if detections else 0
    st.session_state.history.append({
        "time":    datetime.now().strftime("%Y-%m-%d %H:%M"),
        "source":  source,
        "ripe":    ripe,
        "unripe":  unripe,
        "conf":    avg_conf,
    })
    st.session_state.ripe_count   += ripe
    st.session_state.unripe_count += unripe
    st.session_state.total_scans  += 1

def run_inference(img):
    """Run YOLO on PIL image or numpy array. Returns (annotated_img, detections)."""
    if model is None:
        return None, []
    results    = model.predict(img, conf=0.4, verbose=False)
    annotated  = results[0].plot()
    detections = []
    for box in results[0].boxes:
        label = results[0].names[int(box.cls[0])]
        conf  = float(box.conf[0])
        detections.append((label, conf))
    return annotated, detections

def confidence_bar_html(conf, label):
    pct   = int(conf * 100)
    color = "#2E7D32" if label.lower() in ["ripe", "masak"] else "#F57C00"
    badge_cls = "badge-ripe" if label.lower() in ["ripe", "masak"] else "badge-unripe"
    badge_lbl = L["ripe"] if label.lower() in ["ripe", "masak"] else L["unripe"]
    return f"""
    <div class="det-card">
        <span class="det-badge {badge_cls}">{badge_lbl}</span>
        <div style="font-size:0.82rem; color:#757575; margin-bottom:5px;">
            {L['confidence']}: <strong style="color:#1a1a1a;">{pct}%</strong>
        </div>
        <div style="background:#F0F0F0; border-radius:20px; height:8px; overflow:hidden;">
            <div style="width:{pct}%; height:100%; background:{color}; border-radius:20px;"></div>
        </div>
    </div>"""

def topbar(show_lang=True):
    lang_other = "BM" if st.session_state.lang == "en" else "EN"
    lang_label = f"EN | BM" 
    cols = st.columns([6, 2])
    with cols[0]:
        st.markdown(f'<div class="topbar-logo">🌿 {L["app_name"]}</div>', unsafe_allow_html=True)
    with cols[1]:
        if show_lang:
            if st.button(lang_label, key="lang_btn"):
                st.session_state.lang = "ms" if st.session_state.lang == "en" else "en"
                st.rerun()

def bottom_nav(active="home"):
    pages = [
        ("scan",    "📷", L["scan_btn"]),
        ("history", "🕐", L["history_btn"]),
        ("summary", "📊", L["summary_btn"]),
    ]
    cols = st.columns(3)
    for i, (page, icon, label) in enumerate(pages):
        with cols[i]:
            is_active = active == page
            style = "color:#2E7D32; font-weight:700;" if is_active else "color:#9E9E9E;"
            if page == "scan":
                bg = "#2E7D32"
                fg = "white"
                if st.button(f"{icon}\n{label}", key=f"nav_{page}", use_container_width=True):
                    st.session_state.page = "home"
                    st.rerun()
            else:
                if st.button(f"{icon}\n{label}", key=f"nav_{page}", use_container_width=True):
                    st.session_state.page = page
                    st.rerun()

# ─────────────────────────────────────────────
# PAGE: HOME
# ─────────────────────────────────────────────
def page_home():
    topbar()
    st.markdown(f"""
    <div style="padding: 0 4px 10px;">
        <div style="font-size:1.5rem; font-weight:700; color:#1a1a1a;">{L['ready_title']}</div>
        <div style="font-size:0.9rem; color:#757575; margin-top:2px;">{L['ready_sub']}</div>
    </div>""", unsafe_allow_html=True)

    # Hero card — Live Scanner
    if st.button("", key="hero_live", help="Live Scanner", use_container_width=True):
        st.session_state.page = "live"
        st.rerun()
    st.markdown(f"""
    <div class="hero-card" style="margin-top:-52px; pointer-events:none;">
        <span class="active-badge">
            <span class="active-dot"></span> {L['active']}
        </span>
        <div style="font-size:2rem;">📷</div>
        <div class="hero-card-title">{L['live_scanner']}</div>
        <div class="hero-card-sub">{L['live_scanner_sub']}</div>
    </div>""", unsafe_allow_html=True)

    # Mini cards row
    col1, col2 = st.columns(2)
    with col1:
        if st.button(f"📂\n{L['upload']}", key="btn_upload", use_container_width=True):
            st.session_state.page = "upload"
            st.rerun()
    with col2:
        if st.button(f"📊\n{L['statistics']}", key="btn_stats", use_container_width=True):
            st.session_state.page = "summary"
            st.rerun()

    # Tip card
    st.markdown(f"""
    <div class="tip-card">
        <div class="tip-icon">ℹ️</div>
        <div>
            <div class="tip-title">{L['tip_title']}</div>
            <div class="tip-body">{L['tip_body']}</div>
        </div>
    </div>""", unsafe_allow_html=True)

    # Stat bar
    st.markdown(f"""
    <div class="stat-bar">
        <div class="stat-item">
            <div class="stat-label">{L['ripe']}</div>
            <div class="stat-val green">{st.session_state.ripe_count}</div>
        </div>
        <div class="stat-sep"></div>
        <div class="stat-item">
            <div class="stat-label">{L['unripe']}</div>
            <div class="stat-val orange">{st.session_state.unripe_count}</div>
        </div>
        <div class="stat-sep"></div>
        <div class="stat-item">
            <div class="stat-label">{L['scans']}</div>
            <div class="stat-val dark">{st.session_state.total_scans}</div>
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    bottom_nav("scan")

# ─────────────────────────────────────────────
# PAGE: UPLOAD IMAGE
# ─────────────────────────────────────────────
def page_upload():
    topbar()

    col_back, col_title = st.columns([1, 6])
    with col_back:
        if st.button("←", key="back_upload"):
            st.session_state.page = "home"
            st.rerun()
    with col_title:
        st.markdown(f'<div class="page-header-title">{L["upload_title"]}</div>', unsafe_allow_html=True)

    if model is None:
        st.error(L["no_model"])

    uploaded = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    if uploaded is None:
        st.markdown(f"""
        <div class="upload-box">
            <div class="upload-box-icon">📷</div>
            <div style="font-size:0.9rem;">{L['upload_prompt']}</div>
        </div>""", unsafe_allow_html=True)
    else:
        img = Image.open(uploaded)
        st.image(img, use_container_width=True, caption="")

    if uploaded and model:
        if st.button(L["analyze_btn"], key="analyze_btn", use_container_width=True):
            with st.spinner(L["analyzing"]):
                img       = Image.open(uploaded)
                annotated, detections = run_inference(img)
                if annotated is not None:
                    st.image(annotated, use_container_width=True, caption="AI Result")
                if detections:
                    st.markdown(f'<div class="section-title">Detections</div>', unsafe_allow_html=True)
                    for (label, conf) in detections:
                        st.markdown(confidence_bar_html(conf, label), unsafe_allow_html=True)
                    add_to_history("Upload", detections)
                else:
                    st.info(L["no_detections"])
    elif uploaded and not model:
        st.button(L["analyze_btn"], disabled=True, use_container_width=True)

    st.markdown("<div style='height:80px'></div>", unsafe_allow_html=True)
    bottom_nav("scan")

# ─────────────────────────────────────────────
# PAGE: LIVE SCANNER (CLOUD READY)
# ─────────────────────────────────────────────
def page_live():
    topbar()

    col_back, col_title = st.columns([1, 6])
    with col_back:
        if st.button("←", key="back_live"):
            st.session_state.page = "home"
            st.rerun()
    with col_title:
        st.markdown(f'<div class="page-header-title">{L["live_title"]}</div>', unsafe_allow_html=True)

    if model is None:
        st.error(L["no_model"])
        bottom_nav("scan")
        return

    st.info("Allow camera permissions in your browser to use the Live Scanner.")

    # Google's free STUN servers help bypass mobile network firewalls
    RTC_CONFIGURATION = RTCConfiguration(
        {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    )

    # This function processes the video frame-by-frame on the cloud
    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        
        # Run YOLO inference
        results = model.predict(img, conf=0.4, verbose=False)
        annotated = results[0].plot()
        
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    # Start the WebRTC Streamer
    webrtc_streamer(
        key="sawit-scanner",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        video_frame_callback=video_frame_callback,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    st.markdown("<div style='height:80px'></div>", unsafe_allow_html=True)
    bottom_nav("scan")

# ─────────────────────────────────────────────
# PAGE: HISTORY
# ─────────────────────────────────────────────
def page_history():
    topbar()
    st.markdown(f'<div class="page-header-title">🕐 {L["history_btn"]}</div>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.info(L["no_history"])
    else:
        for entry in reversed(st.session_state.history[-20:]):
            st.markdown(f"""
            <div class="hist-row">
                <div class="hist-time">{entry['time']}</div>
                <div class="hist-source">📷 {entry['source']}</div>
                <div class="hist-badges">
                    <span class="det-badge badge-ripe">{L['ripe']}: {entry['ripe']}</span>
                    <span class="det-badge badge-unripe">{L['unripe']}: {entry['unripe']}</span>
                    <span style="font-size:0.78rem; color:#9E9E9E; margin-top:4px;">{entry['conf']}%</span>
                </div>
            </div>""", unsafe_allow_html=True)

        if st.button(L["clear_history"], key="clear_hist", use_container_width=True):
            st.session_state.history      = []
            st.session_state.ripe_count   = 0
            st.session_state.unripe_count = 0
            st.session_state.total_scans  = 0
            st.rerun()

    st.markdown("<div style='height:80px'></div>", unsafe_allow_html=True)
    bottom_nav("history")

# ─────────────────────────────────────────────
# PAGE: SUMMARY / STATISTICS
# ─────────────────────────────────────────────
def page_summary():
    topbar()
    st.markdown(f"""
    <div style="padding: 0 4px 10px;">
        <div style="font-size:1.4rem; font-weight:700;">{L['stats_title']}</div>
        <div style="font-size:0.82rem; color:#9E9E9E;">{L['stats_sub']}</div>
    </div>""", unsafe_allow_html=True)

    total  = st.session_state.total_scans
    ripe   = st.session_state.ripe_count
    unripe = st.session_state.unripe_count
    ripe_pct   = round(ripe   / (ripe + unripe) * 100, 1) if (ripe + unripe) > 0 else 0
    unripe_pct = round(unripe / (ripe + unripe) * 100, 1) if (ripe + unripe) > 0 else 0

    # Metric cards
    st.markdown(f"""
    <div class="metric-card metric-white">
        <div class="metric-label">📊 {L['total_scans']}</div>
        <div class="metric-val" style="color:#1a1a1a;">{total}</div>
        <div class="metric-sub">{L['all_time']}</div>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metric-card metric-green">
            <div class="metric-label">✅ {L['total_ripe']}</div>
            <div class="metric-val" style="color:#2E7D32;">{ripe}</div>
            <div class="metric-sub">{ripe_pct}% {L['of_total']}</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card metric-orange">
            <div class="metric-label">⚠️ {L['total_unripe']}</div>
            <div class="metric-val" style="color:#F57C00;">{unripe}</div>
            <div class="metric-sub">{unripe_pct}% {L['of_total']}</div>
        </div>""", unsafe_allow_html=True)

    # Bar chart
    st.markdown(f'<div class="section-title">{L["distribution"]}</div>', unsafe_allow_html=True)
    chart_data = pd.DataFrame({
        L["ripe"]:   [ripe],
        L["unripe"]: [unripe],
    })
    st.bar_chart(chart_data, use_container_width=True, height=200, color=["#2E7D32", "#F57C00"])

    # Confidence trend
    if len(st.session_state.history) >= 2:
        st.markdown(f'<div class="section-title">{L["confidence_trend"]}</div>', unsafe_allow_html=True)
        trend = pd.DataFrame({
            L["conf_col"]: [e["conf"] for e in st.session_state.history[-14:]]
        })
        st.line_chart(trend, use_container_width=True, height=160, color=["#2E7D32"])

    # Recent history table
    st.markdown(f'<div class="section-title">{L["recent_history"]}</div>', unsafe_allow_html=True)
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history)
        df.columns = [L["time_col"], L["source_col"], L["ripe_col"], L["unripe_col"], L["conf_col"]]
        st.dataframe(df.tail(10)[::-1], use_container_width=True, hide_index=True)

        # Export CSV
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        filename  = f"palm_oil_log_{datetime.now().strftime('%Y%m%d')}.csv"
        st.download_button(
            label=L["export_csv"],
            data=csv_bytes,
            file_name=filename,
            mime="text/csv",
            use_container_width=True,
        )

        if st.button(L["clear_history"], key="clear_summary", use_container_width=True):
            st.session_state.history      = []
            st.session_state.ripe_count   = 0
            st.session_state.unripe_count = 0
            st.session_state.total_scans  = 0
            st.rerun()
    else:
        st.info(L["no_history"])

    st.markdown("<div style='height:80px'></div>", unsafe_allow_html=True)
    bottom_nav("summary")

# ─────────────────────────────────────────────
# ROUTER
# ─────────────────────────────────────────────
page = st.session_state.page

if   page == "home":    page_home()
elif page == "upload":  page_upload()
elif page == "live":    page_live()
elif page == "history": page_history()
elif page == "summary": page_summary()
else:                   page_home()