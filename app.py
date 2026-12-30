"""Streamlit dashboard for the AI-Driven Academic Credential Validator."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

try:
    import fitz
except ImportError:  # pragma: no cover - handled at runtime
    fitz = None

from forensic_engine import (
    ANCHOR_DIR,
    DEMO_REFERENCE_MODEL_PATH,
    MODEL_PATH,
    SIAMESE_MODEL_PATH,
    ForensicEngine,
    dataset_status,
    random_dataset_sample,
)


st.set_page_config(
    page_title="Academic Credential Validator",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { --ink:#17243a; --muted:#6d7b91; --line:#e4eaf2; --blue:#335eea; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background:linear-gradient(145deg,#f6f8fc 0%,#eef3fa 100%); color:var(--ink); }
    h1,h2,h3 { font-family:'Manrope',sans-serif; letter-spacing:-.03em; }
    .hero { padding:1.55rem 1.8rem; border:1px solid #e1e8f4; border-radius:20px;
      background:linear-gradient(120deg,#fff 5%,#edf3ff 100%); margin-bottom:1.1rem; }
    .hero-kicker { color:#4865c6; font-size:.72rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
    .hero h1 { font-size:2rem; margin:.25rem 0 .35rem; color:#15243b; }
    .hero p { color:#64738b; margin:0; }
    .card { padding:1.15rem 1.25rem; border:1px solid var(--line); border-radius:16px;
      background:#fff; box-shadow:0 6px 24px rgba(34,54,86,.045); margin:.35rem 0 .85rem; }
    .card-title { font-family:'Manrope',sans-serif; font-weight:700; margin-bottom:.55rem; }
    .metric-label { color:#718097; font-size:.82rem; min-height:2.5rem; }
    .metric-value { color:#1c2b43; font-size:1.65rem; font-weight:800; font-family:'Manrope',sans-serif; }
    .badge { display:inline-block; padding:.48rem .85rem; border-radius:999px; font-size:.78rem;
      font-weight:800; letter-spacing:.04em; }
    .valid { color:#087443; background:#e5f7ed; border:1px solid #bcebd0; }
    .invalid { color:#a51d31; background:#fff0f1; border:1px solid #f4c4ca; }
    .review { color:#815400; background:#fff7df; border:1px solid #f0dda0; }
    .subtle { color:#6d7b91; font-size:.9rem; }
    .status-line { display:flex; align-items:center; gap:.55rem; margin:.35rem 0; color:#596982; font-size:.86rem; }
    .status-dot { width:.58rem; height:.58rem; border-radius:50%; display:inline-block; }
    div[data-testid="stMetric"] { background:white; border:1px solid var(--line); padding:1rem;
      border-radius:14px; box-shadow:0 6px 24px rgba(34,54,86,.035); }
    div[data-testid="stTabs"] button { font-weight:700; }
    section[data-testid="stSidebar"] { background:#f9fbfe; border-right:1px solid #e5ebf3; }
    .stButton>button[kind="primary"] { border-radius:10px; font-weight:700; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_engine(reference_model_stamp: tuple[int, int]) -> ForensicEngine:
    return ForensicEngine()


def load_certificate_image(uploaded_file) -> Image.Image:
    file_name = Path(uploaded_file.name).name
    suffix = Path(file_name).suffix.lower()

    if suffix == ".pdf":
        if fitz is None:
            raise RuntimeError(
                "PDF support requires PyMuPDF. Install it with `python -m pip install PyMuPDF`."
            )
        uploaded_file.seek(0)
        pdf_data = uploaded_file.read()
        with fitz.open(stream=pdf_data, filetype="pdf") as pdf_doc:
            if pdf_doc.page_count == 0:
                raise ValueError("The PDF is empty.")
            page = pdf_doc[0]
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    uploaded_file.seek(0)
    return Image.open(uploaded_file).convert("RGB")


def show_status(name: str, available: bool, detail: str) -> None:
    color = "#16a36a" if available else "#d58b17"
    st.markdown(
        f'<div class="status-line"><span class="status-dot" style="background:{color}"></span>'
        f"<span><b>{name}</b> · {detail}</span></div>",
        unsafe_allow_html=True,
    )


def display_result(result: dict, opacity: float) -> None:
    verdict = result["verdict"]
    badge_class = {
        "ORIGINAL": "valid",
        "FAKE": "invalid",
        "REVIEW": "review",
    }[verdict]
    title = {
        "ORIGINAL": "ORIGINAL · Document appears genuine",
        "FAKE": "FAKE · Document appears tampered",
        "REVIEW": "REVIEW REQUIRED · Automated verdict unavailable",
    }[verdict]
    if result.get("reference_label") is not None:
        predicted_class = "REAL" if verdict == "ORIGINAL" else "FAKE"
        title = f"{predicted_class}"
    confidence = (
        f"{result['confidence']:.1f}%"
        if result["confidence"] is not None
        else "Unavailable"
    )
    confidence_label = "Verdict confidence"
    if result.get("reference_label") is not None:
        confidence = f"{result['reference_margin']:.1f}%"
        confidence_label = "Relative reference-match margin"
    st.markdown(
        f'<div class="card"><span class="badge {badge_class}">{title}</span>'
        f'<div style="margin-top:.65rem;color:#68778e">{confidence_label}: <b>{confidence}</b></div></div>',
        unsafe_allow_html=True,
    )

    viewer_columns = st.columns(3)
    with viewer_columns[0]:
        st.markdown("**1 · Original certificate**")
        st.image(result["original"], use_container_width=True)
    with viewer_columns[1]:
        st.markdown("**2 · ELA / tampering heatmap**")
        overlay = Image.blend(
            result["original"].convert("RGBA"),
            Image.fromarray(result["heatmap"]).convert("RGBA"),
            opacity,
        ).convert("RGB")
        st.image(overlay, use_container_width=True)
    with viewer_columns[2]:
        st.markdown("**3 · Candidate regions**")
        st.image(result["annotated"], use_container_width=True)

    metrics = st.columns(2)
    metrics[0].metric(
        "Reference distance (bits)"
        if result.get("reference_label") is not None
        else "CNN tampering score"
        if result["cnn_score"] is not None
        else "ELA fallback indicator (uncalibrated)",
        f"{result['reference_distance']}/64"
        if result.get("reference_label") is not None
        else f"{result['tampering_score'] * 100:.1f}%",
        help=(
            "Hamming distance to the closest of the two supplied examples; "
            "smaller means more similar."
            if result.get("reference_label") is not None
            else result["tampering_score_label"]
        ),
    )
    siamese = result["siamese"]
    metrics[1].metric(
        "Siamese seal/signature match",
        f"{siamese['similarity']:.1f}%" if siamese else "Unavailable",
        help=(
            f"Reference threshold: {siamese['threshold']:.0f}%"
            if siamese
            else "Requires a trained siamese_model.pth and reference_anchors/ image."
        ),
    )
    with st.expander("Automated forensic log", expanded=True):
        for entry in result["logs"]:
            st.markdown(f"- {entry}")


status = dataset_status()
if DEMO_REFERENCE_MODEL_PATH.is_file():
    reference_model_stat = DEMO_REFERENCE_MODEL_PATH.stat()
    reference_model_stamp = (
        reference_model_stat.st_mtime_ns,
        reference_model_stat.st_size,
    )
else:
    reference_model_stamp = (0, 0)
engine = get_engine(reference_model_stamp)

st.markdown(
    """
    <div class="hero">
      <h1>Academic Credential Validator</h1>
      <p>Layered image forensics and academic-record consistency analysis.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container():
    left, right = st.columns([0.88, 1.55], gap="large")
    with left:
        st.markdown('<div class="card-title">Certificate upload</div>', unsafe_allow_html=True)
        with st.form("credential_form", clear_on_submit=False):
            uploaded_file = st.file_uploader(
                "Upload certificate image or PDF", type=["png", "jpg", "jpeg", "pdf"]
            )
            submitted = st.form_submit_button(
                "Validate credential", type="primary", use_container_width=True
            )
        if submitted:
            if uploaded_file is None:
                st.error("Upload a certificate image or PDF to continue.")
            else:
                try:
                    image = load_certificate_image(uploaded_file)
                    st.session_state["credential_result"] = engine.analyze(
                        image,
                        2019,
                        2023,
                        8.0,
                    )
                    st.session_state["credential_result_stamp"] = reference_model_stamp
                    st.session_state.pop("casia_demo", None)
                except (RuntimeError, ValueError, OSError, TypeError) as exc:
                    st.error(f"Validation could not be completed: {exc}")
        opacity = st.slider("Heatmap opacity", 0.10, 0.90, 0.48, 0.02)

    if (
        "credential_result" in st.session_state
        and st.session_state.get("credential_result_stamp") != reference_model_stamp
    ):
        if uploaded_file is None:
            st.session_state.pop("credential_result", None)
            st.session_state.pop("credential_result_stamp", None)
        else:
            try:
                image = load_certificate_image(uploaded_file)
                st.session_state["credential_result"] = engine.analyze(
                    image,
                    2019,
                    2023,
                    8.0,
                )
                st.session_state["credential_result_stamp"] = reference_model_stamp
            except (RuntimeError, ValueError, OSError, TypeError) as exc:
                st.error(f"Validation could not be refreshed: {exc}")

    with right:
        if "credential_result" in st.session_state:
            display_result(st.session_state["credential_result"], opacity)
        elif "casia_demo" in st.session_state:
            demo = st.session_state["casia_demo"]
            actual_label = "tampered" if demo["label"] else "authentic"
            st.caption(
                f"CASIA demo: {Path(demo['path']).name} · dataset label: {actual_label}"
            )
            display_result(demo["result"], opacity)
            if demo["mask"]:
                with st.expander("CASIA ground-truth mask (reference only)"):
                    st.image(demo["mask"], caption="Not used as an inference input")
        else:
            st.markdown(
                """
                <div class="card">
                  <div class="card-title">Forensic report</div>
                  <p class="subtle">Submit certificate to see
                  the image heatmap, candidate regions, record analysis, and model status.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )