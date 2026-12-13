import os
import pandas as pd
import streamlit as st

from modules.audio_asr import transcribe_audio
from modules.evaluate import evaluate_pipeline, run_comparison
from modules.intent_model import load_intent_classifier
from modules.slot_filler import load_slot_filler
from modules.text_prep import preprocess_text

st.set_page_config(page_title="SLU System", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding: 2rem 2.5rem 2.5rem 2.5rem; max-width: 1180px; }
    section[data-testid="stSidebar"] > div { padding: 2rem 1.5rem; }
    .warm-header {
        display: flex; align-items: center; gap: 1rem;
        background: linear-gradient(135deg, #FDEBD0 0%, #F9DEC9 100%);
        border: 1px solid #E6C7A8; border-radius: 16px;
        padding: 1.25rem 1.5rem; margin-bottom: 1.5rem;
        box-shadow: 0 4px 16px rgba(124, 45, 18, 0.05);
    }
    .logo-badge {
        width: 42px; height: 42px; min-width: 42px; border-radius: 11px;
        background: linear-gradient(135deg, #C2410C 0%, #EA580C 100%);
        display: flex; align-items: center; justify-content: center;
        box-shadow: 0 3px 10px rgba(194, 65, 12, 0.22);
    }
    .warm-title {
        color: #7C2D12; font-size: 1.48rem; font-weight: 700;
        letter-spacing: -0.015em; line-height: 1; margin: 0;
    }
    div[data-baseweb="tab-list"] { gap: 1.25rem; margin-bottom: 1.5rem; }
    button[data-baseweb="tab"] { padding: 0.5rem 0.25rem; }
    div[data-testid="stHorizontalBlock"] { align-items: stretch !important; }
    div[data-testid="stColumn"] { display: flex !important; flex-direction: column !important; }
    div[data-testid="stColumn"] > div { flex: 1; display: flex; flex-direction: column; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        flex: 1; display: flex; flex-direction: column;
        background-color: #FAF3EB; border: 1px solid #E6C7A8 !important;
        border-radius: 16px !important; padding: 1.5rem !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] > div > div[data-testid="stVerticalBlock"] { gap: 1.15rem; }
    .card-header {
        display: flex; align-items: center; gap: 0.6rem;
        color: #432818; font-size: 1.08rem; font-weight: 650; line-height: 1;
        padding-bottom: 0.9rem; border-bottom: 1px solid #E6C7A8; margin: 0;
    }
    .empty-state-box {
        display: flex; align-items: center; justify-content: center; min-height: 252px;
        background-color: #F4EBE1; border: 1px dashed #D6B89C; border-radius: 12px;
        padding: 1.75rem; text-align: center; color: #6F4E37; font-size: 0.94rem; line-height: 1.55;
    }
    .transcript-box {
        background-color: #F4EBE1; border: 1px solid #E6C7A8; border-radius: 10px;
        padding: 0.85rem 1rem; color: #2C221E; font-size: 0.98rem;
    }
    .slot-pill {
        display: inline-block; background-color: #FEF3C7; border: 1px solid #F59E0B;
        color: #78350F; padding: 0.32rem 0.85rem; border-radius: 999px;
        font-size: 0.88rem; margin: 0.35rem 0.4rem 0 0;
    }
    </style>
    <div class="warm-header">
        <div class="logo-badge">
            <svg width="22" height="22" viewBox="0 0 28 28" fill="none">
                <rect x="3" y="10" width="2.6" height="8" rx="1.3" fill="#FFF7ED"/>
                <rect x="7.8" y="6" width="2.6" height="16" rx="1.3" fill="#FFF7ED"/>
                <rect x="12.7" y="3" width="2.6" height="22" rx="1.3" fill="#FFF7ED"/>
                <rect x="17.5" y="7" width="2.6" height="14" rx="1.3" fill="#FFF7ED"/>
                <rect x="22.4" y="11" width="2.6" height="6" rx="1.3" fill="#FFF7ED"/>
            </svg>
        </div>
        <span class="warm-title">Spoken Language Understanding (SLU)</span>
    </div>
    """,
    unsafe_allow_html=True,
)
@st.cache_resource
def get_models(intent_type: str, slot_type: str):
    intent_clf, active_intent = load_intent_classifier(intent_type, fallback_to_svm=True)
    slot_filler, active_slot = load_slot_filler(slot_type, fallback_to_rules=True)
    return intent_clf, active_intent, slot_filler, active_slot


def card_title(label: str, svg_body: str) -> str:
    return (
        f'<div class="card-header"><svg width="18" height="18" viewBox="0 0 24 24" '
        f'fill="none" stroke="#C2410C" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round">{svg_body}</svg><span>{label}</span></div>'
    )


MIC_SVG = '<rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 10a7 7 0 0 0 14 0"/><line x1="12" y1="17" x2="12" y2="21"/><line x1="8" y1="21" x2="16" y2="21"/>'
OUT_SVG = '<polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/>'
BAR_SVG = '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>'

st.sidebar.header("Models")
intent_choice = st.sidebar.selectbox("Intent Classifier", ["svm", "bert"])
slot_choice = st.sidebar.selectbox("Slot Filler", ["rules", "bert"])

try:
    intent_clf, active_intent, slot_filler, active_slot = get_models(intent_choice, slot_choice)
except FileNotFoundError as e:
    st.error(f"Models not found: {e}")
    st.stop()

st.sidebar.success(f"Active: {active_intent.upper()} + {active_slot.upper()}")
tab_demo, tab_eval = st.tabs(["Live Command", "Evaluation"])

with tab_demo:
    col1, col2 = st.columns(2, gap="large")
    with col1:
        with st.container(border=True):
            st.markdown(card_title("Input", MIC_SVG), unsafe_allow_html=True)
            mic_audio = st.audio_input("Record command", sample_rate=16000)
            uploaded_audio = st.file_uploader("Or upload audio", type=["wav", "flac", "mp3", "m4a"])
            manual_text = st.text_input("Or type a command", placeholder="e.g., Set an alarm for 6 AM")

    with col2:
        with st.container(border=True):
            st.markdown(card_title("Output", OUT_SVG), unsafe_allow_html=True)
            audio_source = mic_audio or uploaded_audio
            transcript = ""

            if audio_source is not None:
                audio_bytes = audio_source.getvalue()
                st.audio(audio_bytes)
                with st.spinner("Transcribing..."):
                    transcript = transcribe_audio(audio_bytes)
            elif manual_text.strip():
                transcript = manual_text.strip()

            if transcript:
                clean_text, _ = preprocess_text(transcript)
                intent, confidence = intent_clf.predict(clean_text)
                slots, _ = slot_filler.predict(clean_text, intent)
                st.markdown(f'<div class="transcript-box"><strong>Transcript:</strong> {transcript}</div>', unsafe_allow_html=True)
                c1, c2 = st.columns(2, gap="medium")
                c1.metric("Predicted Intent", intent)
                c2.metric("Confidence", f"{confidence * 100:.1f}%")
                if slots:
                    pills = "".join(f'<span class="slot-pill"><strong>{k}:</strong> {v}</span>' for k, v in slots.items())
                    st.markdown(f"**Extracted Slots**<br>{pills}", unsafe_allow_html=True)
                else:
                    st.markdown("**Extracted Slots:** None detected")
                st.json({"utterance": transcript, "intent": intent, "confidence": round(confidence, 4), "slots": slots})
            elif audio_source is not None:
                st.warning("No speech detected. Please try again.")
            else:
                st.markdown('<div class="empty-state-box">Record a voice command, upload an audio clip, or type text on the left to view the parsed intent and slots.</div>', unsafe_allow_html=True)

with tab_eval:
    with st.container(border=True):
        st.markdown(card_title("Test Set Evaluation", BAR_SVG), unsafe_allow_html=True)
        eval_col1, eval_col2 = st.columns([3, 1], gap="medium")
        with eval_col1:
            use_asr = st.checkbox("Include Whisper ASR on real audio files (slower)", value=False)
        with eval_col2:
            run_eval = st.button("Run Evaluation", type="primary", use_container_width=True)

        if run_eval:
            if not os.path.exists("data/dataset.json"):
                st.error("`data/dataset.json` not found. Run `python scripts/prepare_slurp.py` first.")
            else:
                try:
                    with st.spinner("Evaluating models on test split..."):
                        df = run_comparison("data/dataset.json", use_asr=use_asr)
                        active_label = f"{active_intent.upper()} + {active_slot.upper()}"
                        if df.empty or active_label not in df["Pipeline"].values:
                            extra = evaluate_pipeline(active_intent, active_slot, "data/dataset.json", use_asr)
                            df = pd.concat([df, pd.DataFrame([extra])], ignore_index=True)
                        st.session_state["eval_df"] = df
                except Exception as e:
                    st.error(f"Evaluation failed: {e}")

        if "eval_df" in st.session_state:
            if st.session_state["eval_df"].empty:
                st.warning("No evaluation rows generated. Train a model first.")
            else:
                st.dataframe(st.session_state["eval_df"], hide_index=True, use_container_width=True)
