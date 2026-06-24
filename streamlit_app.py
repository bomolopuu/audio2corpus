import io
import pandas as pd
import streamlit as st
import librosa
import torch
from pydub import AudioSegment
from transformers import AutoProcessor, AutoModelForCTC

st.set_page_config(page_title="Audio2Corpus", layout="wide")
st.title("Audio2Corpus — Транскрипция Ngen")

SEGMENT_OPTIONS = {
    "50 мс": 50,
    "100 мс": 100,
    "200 мс": 200,
    "30 сек": 30000,
}


@st.cache_resource(show_spinner="Загрузка модели…")
def load_model():
    processor = AutoProcessor.from_pretrained("mms-meta/mms-zeroshot-300m")
    model = AutoModelForCTC.from_pretrained("mms-meta/mms-zeroshot-300m")
    return processor, model


def split_audio(audio: AudioSegment, segment_ms: int) -> list[AudioSegment]:
    return [
        audio[start : min(start + segment_ms, len(audio))]
        for start in range(0, len(audio), segment_ms)
    ]


def transcribe_waveform(waveform, processor, model) -> str:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    inputs = processor(waveform, sampling_rate=16000, return_tensors="pt", padding=True)
    inputs = inputs.to(device)
    with torch.no_grad():
        logits = model(inputs.input_values).logits
    ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(ids, skip_special_tokens=True)[0]


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Настройки")
    seg_label = st.radio("Длина сегмента", list(SEGMENT_OPTIONS.keys()), index=2)
    segment_ms = SEGMENT_OPTIONS[seg_label]

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Загрузите аудио", type=["wav", "mp3", "ogg", "m4a", "flac"]
)
vocab_file = st.file_uploader(
    "Словарный файл (необязательно)", type=["txt"], help="Vocabulary для MMS zeroshot"
)

if uploaded:
    st.audio(uploaded)

    if st.button("Транскрибировать", type="primary"):
        processor, model = load_model()

        raw = uploaded.read()
        audio = AudioSegment.from_file(io.BytesIO(raw))
        if audio.frame_rate != 16000:
            audio = audio.set_frame_rate(16000)
        audio = audio.set_channels(1)

        segments = split_audio(audio, segment_ms)
        results = []
        bar = st.progress(0, text="Транскрибирую сегменты…")

        for i, seg in enumerate(segments):
            buf = io.BytesIO()
            seg.export(buf, format="wav")
            buf.seek(0)
            waveform, _ = librosa.load(buf, sr=16000, mono=True)
            text = transcribe_waveform(waveform, processor, model)

            audio_buf = io.BytesIO()
            seg.export(audio_buf, format="wav")

            results.append(
                {
                    "idx": i,
                    "start_ms": i * segment_ms,
                    "end_ms": min((i + 1) * segment_ms, len(audio)),
                    "transcription": text,
                    "audio_bytes": audio_buf.getvalue(),
                }
            )
            bar.progress((i + 1) / len(segments), text=f"Сегмент {i+1}/{len(segments)}")

        bar.empty()
        st.session_state.results = results
        # clear any old edits
        for key in list(st.session_state.keys()):
            if key.startswith("edit_"):
                del st.session_state[key]

# ── Transcription editor ──────────────────────────────────────────────────────
if "results" in st.session_state and st.session_state.results:
    st.divider()
    st.subheader("Транскрипции — редактирование")

    for item in st.session_state.results:
        key = f"edit_{item['idx']}"
        col_audio, col_text = st.columns([2, 5])
        with col_audio:
            st.audio(item["audio_bytes"], format="audio/wav")
            st.caption(f"{item['start_ms']}–{item['end_ms']} мс")
        with col_text:
            st.text_input(
                f"Сегмент {item['idx'] + 1}",
                value=st.session_state.get(key, item["transcription"]),
                key=key,
                label_visibility="collapsed",
            )

    st.divider()

    # ── Export ────────────────────────────────────────────────────────────────
    rows = [
        {
            "segment": r["idx"] + 1,
            "start_ms": r["start_ms"],
            "end_ms": r["end_ms"],
            "transcription": st.session_state.get(f"edit_{r['idx']}", r["transcription"]),
        }
        for r in st.session_state.results
    ]
    df = pd.DataFrame(rows)

    col_prev, col_dl = st.columns([3, 1])
    with col_prev:
        st.dataframe(df, use_container_width=True, hide_index=True)
    with col_dl:
        st.download_button(
            "Скачать корпус (CSV)",
            df.to_csv(index=False),
            file_name="corpus.csv",
            mime="text/csv",
        )
