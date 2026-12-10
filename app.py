import streamlit as st
from openai import OpenAI
from gradio_client import Client, handle_file
import os
import tempfile
import json
import re
import io
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

# ==========================================
# 1. PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="AuraTune | Music Generation & Audio Analysis",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "song_data" not in st.session_state:
    st.session_state.song_data = None
if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None

# ==========================================
# 2. CLEAN STUDIO CSS
# ==========================================
with open(os.path.join(os.path.dirname(__file__), "style.css"), "r", encoding="utf-8") as css_file:
    st.markdown(f"<style>{css_file.read()}</style>", unsafe_allow_html=True)

# ==========================================
# 3. SIDEBAR: PARAMETERS & BACKUP
# ==========================================
@st.cache_data(show_spinner=False, ttl=300)
def validate_openrouter_key(key):
    import urllib.request
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/auth/key",
        headers={"Authorization": f"Bearer {key.strip()}"}
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
        return True, "Key verified"
    except urllib.error.HTTPError as e:
        if e.code == 401:
            return False, "Invalid API key"
        return False, f"Could not verify key (HTTP {e.code})"
    except Exception:
        return False, "Could not verify key"

with st.sidebar:
    st.markdown("### Configuration")
    api_key = st.text_input("OpenRouter API Key", type="password", placeholder="sk-or-v1-...")
    hf_token = st.text_input("Hugging Face Token (Optional)", type="password", placeholder="hf_...")
    if api_key:
        ok, msg = validate_openrouter_key(api_key)
        if ok:
            st.success(msg, icon="✅")
        else:
            st.error(msg, icon="❌")

    st.divider()
    st.markdown("#### Musical Parameters")
    genre = st.selectbox(
        "Genre",
        ["Blues Rock", "Alternative Rock", "Progressive Metal", "Indie City Pop", "Acoustic Ballad", "Lo-Fi Chillhop", "Dark Synthwave"]
    )
    instruments = st.multiselect(
        "Instruments",
        ["Electric Guitar", "Clean Stratocaster", "Acoustic Guitar", "Bass Guitar", "Drums", "Synthesizer", "Piano"],
        default=["Electric Guitar", "Bass Guitar", "Drums"]
    )
    vocal_style = st.selectbox(
        "Vocal Style",
        [
            "male vocal, soulful, expressive, raspy rock singing",
            "male vocal, energetic, melodic, clear rock singing",
            "female vocal, warm, emotional, soulful singing",
            "female vocal, bright, upbeat, pop singing",
            "instrumental only (no vocals)"
        ]
    )
    song_duration = st.slider("Duration (seconds)", min_value=30, max_value=120, value=60, step=15)

    st.divider()
    st.markdown("#### Backup Audio")
    backup_audio = st.file_uploader("Load existing track for analysis (.wav, .mp3)", type=["wav", "mp3"])
    if backup_audio is not None:
        st.session_state.audio_bytes = backup_audio.read()
        st.caption("Loaded backup file into audio analyzer.")

# ==========================================
# 4. SONG PLAN & MOOD ENGINE (LLM)
# ==========================================
def generate_song_plan(key, prompt, genre, instruments, vocal_vibe):
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key.strip())

    system_prompt = """You are a songwriter and music producer assistant.
    Return ONLY a valid JSON object with these exact keys:
    {
      "primary_emotion": "e.g., Restless Hope",
      "emotion_score": 94,
      "secondary_emotion": "e.g., Quiet Nostalgia",
      "emotion_vector": {"Valence": 82, "Arousal": 90, "Tension": 65, "Melancholy": 45, "Drive": 92, "Warmth": 78},
      "title": "Song Title",
      "key_signature": "e.g., E Minor",
      "bpm": 122,
      "chords": "e.g., Em - G - D - A",
      "style_tags": ["Blues Rock", "Soulful Vocals", "Overdriven Guitar", "Studio Mix"],
      "lyrics_lines": [
        "[verse]",
        "First line of verse one",
        "Second line of verse one",
        "Third line of verse one",
        "Fourth line of verse one",
        "[chorus]",
        "First line of chorus",
        "Second line of chorus",
        "Third line of chorus",
        "Fourth line of chorus",
        "[bridge]",
        "First line of bridge",
        "Second line of bridge",
        "[outro]",
        "Final fading line"
      ]
    }
    Put the lyrics as an array of strings inside "lyrics_lines" so JSON formatting stays valid. Write lyrics that fit the user's prompt."""

    user_msg = f"Prompt: {prompt}\nGenre: {genre}\nInstruments: {', '.join(instruments)}\nVocal Style: {vocal_vibe}"

    models = [
        "meta-llama/llama-3.3-70b-instruct:free",
        "google/gemma-3-27b-it:free",
        "mistralai/mistral-small-3.1-24b-instruct:free",
        "openai/gpt-4o-mini"
    ]

    last_err = ""
    for m in models:
        try:
            res = client.chat.completions.create(
                model=m,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_msg}],
                temperature=0.7
            )
            raw = res.choices[0].message.content.strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                raw = match.group(0)
            data = json.loads(raw)

            lines = data.get("lyrics_lines", [])
            if isinstance(lines, list) and len(lines) > 0:
                data["lyrics"] = "\n".join(lines)
            elif not data.get("lyrics"):
                data["lyrics"] = f"[verse]\n{prompt}\n\n[chorus]\n{data.get('primary_emotion', 'Steady rhythm')}"
            return data
        except Exception as e:
            last_err = str(e)
            continue
    raise Exception(f"Song plan error: {last_err}")

# ==========================================
# 5. AUDIO SYNTHESIS (ACE-STEP v1.5)
# ==========================================
def detect_audio_format(audio_bytes):
    if audio_bytes[:4] == b"fLaC":
        return "flac", "audio/flac"
    if audio_bytes[:4] == b"RIFF":
        return "wav", "audio/wav"
    return "mp3", "audio/mpeg"


def generate_real_ai_song_acestep(
    style_prompt,
    lyrics_text,
    duration_sec,
    is_instrumental=False,
    hf_token="",
    audio_mode="None",
    uploaded_audio_path=None,
    seed_strength=0.75
):
    import base64
    import urllib.request

    final_lyrics = "[Instrumental]" if is_instrumental else lyrics_text

    if hf_token and hf_token.strip():
        try:
            client = Client("ACE-Music/Ace-Step-v1.5", token=hf_token.strip())
        except TypeError:
            client = Client("ACE-Music/Ace-Step-v1.5", hf_token=hf_token.strip())
    else:
        client = Client("ACE-Music/Ace-Step-v1.5")

    gen_mode = "custom"
    task_type = "text2music"
    ref_audio = None
    src_audio = None

    if uploaded_audio_path and os.path.exists(uploaded_audio_path) and audio_mode != "None":
        audio_handle = handle_file(uploaded_audio_path)
        if audio_mode == "Style Reference":
            ref_audio = audio_handle
        elif audio_mode == "Audio Seed":
            gen_mode = "cover"
            task_type = "cover"
            src_audio = audio_handle

    result = client.predict(
        selected_model="acestep-v15-xl-turbo",
        generation_mode=gen_mode,
        simple_query_input="",
        param_4=style_prompt,
        param_5=final_lyrics,
        param_9="unknown",
        param_14=ref_audio,
        param_15=float(duration_sec),
        param_16=1,
        param_17=src_audio,
        param_18="",
        param_22=float(seed_strength),
        param_23=task_type,
        param_30="flac",
        param_47="vocals",
        api_name="/generation_wrapper"
    )

    item = result[0] if isinstance(result, (list, tuple)) and len(result) > 0 else result
    if isinstance(item, dict):
        item = item.get("path") or item.get("audio") or item.get("url")

    if item is None:
        status_msg = result[10] if isinstance(result, (list, tuple)) and len(result) > 10 else "No audio returned"
        raise RuntimeError(f"ACE-Step returned no audio: {status_msg}")

    if isinstance(item, str) and "base64," in item:
        return base64.b64decode(item.split("base64,", 1)[1])
    if isinstance(item, str) and os.path.exists(item):
        with open(item, "rb") as f:
            return f.read()
    if isinstance(item, str) and item.startswith(("http://", "https://")):
        with urllib.request.urlopen(item) as resp:
            return resp.read()

    raise ValueError(f"Unexpected audio output type: {type(item).__name__}")

# ==========================================
# 6. AUDIO SIGNAL ANALYSIS (LIBROSA)
# ==========================================
def analyze_and_plot_dsp_suite(wav_bytes, emotion_vector):
    y, sr = librosa.load(io.BytesIO(wav_bytes), duration=60)

    rms = librosa.feature.rms(y=y)[0]
    times = librosa.times_like(rms, sr=sr)
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]

    y_harmonic, y_percussive = librosa.effects.hpss(y)
    rms_harm = librosa.feature.rms(y=y_harmonic)[0]
    rms_perc = librosa.feature.rms(y=y_percussive)[0]

    chroma = librosa.feature.chroma_stft(y=y_harmonic, sr=sr)

    peak_amp = float(np.max(np.abs(y)))
    rms_mean = float(np.mean(rms))
    lufs_est = round(20 * np.log10(rms_mean + 1e-9) - 0.691, 1)
    crest_db = round(20 * np.log10((peak_amp / (rms_mean + 1e-9)) + 1e-9), 1)
    tempo_est, _ = librosa.beat.beat_track(y=y_percussive, sr=sr)
    detected_bpm = round(float(np.ndim(tempo_est) and tempo_est[0] or tempo_est), 1)

    plt.style.use("dark_background")
    fig_dsp, axes = plt.subplots(2, 2, figsize=(13, 7), facecolor="#111317")
    plt.subplots_adjust(hspace=0.38, wspace=0.22)

    ax1 = axes[0, 0]
    librosa.display.waveshow(y, sr=sr, ax=ax1, color="#5b8def", alpha=0.55)
    ax1.plot(times, rms * 2.5, color="#dfaa68", linewidth=1.5, label="RMS envelope")
    ax1.set_title("Waveform & RMS Envelope", fontsize=10, color="#e5e7eb", loc="left")
    ax1.set_facecolor("#171a21")
    ax1.legend(loc="upper right", fontsize=8, frameon=False)
    ax1.grid(color="#242934", linestyle="--", linewidth=0.5)

    ax2 = axes[0, 1]
    img2 = librosa.display.specshow(chroma, y_axis="chroma", x_axis="time", ax=ax2, cmap="YlGnBu")
    ax2.set_title("Chromagram (Pitch Classes)", fontsize=10, color="#e5e7eb", loc="left")
    ax2.set_facecolor("#171a21")
    fig_dsp.colorbar(img2, ax=ax2, format="%0.1f")

    ax3 = axes[1, 0]
    ax3.plot(times, rms_harm, color="#68b59a", linewidth=1.4, label="Harmonic")
    ax3.plot(times, rms_perc, color="#d9776c", linewidth=1.4, label="Percussive")
    ax3.set_title("Harmonic vs. Percussive Energy", fontsize=10, color="#e5e7eb", loc="left")
    ax3.set_facecolor("#171a21")
    ax3.legend(loc="upper right", fontsize=8, frameon=False)
    ax3.grid(color="#242934", linestyle="--", linewidth=0.5)

    ax4 = axes[1, 1]
    ax4.plot(times, cent, color="#dfaa68", linewidth=1.3, label="Spectral centroid")
    ax4.plot(times, rolloff, color="#8fa3c8", linewidth=1.1, linestyle="--", label="85% rolloff")
    ax4.set_title("Spectral Centroid & Rolloff (Hz)", fontsize=10, color="#e5e7eb", loc="left")
    ax4.set_ylabel("Hz")
    ax4.set_facecolor("#171a21")
    ax4.legend(loc="upper right", fontsize=8, frameon=False)
    ax4.grid(color="#242934", linestyle="--", linewidth=0.5)

    if not isinstance(emotion_vector, dict) or len(emotion_vector) < 4:
        emotion_vector = {"Valence": 78, "Arousal": 88, "Tension": 64, "Melancholy": 52, "Drive": 91, "Warmth": 80}

    labels = list(emotion_vector.keys())
    values = [float(v) for v in emotion_vector.values()]
    values += values[:1]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    fig_radar, ax_r = plt.subplots(figsize=(4.3, 4.3), subplot_kw=dict(polar=True), facecolor="#111317")
    ax_r.set_facecolor("#171a21")
    ax_r.plot(angles, values, color="#d49b54", linewidth=2)
    ax_r.fill(angles, values, color="#d49b54", alpha=0.2)
    ax_r.set_xticks(angles[:-1])
    ax_r.set_xticklabels(labels, color="#d8dce6", fontsize=8.5)
    ax_r.set_yticklabels([])
    ax_r.grid(color="#292e3b", linestyle="--", linewidth=0.6)
    ax_r.spines["polar"].set_color("#394050")
    ax_r.set_title("Mood Profile", color="#e5e7eb", fontsize=10, pad=14)

    metrics = {
        "lufs": f"{lufs_est} LUFS",
        "crest": f"{crest_db} dB",
        "centroid": f"{int(np.mean(cent))} Hz",
        "zcr": f"{round(float(np.mean(zcr)), 4)}",
        "detected_bpm": f"{detected_bpm} BPM"
    }
    return fig_dsp, fig_radar, metrics

def format_lyrics_html(lyrics_str):
    if not lyrics_str or not lyrics_str.strip():
        return "<div class='lyrics-sheet'>No lyrics generated.</div>"

    html_lines = ["<div class='lyrics-sheet'>"]
    for line in lyrics_str.split("\n"):
        clean = line.strip()
        if not clean:
            html_lines.append("<br>")
        elif clean.startswith("[") and clean.endswith("]"):
            html_lines.append(f"<div><span class='section-badge'>{clean}</span></div>")
        else:
            html_lines.append(f"<div>{clean}</div>")
    html_lines.append("</div>")
    return "".join(html_lines)

# ==========================================
# 7. MAIN WORKSPACE
# ==========================================
st.markdown('<div class="page-title">AuraTune</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Generate lyrics, chords, and audio tracks, then inspect spectral and rhythmic features.</div>', unsafe_allow_html=True)

user_prompt = st.text_area(
    "Prompt or concept",
    placeholder="e.g., Standing under stage lights in an empty room after rehearsal, plugging a guitar into a warm amp...",
    height=100
)

with st.expander("Optional Reference or Seed Audio", expanded=False):
    uploaded_audio = st.file_uploader(
        "Upload a reference track or clip (.wav, .mp3, .flac, .ogg)",
        type=["wav", "mp3", "flac", "ogg"],
        key="seed_audio_uploader"
    )
    audio_mode = "None"
    seed_strength = 0.75

    if uploaded_audio is not None:
        st.audio(uploaded_audio)
        col_m1, col_m2 = st.columns([1.2, 1])
        with col_m1:
            audio_mode = st.radio(
                "Audio usage mode",
                ["Style Reference", "Audio Seed"],
                horizontal=True,
                help="Style Reference guides the sound/timbre; Audio Seed generates a track based on the uploaded clip."
            )
        with col_m2:
            if audio_mode == "Audio Seed":
                seed_strength = st.slider(
                    "Seed strength",
                    min_value=0.1,
                    max_value=1.0,
                    value=0.75,
                    step=0.05,
                    help="Higher values stay closer to the input audio."
                )

if st.button("Generate Track", use_container_width=True):
    if not api_key:
        st.error("Please enter your OpenRouter API key in the sidebar.")
    elif not user_prompt.strip():
        st.warning("Please enter a prompt first.")
    else:
        with st.spinner("Generating song structure, lyrics, and musical metadata..."):
            try:
                st.session_state.song_data = generate_song_plan(api_key, user_prompt, genre, instruments, vocal_style)
            except Exception as e:
                st.error(str(e))
                st.stop()

        data = st.session_state.song_data
        style_prompt = f"{genre}, {', '.join(instruments)}, {vocal_style}, {data.get('primary_emotion', 'expressive')}, {data.get('bpm', 110)} BPM"
        is_inst = "instrumental" in vocal_style.lower()

        with st.spinner("Generating audio with ACE-Step (this can take ~35–55 seconds)..."):
            temp_audio_path = None
            try:
                if uploaded_audio is not None and audio_mode != "None":
                    ext = os.path.splitext(uploaded_audio.name)[1] or ".wav"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                        tmp.write(uploaded_audio.getvalue())
                        temp_audio_path = tmp.name

                st.session_state.audio_bytes = generate_real_ai_song_acestep(
                    style_prompt=style_prompt,
                    lyrics_text=data.get("lyrics", ""),
                    duration_sec=song_duration,
                    is_instrumental=is_inst,
                    hf_token=hf_token,
                    audio_mode=audio_mode,
                    uploaded_audio_path=temp_audio_path,
                    seed_strength=seed_strength
                )
            except Exception as e:
                st.error(f"Audio generation failed ({type(e).__name__}): {e}")
            finally:
                if temp_audio_path and os.path.exists(temp_audio_path):
                    os.remove(temp_audio_path)

# ==========================================
# 8. OUTPUT & AUDIO ANALYSIS
# ==========================================
if st.session_state.song_data:
    data = st.session_state.song_data
    st.divider()

    st.markdown(f"### {data.get('title', 'Untitled Track')}")
    tags = data.get("style_tags", [genre] + instruments[:2])
    tags_html = "".join([f'<span class="tag-chip">{t}</span>' for t in tags])
    st.markdown(tags_html, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-label">Primary Mood</div>
            <div class="info-value">{data.get('primary_emotion', 'Expressive')}</div>
            <div class="info-sub">Confidence: {data.get('emotion_score', 94)}%</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-label">Key</div>
            <div class="info-value">{data.get('key_signature', 'E Minor')}</div>
            <div class="info-sub">Secondary: {data.get('secondary_emotion', 'Reflective')}</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-label">Tempo</div>
            <div class="info-value">{data.get('bpm', 120)} BPM</div>
            <div class="info-sub">4/4 time</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-label">Chords</div>
            <div class="info-value">{data.get('chords', 'Em - G - D - A')}</div>
            <div class="info-sub">Suggested progression</div>
        </div>
        """, unsafe_allow_html=True)

    col_left, col_mid, col_right = st.columns([1.35, 1.1, 1.55], gap="medium")

    if st.session_state.audio_bytes:
        fig_dsp, fig_radar, dsp_metrics = analyze_and_plot_dsp_suite(
            st.session_state.audio_bytes,
            data.get("emotion_vector", {})
        )

        with col_left:
            st.markdown("#### Audio Output")
            audio_ext, audio_mime = detect_audio_format(st.session_state.audio_bytes)
            st.audio(st.session_state.audio_bytes, format=audio_mime)
            st.download_button(
                f"Download .{audio_ext.upper()}",
                data=st.session_state.audio_bytes,
                file_name=f"{data.get('title', 'song').replace(' ', '_')}.{audio_ext}",
                mime=audio_mime,
                use_container_width=True
            )

            st.write("")
            st.markdown("#### Signal Metrics")
            m_a, m_b = st.columns(2)
            m_a.markdown(f"<div class='stat-tile'><div class='stat-val'>{dsp_metrics['lufs']}</div><div class='stat-lbl'>Est. Loudness</div></div>", unsafe_allow_html=True)
            m_b.markdown(f"<div class='stat-tile'><div class='stat-val'>{dsp_metrics['crest']}</div><div class='stat-lbl'>Crest Factor</div></div>", unsafe_allow_html=True)
            st.write("")
            m_c, m_d = st.columns(2)
            m_c.markdown(f"<div class='stat-tile'><div class='stat-val'>{dsp_metrics['centroid']}</div><div class='stat-lbl'>Spectral Centroid</div></div>", unsafe_allow_html=True)
            m_d.markdown(f"<div class='stat-tile'><div class='stat-val'>{dsp_metrics['zcr']}</div><div class='stat-lbl'>Zero-Crossing Rate</div></div>", unsafe_allow_html=True)

        with col_mid:
            st.markdown("#### Mood Profile")
            st.pyplot(fig_radar)

    with col_right:
        st.markdown("#### Lyrics")
        st.markdown(format_lyrics_html(data.get("lyrics", "")), unsafe_allow_html=True)

    if st.session_state.audio_bytes:
        st.write("")
        st.markdown("### Audio Feature Analysis")
        st.pyplot(fig_dsp)