import streamlit as st
from openai import OpenAI
from gradio_client import Client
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
<<<<<<< HEAD
        if st.button("📥 Load Backup Into DSP Bus", use_container_width=True):
            st.session_state.audio_bytes = backup_audio.getvalue()
            st.success("Backup master loaded into DSP bus.")
=======
        st.session_state.audio_bytes = backup_audio.read()
        st.caption("Loaded backup file into audio analyzer.")

>>>>>>> origin/main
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
<<<<<<< HEAD
# 5. ACE-STEP NEURAL AUDIO SYNTHESIS (TEXT-TO-MUSIC ONLY)
=======
# 5. AUDIO SYNTHESIS (ACE-STEP v1.5)
>>>>>>> origin/main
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
    bpm=120,
):
    import base64
    import urllib.request

    token = hf_token.strip() if hf_token and hf_token.strip() else None

    candidate_spaces = [
        "ACE-Music/ACE-Step",
        "ACE-Music/Ace-Step-v1.5",
        "multimodalart/Ace-Step-v1.5",
    ]
    preferred_endpoints = [
        "/__call__",
        "/text2music",
        "/generation_wrapper",
        "/generate_music",
    ]

    errors = []

    for space_id in candidate_spaces:
        try:
            client = Client(space_id, token=token)
            api_info = client.view_api(return_format="dict")
            endpoints = api_info.get("named_endpoints", {})

            ep = next((e for e in preferred_endpoints if e in endpoints), None)
            if not ep:
                raise RuntimeError(
                    f"No supported generation endpoint found. Available: {list(endpoints.keys())}"
                )

            is_v1 = space_id == "ACE-Music/ACE-Step"
            final_lyrics = ("[inst]" if is_v1 else "[Instrumental]") if is_instrumental else lyrics_text

<<<<<<< HEAD
            params = endpoints[ep].get("parameters", [])
            kwargs = {}
=======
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
>>>>>>> origin/main

            for p in params:
                pname = p.get("parameter_name")
                if not pname:
                    continue

                label_low = (p.get("label") or "").lower()
                name_low = pname.lower()
                comp_low = (p.get("component") or "").lower()
                py_type = (p.get("python_type") or {}).get("type", "")
                has_default = p.get("parameter_has_default", False)
                default_val = p.get("parameter_default")

                # 1. File / Audio upload components -> always disabled (None)
                if comp_low in ("audio", "file") or "filepath" in py_type:
                    kwargs[pname] = None
                # 2. v1.5 simple mode field -> keep empty so custom prompt/lyrics are used
                elif name_low == "simple_query_input" or "simple" in label_low:
                    kwargs[pname] = ""
                # 3. Duration (checked BEFORE generic audio/prompt rules)
                elif "duration" in name_low or "duration" in label_low:
                    kwargs[pname] = float(duration_sec)
                # 4. BPM from Section 4 (if supported by the Space)
                elif name_low == "bpm" or label_low == "bpm":
                    kwargs[pname] = int(bpm) if py_type == "int" else (float(bpm) if py_type == "float" else str(bpm))
                # 5. Generation mode & task type (v1.5)
                elif "generation" in label_low and "mode" in label_low:
                    kwargs[pname] = "custom"
                elif "task" in label_low and "type" in label_low:
                    kwargs[pname] = "text2music"
                # 6. Style / tags / prompt
                elif name_low in ("prompt", "tags", "caption") or any(
                    k in label_low for k in ("caption", "prompt", "style", "tags")
                ):
                    kwargs[pname] = style_prompt
                # 7. Lyrics
                elif "lyric" in name_low or "lyric" in label_low:
                    kwargs[pname] = final_lyrics
                # 8. Instrumental toggle
                elif "instrumental" in name_low or "instrumental" in label_low:
                    kwargs[pname] = bool(is_instrumental)
                # 9. Everything else -> respect Space default or safe typed fallback
                elif has_default:
                    kwargs[pname] = default_val
                elif py_type == "str":
                    kwargs[pname] = ""
                elif py_type == "bool":
                    kwargs[pname] = False
                elif py_type in ("int", "float"):
                    kwargs[pname] = 0
                else:
                    kwargs[pname] = None

<<<<<<< HEAD
            result = client.predict(**kwargs, api_name=ep)

            item = result[0] if isinstance(result, (list, tuple)) and len(result) > 0 else result
            if isinstance(item, dict):
                item = item.get("path") or item.get("audio") or item.get("url")

            if item is None:
                status_msg = (
                    result[10]
                    if isinstance(result, (list, tuple)) and len(result) > 10
                    else str(result)
                )
                raise RuntimeError(f"Returned no audio: {status_msg}")

            if isinstance(item, str) and "base64," in item:
                return base64.b64decode(item.split("base64,", 1)[1])
            if isinstance(item, str) and os.path.exists(item):
                with open(item, "rb") as f:
                    return f.read()
            if isinstance(item, str) and item.startswith(("http://", "https://")):
                with urllib.request.urlopen(item) as resp:
                    return resp.read()

            raise ValueError(f"Unexpected audio output type: {type(item).__name__}")

        except Exception as e:
            errors.append(f"{space_id}: {e}")
            continue

    raise RuntimeError("All ACE-Step Spaces failed:\n" + "\n".join(errors))
=======
    raise ValueError(f"Unexpected audio output type: {type(item).__name__}")
>>>>>>> origin/main

# ==========================================
# 6. AUDIO SIGNAL ANALYSIS (LIBROSA)
# ==========================================
<<<<<<< HEAD
def plot_psychoacoustic_radar(emotion_vector):
    """Builds the 6-axis Psychoacoustic Radar Chart directly from Section 4's emotion vector."""
    default_vec = {
        "Valence": 78,
        "Arousal": 88,
        "Tension": 64,
        "Melancholy": 52,
        "Drive": 91,
        "Warmth": 80,
    }
    if not isinstance(emotion_vector, dict) or len(emotion_vector) < 4:
        emotion_vector = default_vec

    labels = list(emotion_vector.keys())
    values = []
    for v in emotion_vector.values():
        try:
            num = float(str(v).replace("%", "").strip())
            values.append(max(0.0, min(100.0, num)))
        except (ValueError, TypeError):
            values.append(50.0)

    values += values[:1]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    plt.style.use("dark_background")
    fig_radar, ax_r = plt.subplots(figsize=(4.5, 4.5), subplot_kw=dict(polar=True), facecolor="#080a10")
    ax_r.set_facecolor("#0d111a")
    ax_r.set_ylim(0, 100)
    ax_r.plot(angles, values, color="#00f2fe", linewidth=2.2)
    ax_r.fill(angles, values, color="#00f2fe", alpha=0.25)
    ax_r.set_xticks(angles[:-1])
    ax_r.set_xticklabels(labels, color="#e2e8f0", fontsize=9, fontfamily="monospace", fontweight="bold")
    ax_r.set_yticklabels([])
    ax_r.grid(color="#263044", linestyle="--")
    ax_r.spines["polar"].set_color("#00f2fe")
    ax_r.set_title("PSYCHOACOUSTIC VECTOR", color="#00f2fe", fontsize=10, fontfamily="monospace", fontweight="bold", pad=15)
    return fig_radar


def _load_audio_bytes_safe(audio_bytes, max_duration=120):
    """Loads WAV/FLAC/MP3 bytes into Librosa, falling back to a temp file if BytesIO decoding fails."""
    try:
        return librosa.load(io.BytesIO(audio_bytes), duration=max_duration)
    except Exception:
        ext, _ = detect_audio_format(audio_bytes)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name
            return librosa.load(tmp_path, duration=max_duration)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)


def analyze_and_plot_dsp_suite(audio_bytes):
    """
    Runs Digital Signal Processing (DSP) analysis on the generated/loaded audio track:
    1. Waveform + Dynamic RMS Envelope
    2. 12-Tone Chromagram (Pitch Class Energy)
    3. Harmonic vs. Percussive Source Separation (HPSS)
    4. Spectral Centroid & Rolloff Bandwidth
    """
    y, sr = _load_audio_bytes_safe(audio_bytes, max_duration=120)
    if y is None or y.size == 0:
        raise ValueError("Decoded audio buffer is empty.")

    # 1. Core Signal Telemetry
=======
def analyze_and_plot_dsp_suite(wav_bytes, emotion_vector):
    y, sr = librosa.load(io.BytesIO(wav_bytes), duration=60)

>>>>>>> origin/main
    rms = librosa.feature.rms(y=y)[0]
    times = librosa.times_like(rms, sr=sr)
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]

<<<<<<< HEAD
    # 2. Harmonic-Percussive Source Separation (HPSS)
=======
>>>>>>> origin/main
    y_harmonic, y_percussive = librosa.effects.hpss(y)
    rms_harm = librosa.feature.rms(y=y_harmonic)[0]
    rms_perc = librosa.feature.rms(y=y_percussive)[0]

<<<<<<< HEAD
    # 3. 12-Tone Chromagram
    chroma = librosa.feature.chroma_stft(y=y_harmonic, sr=sr)

    # 4. Mastering Engineering Metrics
=======
    chroma = librosa.feature.chroma_stft(y=y_harmonic, sr=sr)

>>>>>>> origin/main
    peak_amp = float(np.max(np.abs(y)))
    rms_mean = float(np.mean(rms))
    lufs_est = round(20 * np.log10(rms_mean + 1e-9) - 0.691, 1)
    crest_db = round(20 * np.log10((peak_amp / (rms_mean + 1e-9)) + 1e-9), 1)
    tempo_est, _ = librosa.beat.beat_track(y=y_percussive, sr=sr)
    tempo_arr = np.atleast_1d(tempo_est)
    detected_bpm = round(float(tempo_arr[0]) if tempo_arr.size > 0 else 0.0, 1)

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
<<<<<<< HEAD
    img2 = librosa.display.specshow(chroma, y_axis="chroma", x_axis="time", sr=sr, ax=ax2, cmap="cool")
    ax2.set_title("02 // 12-TONE CHROMAGRAM (HARMONIC PITCH ENERGY)", fontsize=9.5, color="#b465da", fontweight="bold", fontfamily="monospace")
    ax2.set_facecolor("#0d111a")
=======
    img2 = librosa.display.specshow(chroma, y_axis="chroma", x_axis="time", ax=ax2, cmap="YlGnBu")
    ax2.set_title("Chromagram (Pitch Classes)", fontsize=10, color="#e5e7eb", loc="left")
    ax2.set_facecolor("#171a21")
>>>>>>> origin/main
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

<<<<<<< HEAD
=======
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

>>>>>>> origin/main
    metrics = {
        "lufs": f"{lufs_est} LUFS",
        "crest": f"{crest_db} dB",
        "centroid": f"{int(np.mean(cent))} Hz",
        "zcr": f"{round(float(np.mean(zcr)), 4)}",
        "detected_bpm": f"{detected_bpm} BPM",
    }
    return fig_dsp, metrics


def format_lyrics_html(lyrics_str):
<<<<<<< HEAD
    """Formats lyrics into a glowing studio teleprompter box with safe HTML escaping."""
    import html

    if not lyrics_str or not lyrics_str.strip():
        return "<div class='lyric-container'>No lyrics generated.</div>"

    html_lines = ["<div class='lyric-container'>"]
=======
    if not lyrics_str or not lyrics_str.strip():
        return "<div class='lyrics-sheet'>No lyrics generated.</div>"

    html_lines = ["<div class='lyrics-sheet'>"]
>>>>>>> origin/main
    for line in lyrics_str.split("\n"):
        clean = line.strip()
        if not clean:
            html_lines.append("<br>")
        elif clean.startswith("[") and clean.endswith("]"):
<<<<<<< HEAD
            html_lines.append(f"<div><span class='lyric-tag'>{html.escape(clean)}</span></div>")
=======
            html_lines.append(f"<div><span class='section-badge'>{clean}</span></div>")
>>>>>>> origin/main
        else:
            html_lines.append(f"<div>{html.escape(clean)}</div>")
    html_lines.append("</div>")
    return "".join(html_lines)
# ==========================================
# 7. MAIN WORKSPACE
# ==========================================
<<<<<<< HEAD
st.markdown('<div class="hero-title">🎛️ AuraTune AI // DSP & Neural Music Workstation</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">SYS_PIPELINE: LLM_LYRIC_SYNTH -> ACE_STEP_DIFFUSION -> LIBROSA_HPSS_CHROMAGRAM_TELEMETRY</div>', unsafe_allow_html=True)
=======
st.markdown('<div class="page-title">AuraTune</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Generate lyrics, chords, and audio tracks, then inspect spectral and rhythmic features.</div>', unsafe_allow_html=True)
>>>>>>> origin/main

user_prompt = st.text_area(
    "Prompt or concept",
    placeholder="e.g., Standing under stage lights in an empty room after rehearsal, plugging a guitar into a warm amp...",
    height=100
)
<<<<<<< HEAD

if st.button("🚀 EXECUTE PIPELINE: SYNTHESIZE VOCALS, BAND & DSP TELEMETRY", use_container_width=True):
=======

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
>>>>>>> origin/main
    if not api_key:
        st.error("Please enter your OpenRouter API key in the sidebar.")
    elif not user_prompt.strip():
        st.warning("Please enter a prompt first.")
    else:
        with st.spinner("Generating song structure, lyrics, and musical metadata..."):
            try:
                st.session_state.song_data = generate_song_plan(api_key, user_prompt, genre, instruments, vocal_style)
                st.session_state.audio_bytes = None  # Clear previous track so audio & metadata never mismatch
            except Exception as e:
                st.error(str(e))
                st.stop()

        data = st.session_state.song_data
<<<<<<< HEAD
        prompt_parts = [
            genre,
            ", ".join(instruments),
            vocal_style,
            data.get("primary_emotion", "emotional"),
            f"{data.get('bpm', 120)} BPM",
            "studio master, high fidelity",
        ]
        style_prompt = ", ".join(part for part in prompt_parts if part and part.strip())
        is_inst = "instrumental" in vocal_style.lower()

        with st.spinner("🎙️ [STAGE 2/3] ACE-Step Diffusion Engine synthesizing Singing Vocals & Multi-Track Band (~35-55s)..."):
=======
        style_prompt = f"{genre}, {', '.join(instruments)}, {vocal_style}, {data.get('primary_emotion', 'expressive')}, {data.get('bpm', 110)} BPM"
        is_inst = "instrumental" in vocal_style.lower()

        with st.spinner("Generating audio with ACE-Step (this can take ~35–55 seconds)..."):
            temp_audio_path = None
>>>>>>> origin/main
            try:
                st.session_state.audio_bytes = generate_real_ai_song_acestep(
                    style_prompt=style_prompt,
                    lyrics_text=data.get("lyrics", ""),
                    duration_sec=song_duration,
                    is_instrumental=is_inst,
                    hf_token=hf_token,
                    bpm=data.get("bpm", 120),
                )
            except Exception as e:
<<<<<<< HEAD
                st.error(f"Audio Synthesis Error ({type(e).__name__}): {e}")

=======
                st.error(f"Audio generation failed ({type(e).__name__}): {e}")
            finally:
                if temp_audio_path and os.path.exists(temp_audio_path):
                    os.remove(temp_audio_path)
>>>>>>> origin/main

# ==========================================
# 8. OUTPUT & AUDIO ANALYSIS
# ==========================================
if st.session_state.song_data or st.session_state.audio_bytes:
    import html

    data = st.session_state.song_data or {}
    st.divider()
<<<<<<< HEAD
=======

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
>>>>>>> origin/main

    # Run DSP once if audio is available (works for both AI output and Section 3 Live Demo Backup)
    fig_dsp = None
    dsp_metrics = None
    dsp_error = None
    if st.session_state.audio_bytes:
        try:
            fig_dsp, dsp_metrics = analyze_and_plot_dsp_suite(st.session_state.audio_bytes)
        except Exception as e:
            dsp_error = str(e)

    if st.session_state.song_data:
        title_raw = str(data.get("title", "UNTITLED"))
        st.markdown(f"## 💿 MASTER TRACK // `{title_raw.upper()}`")
        tags = data.get("style_tags") or ([genre] + instruments[:2])
        tags_html = "".join(f'<span class="tag-pill">{html.escape(str(t))}</span>' for t in tags)
        st.markdown(tags_html, unsafe_allow_html=True)

        # Row 1: Primary Music Theory & Emotion Telemetry
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="studio-card">
                <div class="card-label">🎭 Dominant Emotion</div>
                <div class="card-value">{html.escape(str(data.get('primary_emotion', 'Euphoric')))}</div>
                <div class="card-sub">CONFIDENCE: {html.escape(str(data.get('emotion_score', 94)))}%</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="studio-card">
                <div class="card-label">🎹 Harmonic Key</div>
                <div class="card-value">{html.escape(str(data.get('key_signature', 'E Minor')))}</div>
                <div class="card-sub">UNDERTONE: {html.escape(str(data.get('secondary_emotion', 'Reflective')))}</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            measured_bpm_note = f"MEASURED: {dsp_metrics['detected_bpm']}" if dsp_metrics else "METER: 4/4 STANDARD"
            st.markdown(f"""
            <div class="studio-card">
                <div class="card-label">⏱️ Target Tempo</div>
                <div class="card-value">{html.escape(str(data.get('bpm', 120)))} BPM</div>
                <div class="card-sub">{html.escape(measured_bpm_note)}</div>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="studio-card">
                <div class="card-label">🎸 Chord Voicing</div>
                <div class="card-value">{html.escape(str(data.get('chords', 'Em - G - D - A')))}</div>
                <div class="card-sub">DIATONIC PROGRESSION</div>
            </div>
            """, unsafe_allow_html=True)

        # Row 2: Master Playback + Psychoacoustic Vector + Lyrics Teleprompter
        col_left, col_mid, col_right = st.columns([1.4, 1.1, 1.5], gap="medium")

        with col_left:
<<<<<<< HEAD
            st.markdown("#### 🎧 Neural Master Bus")
            if st.session_state.audio_bytes:
                audio_ext, audio_mime = detect_audio_format(st.session_state.audio_bytes)
                safe_filename = re.sub(r"[^A-Za-z0-9_-]+", "_", title_raw).strip("_") or "AuraTune_Track"
                st.audio(st.session_state.audio_bytes, format=audio_mime)
                st.download_button(
                    f"⬇️ EXPORT MASTER (.{audio_ext.upper()})",
                    data=st.session_state.audio_bytes,
                    file_name=f"{safe_filename}_Master.{audio_ext}",
                    mime=audio_mime,
                    use_container_width=True
                )

                if dsp_metrics:
                    st.write("")
                    st.markdown("#### 🎚️ Mastering & Signal Readout")
                    m_a, m_b = st.columns(2)
                    m_a.markdown(f"<div class='dsp-box'><div class='dsp-val'>{dsp_metrics['lufs']}</div><div class='dsp-lbl'>Integrated Loudness</div></div>", unsafe_allow_html=True)
                    m_b.markdown(f"<div class='dsp-box'><div class='dsp-val'>{dsp_metrics['crest']}</div><div class='dsp-lbl'>Dynamic Crest Factor</div></div>", unsafe_allow_html=True)
                    st.write("")
                    m_c, m_d = st.columns(2)
                    m_c.markdown(f"<div class='dsp-box'><div class='dsp-val'>{dsp_metrics['centroid']}</div><div class='dsp-lbl'>Spectral Centroid</div></div>", unsafe_allow_html=True)
                    m_d.markdown(f"<div class='dsp-box'><div class='dsp-val'>{dsp_metrics['zcr']}</div><div class='dsp-lbl'>Zero-Crossing Rate</div></div>", unsafe_allow_html=True)
                elif dsp_error:
                    st.warning(f"DSP analysis error: {dsp_error}")
            else:
                st.info("No audio on the master bus yet. Generate a track above or load a backup file from the sidebar.")

        with col_mid:
            st.markdown("#### 🕸️ Psychoacoustic Vector")
            fig_radar = plot_psychoacoustic_radar(data.get("emotion_vector", {}))
=======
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
>>>>>>> origin/main
            st.pyplot(fig_radar)
            plt.close(fig_radar)

<<<<<<< HEAD
        with col_right:
            st.markdown("#### 📝 Vocal Teleprompter & Structure")
            st.markdown(format_lyrics_html(data.get("lyrics", "")), unsafe_allow_html=True)

    else:
        # Backup-only DSP mode (user loaded a file in Section 3 before generating a song plan)
        st.markdown("## 🎧 BACKUP MASTER BUS // `STANDALONE DSP ANALYSIS`")
        audio_ext, audio_mime = detect_audio_format(st.session_state.audio_bytes)
        st.audio(st.session_state.audio_bytes, format=audio_mime)
        if dsp_metrics:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.markdown(f"<div class='dsp-box'><div class='dsp-val'>{dsp_metrics['detected_bpm']}</div><div class='dsp-lbl'>Detected Tempo</div></div>", unsafe_allow_html=True)
            m2.markdown(f"<div class='dsp-box'><div class='dsp-val'>{dsp_metrics['lufs']}</div><div class='dsp-lbl'>Integrated Loudness</div></div>", unsafe_allow_html=True)
            m3.markdown(f"<div class='dsp-box'><div class='dsp-val'>{dsp_metrics['crest']}</div><div class='dsp-lbl'>Dynamic Crest Factor</div></div>", unsafe_allow_html=True)
            m4.markdown(f"<div class='dsp-box'><div class='dsp-val'>{dsp_metrics['centroid']}</div><div class='dsp-lbl'>Spectral Centroid</div></div>", unsafe_allow_html=True)
            m5.markdown(f"<div class='dsp-box'><div class='dsp-val'>{dsp_metrics['zcr']}</div><div class='dsp-lbl'>Zero-Crossing Rate</div></div>", unsafe_allow_html=True)
        elif dsp_error:
            st.warning(f"DSP analysis error: {dsp_error}")

    # Row 3: Full-Width
=======
    with col_right:
        st.markdown("#### Lyrics")
        st.markdown(format_lyrics_html(data.get("lyrics", "")), unsafe_allow_html=True)

    if st.session_state.audio_bytes:
        st.write("")
        st.markdown("### Audio Feature Analysis")
        st.pyplot(fig_dsp)
>>>>>>> origin/main
