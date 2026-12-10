import base64
import html
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import zipfile

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from gradio_client import Client
from openai import OpenAI

# ==========================================
# 1. PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="AuraTune | Music Generation & Audio Analysis",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "song_data" not in st.session_state:
    st.session_state.song_data = None
if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None
if "original_audio_bytes" not in st.session_state:
    st.session_state.original_audio_bytes = None
if "history" not in st.session_state:
    st.session_state.history = []
if "prompt_text" not in st.session_state:
    st.session_state.prompt_text = ""

PROMPT_TEMPLATES = {
    "Custom": {
        "prompt": "",
        "genre": "Blues Rock",
        "instruments": ["Electric Guitar", "Bass Guitar", "Drums"],
        "vocal_style": "male vocal, soulful, expressive, raspy rock singing",
        "duration": 20,
    },
    "Neon City Pop (nostalgic)": {
        "prompt": "Driving through neon-lit Tokyo streets after midnight, feeling nostalgic but hopeful about what's next.",
        "genre": "Indie City Pop",
        "instruments": ["Clean Stratocaster", "Bass Guitar", "Drums", "Synthesizer"],
        "vocal_style": "female vocal, bright, upbeat, pop singing",
        "duration": 20,
    },
    "Rainy Lo-Fi (calm)": {
        "prompt": "Studying by a window on a rainy afternoon, calm and focused while the city blurs outside.",
        "genre": "Lo-Fi Chillhop",
        "instruments": ["Piano", "Bass Guitar", "Drums"],
        "vocal_style": "instrumental only (no vocals)",
        "duration": 20,
    },
    "Arena Rock (defiant)": {
        "prompt": "Standing on a rooftop after a hard year, shouting back at doubt with loud guitars and unstoppable energy.",
        "genre": "Alternative Rock",
        "instruments": ["Electric Guitar", "Bass Guitar", "Drums"],
        "vocal_style": "male vocal, energetic, melodic, clear rock singing",
        "duration": 20,
    },
    "Dark Synth Chase (tense)": {
        "prompt": "A midnight chase through empty tunnels, heart racing, shadows moving with every synth pulse.",
        "genre": "Dark Synthwave",
        "instruments": ["Synthesizer", "Bass Guitar", "Drums"],
        "vocal_style": "instrumental only (no vocals)",
        "duration": 20,
    },
}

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
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/auth/key",
        headers={"Authorization": f"Bearer {key.strip()}"},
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
            st.success(msg)
        else:
            st.error(msg)

    st.divider()
    st.markdown("#### Presets")
    preset_name = st.selectbox("Prompt template", list(PROMPT_TEMPLATES.keys()))
    if st.button("Apply Preset", use_container_width=True):
        p = PROMPT_TEMPLATES[preset_name]
        st.session_state["prompt_text"] = p["prompt"]
        st.session_state["genre_select"] = p["genre"]
        st.session_state["instruments_select"] = p["instruments"]
        st.session_state["vocal_select"] = p["vocal_style"]
        st.session_state["duration_slider"] = p["duration"]

    st.divider()
    st.markdown("#### Musical Parameters")
    genre_options = ["Blues Rock", "Alternative Rock", "Progressive Metal", "Indie City Pop", "Acoustic Ballad", "Lo-Fi Chillhop", "Dark Synthwave"]
    instrument_options = ["Electric Guitar", "Clean Stratocaster", "Acoustic Guitar", "Bass Guitar", "Drums", "Synthesizer", "Piano"]
    vocal_options = [
        "male vocal, soulful, expressive, raspy rock singing",
        "male vocal, energetic, melodic, clear rock singing",
        "female vocal, warm, emotional, soulful singing",
        "female vocal, bright, upbeat, pop singing",
        "instrumental only (no vocals)",
    ]
    if "genre_select" not in st.session_state:
        st.session_state["genre_select"] = "Blues Rock"
    if "instruments_select" not in st.session_state:
        st.session_state["instruments_select"] = ["Electric Guitar", "Bass Guitar", "Drums"]
    if "vocal_select" not in st.session_state:
        st.session_state["vocal_select"] = vocal_options[0]
    if "duration_slider" not in st.session_state:
        st.session_state["duration_slider"] = 20
    genre = st.selectbox("Genre", genre_options, key="genre_select")
    instruments = st.multiselect("Instruments", instrument_options, key="instruments_select")
    vocal_style = st.selectbox("Vocal Style", vocal_options, key="vocal_select")
    song_duration = st.slider("Duration (seconds)", min_value=15, max_value=30, step=5, key="duration_slider")
    st.caption("Free ZeroGPU: use 15-20s (longer can exceed daily quota).")

    st.divider()
    st.markdown("#### Backup Audio")
    backup_audio = st.file_uploader("Load existing track for analysis (.wav, .mp3)", type=["wav", "mp3"])
    if backup_audio is not None:
        if st.button("Load Backup Audio", use_container_width=True):
            st.session_state.audio_bytes = backup_audio.getvalue()
            st.session_state.song_data = None
            st.session_state["audio_is_demo_fallback"] = False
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
        "openai/gpt-4o-mini",
    ]

    last_err = ""
    for m in models:
        try:
            res = client.chat.completions.create(
                model=m,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_msg}],
                temperature=0.7,
                timeout=25,
            )
            raw = res.choices[0].message.content.strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                raw = match.group(0)
            data = json.loads(raw)

            lines = data.get("lyrics_lines", [])
            if isinstance(lines, list) and len(lines) > 0:
                data["lyrics"] = "\n".join(str(line) for line in lines)
            elif not data.get("lyrics"):
                data["lyrics"] = f"[verse]\n{prompt}\n\n[chorus]\n{data.get('primary_emotion', 'Steady rhythm')}"
            return data
        except Exception as e:
            last_err = str(e)
            continue
    raise Exception(f"Song plan error: {last_err}")

# ==========================================
# 5. AUDIO SYNTHESIS (ACE-STEP TEXT-TO-MUSIC)
# ==========================================
def detect_audio_format(audio_bytes):
    if audio_bytes[:4] == b"fLaC":
        return "flac", "audio/flac"
    if audio_bytes[:4] == b"RIFF":
        return "wav", "audio/wav"
    return "mp3", "audio/mpeg"


def _safe_int(value, default, min_v=None, max_v=None):
    try:
        num = int(float(str(value).strip().replace("%", "")))
    except Exception:
        num = default
    if min_v is not None:
        num = max(min_v, num)
    if max_v is not None:
        num = min(max_v, num)
    return num


def _synth_local_demo_wav(style_prompt, lyrics_text, duration_sec, bpm=120):
    sr = 22050
    duration_sec = max(10, min(int(duration_sec), 60))
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    audio = np.zeros_like(t)

    # simple chord pad based on bpm
    beat = 60.0 / max(40, _safe_int(bpm, 120, 40, 240))
    roots = [220.0, 196.0, 174.6, 196.0]  # A3 G3 F3 G3-ish
    for i, root in enumerate(roots):
        start = int(i * beat * 2 * sr)
        end = int(min(len(t), start + beat * 2 * sr))
        if start >= len(t):
            break
        tt = t[start:end] - t[start]
        chord = (0.18*np.sin(2*np.pi*root*tt) +
                 0.12*np.sin(2*np.pi*root*1.26*tt) +
                 0.10*np.sin(2*np.pi*root*1.5*tt))
        env = np.minimum(tt*6, 1.0) * np.exp(-tt*0.7)
        audio[start:end] += chord * env

    # bass pulse
    for i in range(int(duration_sec / beat)):
        start = int(i * beat * sr)
        end = int(min(len(t), start + beat * sr * 0.7))
        if start >= len(t):
            break
        tt = t[start:end] - t[start]
        root = roots[(i // 2) % len(roots)] / 2
        note = 0.22*np.sin(2*np.pi*root*tt) * np.exp(-tt*4)
        audio[start:end] += note

    # simple kick/hat
    for i in range(int(duration_sec / (beat/2))):
        start = int(i * (beat/2) * sr)
        if start >= len(t):
            break
        end = int(min(len(t), start + int(sr*0.06)))
        tt = np.arange(end-start) / sr
        if i % 2 == 0:
            audio[start:end] += 0.25*np.sin(2*np.pi*70*tt*np.exp(-tt*40)) * np.exp(-tt*25)
        else:
            noise = np.random.uniform(-1, 1, size=end-start) * np.exp(-tt*60) * 0.05
            audio[start:end] += noise

    # gentle noise texture so it's not empty
    audio += np.random.uniform(-0.01, 0.01, size=len(audio))
    audio = audio / (np.max(np.abs(audio)) + 1e-9) * 0.9

    buf = io.BytesIO()
    import wave
    pcm = (audio * 32767).astype(np.int16)
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def generate_real_ai_song_acestep(
    style_prompt,
    lyrics_text,
    duration_sec,
    is_instrumental=False,
    hf_token="",
    bpm=120,
):
    token = hf_token.strip() if hf_token and hf_token.strip() else None
    # Free ZeroGPU quota burns fast on longer clips; keep requests small/reliable.
    duration_sec = max(15, min(int(duration_sec), 30))

    candidate_spaces = [
        "multimodalart/Ace-Step-v1.5",
        "ACE-Music/Ace-Step-v1.5",
    ]
    preferred_endpoints = [
        "/generation_wrapper",
        "/text2music",
        "/generate_music",
        "/__call__",
    ]

    errors = []
    quota_hit = False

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

            is_v1 = space_id == "ACE-Step/ACE-Step"
            final_lyrics = ("[inst]" if is_v1 else "[Instrumental]") if is_instrumental else lyrics_text

            params = endpoints[ep].get("parameters", [])
            kwargs = {}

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

                if comp_low in ("audio", "file") or "filepath" in py_type:
                    kwargs[pname] = None
                elif name_low == "simple_query_input" or name_low.startswith("simple_"):
                    kwargs[pname] = "" if py_type == "str" else default_val
                elif "duration" in name_low or "duration" in label_low or "audio_length" in name_low:
                    kwargs[pname] = float(duration_sec)
                elif name_low == "bpm" or label_low == "bpm":
                    kwargs[pname] = int(bpm) if py_type == "int" else (float(bpm) if py_type == "float" else str(bpm))
                elif name_low == "generation_mode" or ("generation" in label_low and "mode" in label_low):
                    kwargs[pname] = "custom"
                elif name_low in ("task_type", "param_23") or ("task" in label_low and "type" in label_low):
                    kwargs[pname] = "text2music"
                elif name_low in ("prompt", "tags", "caption", "param_4") or any(
                    k in label_low for k in ("caption", "prompt", "style", "tags")
                ):
                    kwargs[pname] = style_prompt
                elif name_low in ("lyrics", "param_5") or "lyric" in name_low or "lyric" in label_low:
                    kwargs[pname] = final_lyrics
                elif "instrumental" in name_low or "instrumental" in label_low:
                    kwargs[pname] = bool(is_instrumental)
                elif name_low in ("format", "audio_format", "output_format", "param_30") or "audio format" in label_low:
                    kwargs[pname] = "mp3"
                elif name_low in ("manual_seeds", "seed") or (("seed" in label_low or "seed" in name_low) and "random" not in name_low):
                    kwargs[pname] = "" if py_type == "str" else default_val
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

            result = client.predict(**kwargs, api_name=ep)

            # find first usable audio output (some endpoints return audio at later index)
            item = None
            if isinstance(result, (list, tuple)):
                for cand in result:
                    if isinstance(cand, dict):
                        cand = cand.get("path") or cand.get("audio") or cand.get("url") or cand.get("name")
                    if isinstance(cand, str) and (os.path.exists(cand) or cand.startswith(("http://", "https://", "data:"))):
                        item = cand
                        break
                if item is None and len(result) > 0:
                    item = result[0]
                    if isinstance(item, dict):
                        item = item.get("path") or item.get("audio") or item.get("url")
            else:
                item = result
                if isinstance(item, dict):
                    item = item.get("path") or item.get("audio") or item.get("url")

            if item is None:
                status_msg = str(result)[:300]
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
            msg = str(e)
            errors.append(f"{space_id}: {msg}")
            if "ZeroGPU quota" in msg or "exceeded your free ZeroGPU quota" in msg.lower():
                quota_hit = True
            continue

    # Last-resort so the demo still works when HF Spaces are quota-limited/down.
    err_summary = " | ".join(errors[-2:])[:300] if errors else "unknown error"
    reason = "ZeroGPU quota/availability limited" if quota_hit else "HF Space unavailable/error"
    try:
        import streamlit as _st
        _st.session_state["audio_is_demo_fallback"] = True
        _st.session_state["audio_fallback_reason"] = f"{reason}: {err_summary}"
    except Exception:
        pass
    return _synth_local_demo_wav(style_prompt, lyrics_text, duration_sec, bpm=bpm)

# ==========================================
# 6. AUDIO SIGNAL ANALYSIS (LIBROSA)
# ==========================================
def plot_psychoacoustic_radar(emotion_vector):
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
    fig_radar, ax_r = plt.subplots(figsize=(4.3, 4.3), subplot_kw=dict(polar=True), facecolor="#111317")
    ax_r.set_facecolor("#171a21")
    ax_r.set_ylim(0, 100)
    ax_r.plot(angles, values, color="#d49b54", linewidth=2)
    ax_r.fill(angles, values, color="#d49b54", alpha=0.2)
    ax_r.set_xticks(angles[:-1])
    ax_r.set_xticklabels(labels, color="#d8dce6", fontsize=8.5)
    ax_r.set_yticklabels([])
    ax_r.grid(color="#292e3b", linestyle="--", linewidth=0.6)
    ax_r.spines["polar"].set_color("#394050")
    ax_r.set_title("Mood Profile", color="#e5e7eb", fontsize=10, pad=14)
    return fig_radar


def _load_audio_bytes_safe(audio_bytes, max_duration=120):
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


def _ffmpeg_path():
    p = shutil.which("ffmpeg")
    if p:
        return p
    common = r"C:\Users\zx600\Downloads\ffmpeg-2025-06-08-git-5fea5e3e11-essentials_build\bin\ffmpeg.exe"
    return common if os.path.exists(common) else None


def postprocess_audio_bytes(audio_bytes, trim_start=0.0, trim_end=None, fade_in_ms=0, fade_out_ms=0, normalize=False, target_peak=0.95):
    y, sr = _load_audio_bytes_safe(audio_bytes, max_duration=None)
    if y is None or y.size == 0:
        raise ValueError("Decoded audio buffer is empty.")
    duration = len(y) / sr
    start = max(0.0, min(float(trim_start), duration))
    end = duration if trim_end is None else max(start, min(float(trim_end), duration))
    y = y[int(start * sr):int(end * sr)]
    if y.size == 0:
        raise ValueError("Trim range is empty.")
    fi = max(0, int(sr * (fade_in_ms / 1000.0)))
    fo = max(0, int(sr * (fade_out_ms / 1000.0)))
    if fi > 0:
        n = min(fi, len(y))
        y[:n] *= np.linspace(0.0, 1.0, n, endpoint=False)
    if fo > 0:
        n = min(fo, len(y))
        y[-n:] *= np.linspace(1.0, 0.0, n, endpoint=True)
    if normalize:
        peak = float(np.max(np.abs(y))) or 1.0
        y = y * (float(target_peak) / peak)
    y = np.clip(y, -1.0, 1.0)
    return y, sr


def encode_audio_bytes(y, sr, fmt="wav"):
    fmt = (fmt or "wav").lower()
    if fmt == "wav":
        buf = io.BytesIO()
        import wave
        pcm = (np.clip(y, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm.tobytes())
        return buf.getvalue(), "audio/wav", "wav"

    if fmt != "mp3":
        raise ValueError("Unsupported export format.")

    ffmpeg = _ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("MP3 export needs ffmpeg (not found). Export WAV instead.")
    in_wav = out_mp3 = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_in:
            import wave
            pcm = (np.clip(y, -1.0, 1.0) * 32767).astype(np.int16)
            with wave.open(tmp_in, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sr))
                wf.writeframes(pcm.tobytes())
            in_wav = tmp_in.name
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_out:
            out_mp3 = tmp_out.name
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", in_wav, "-codec:a", "libmp3lame", "-b:a", "192k", out_mp3]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or proc.stdout or "ffmpeg failed").strip()[:400])
        with open(out_mp3, "rb") as f:
            return f.read(), "audio/mpeg", "mp3"
    finally:
        for p in (in_wav, out_mp3):
            if p and os.path.exists(p):
                os.remove(p)


def analyze_and_plot_dsp_suite(audio_bytes):
    y, sr = _load_audio_bytes_safe(audio_bytes, max_duration=120)
    if y is None or y.size == 0:
        raise ValueError("Decoded audio buffer is empty.")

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
    img2 = librosa.display.specshow(chroma, y_axis="chroma", x_axis="time", sr=sr, ax=ax2, cmap="YlGnBu")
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

    metrics = {
        "lufs": f"{lufs_est} LUFS",
        "crest": f"{crest_db} dB",
        "centroid": f"{int(np.mean(cent))} Hz",
        "zcr": f"{round(float(np.mean(zcr)), 4)}",
        "detected_bpm": f"{detected_bpm} BPM",
    }
    return fig_dsp, metrics


def format_lyrics_html(lyrics_str):
    if not lyrics_str or not lyrics_str.strip():
        return "<div class='lyrics-sheet'>No lyrics generated.</div>"

    html_lines = ["<div class='lyrics-sheet'>"]
    for line in lyrics_str.split("\n"):
        clean = line.strip()
        if not clean:
            html_lines.append("<br>")
        elif clean.startswith("[") and clean.endswith("]"):
            html_lines.append(f"<div><span class='section-badge'>{html.escape(clean)}</span></div>")
        else:
            html_lines.append(f"<div>{html.escape(clean)}</div>")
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
    height=100,
    key="prompt_text",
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
                st.session_state.audio_bytes = None
            except Exception as e:
                st.error(str(e))
                st.stop()

        data = st.session_state.song_data
        prompt_parts = [
            genre,
            ", ".join(instruments),
            vocal_style,
            data.get("primary_emotion", "expressive"),
            f"{data.get('bpm', 110)} BPM",
        ]
        style_prompt = ", ".join(part for part in prompt_parts if part and part.strip())
        is_inst = "instrumental" in vocal_style.lower()

        with st.spinner("Generating audio (ACE-Step). Free ZeroGPU can be limited; using 15-20s is best..."):
            try:
                st.session_state["audio_is_demo_fallback"] = False
                st.session_state["audio_fallback_reason"] = ""
                st.session_state.audio_bytes = generate_real_ai_song_acestep(
                    style_prompt=style_prompt,
                    lyrics_text=data.get("lyrics", ""),
                    duration_sec=song_duration,
                    is_instrumental=is_inst,
                    hf_token=hf_token,
                    bpm=_safe_int(data.get("bpm", 120), 120, 40, 240),
                )
                st.session_state.original_audio_bytes = st.session_state.audio_bytes
                if st.session_state.get("audio_is_demo_fallback"):
                    reason = st.session_state.get("audio_fallback_reason", "HF Space unavailable/quota-limited")
                    st.warning(f"HF ACE-Step unavailable, so a local demo audio preview was generated. ({reason})")
            except Exception as e:
                st.error(f"Audio generation failed ({type(e).__name__}): {e}")

        if st.session_state.song_data or st.session_state.audio_bytes:
            hist = list(st.session_state.history)
            hist.insert(0, {
                "title": (st.session_state.song_data or {}).get("title", "Untitled Track"),
                "prompt": user_prompt.strip(),
                "genre": genre,
                "duration": song_duration,
                "song_data": st.session_state.song_data,
                "audio_bytes": st.session_state.audio_bytes,
                "is_demo": bool(st.session_state.get("audio_is_demo_fallback")),
            })
            st.session_state.history = hist[:8]

# ==========================================
# 8. OUTPUT & AUDIO ANALYSIS
# ==========================================
if st.session_state.song_data or st.session_state.audio_bytes:
    data = st.session_state.song_data or {}
    st.divider()

    fig_dsp = None
    dsp_metrics = None
    dsp_error = None
    if st.session_state.audio_bytes:
        try:
            fig_dsp, dsp_metrics = analyze_and_plot_dsp_suite(st.session_state.audio_bytes)
        except Exception as e:
            dsp_error = str(e)

    if st.session_state.song_data:
        title_raw = str(data.get("title", "Untitled Track"))
        st.markdown(f"### {html.escape(title_raw)}")
        tags = data.get("style_tags") or ([genre] + instruments[:2])
        tags_html = "".join(f'<span class="tag-chip">{html.escape(str(t))}</span>' for t in tags)
        st.markdown(tags_html, unsafe_allow_html=True)

        safe_filename = re.sub(r"[^A-Za-z0-9_-]+", "_", title_raw).strip("_") or "song"
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            meta = {
                "title": data.get("title"),
                "prompt": st.session_state.get("prompt_text", ""),
                "genre": genre,
                "instruments": instruments,
                "vocal_style": vocal_style,
                "duration_sec": song_duration,
                "song_plan": data,
                "audio_is_demo_fallback": bool(st.session_state.get("audio_is_demo_fallback")),
                "metrics": dsp_metrics,
            }
            zf.writestr(f"{safe_filename}_metadata.json", json.dumps(meta, ensure_ascii=False, indent=2))
            zf.writestr(f"{safe_filename}_lyrics.txt", str(data.get("lyrics", "")))
            if st.session_state.audio_bytes:
                audio_ext, _ = detect_audio_format(st.session_state.audio_bytes)
                zf.writestr(f"{safe_filename}.{audio_ext}", st.session_state.audio_bytes)
            if fig_dsp is not None:
                img_buf = io.BytesIO()
                fig_dsp.savefig(img_buf, format="png", dpi=160, bbox_inches="tight", facecolor=fig_dsp.get_facecolor())
                zf.writestr(f"{safe_filename}_analysis.png", img_buf.getvalue())
            radar = plot_psychoacoustic_radar(data.get("emotion_vector", {}))
            radar_buf = io.BytesIO()
            radar.savefig(radar_buf, format="png", dpi=160, bbox_inches="tight", facecolor=radar.get_facecolor())
            plt.close(radar)
            zf.writestr(f"{safe_filename}_mood_radar.png", radar_buf.getvalue())
        st.download_button(
            "Download Bundle (.zip)",
            data=zip_buf.getvalue(),
            file_name=f"{safe_filename}_bundle.zip",
            mime="application/zip",
            use_container_width=False,
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="info-card">
                <div class="info-label">Primary Mood</div>
                <div class="info-value">{html.escape(str(data.get('primary_emotion', 'Expressive')))}</div>
                <div class="info-sub">Confidence: {html.escape(str(data.get('emotion_score', 94)))}%</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="info-card">
                <div class="info-label">Key</div>
                <div class="info-value">{html.escape(str(data.get('key_signature', 'E Minor')))}</div>
                <div class="info-sub">Secondary: {html.escape(str(data.get('secondary_emotion', 'Reflective')))}</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            measured_bpm_note = f"Detected: {dsp_metrics['detected_bpm']}" if dsp_metrics else "4/4 time"
            st.markdown(f"""
            <div class="info-card">
                <div class="info-label">Tempo</div>
                <div class="info-value">{html.escape(str(data.get('bpm', 120)))} BPM</div>
                <div class="info-sub">{html.escape(measured_bpm_note)}</div>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="info-card">
                <div class="info-label">Chords</div>
                <div class="info-value">{html.escape(str(data.get('chords', 'Em - G - D - A')))}</div>
                <div class="info-sub">Suggested progression</div>
            </div>
            """, unsafe_allow_html=True)

        col_left, col_mid, col_right = st.columns([1.35, 1.1, 1.55], gap="medium")

        with col_left:
            st.markdown("#### Audio Output")
            if st.session_state.audio_bytes:
                audio_ext, audio_mime = detect_audio_format(st.session_state.audio_bytes)
                st.audio(st.session_state.audio_bytes, format=audio_mime)
                st.download_button(
                    f"Download .{audio_ext.upper()}",
                    data=st.session_state.audio_bytes,
                    file_name=f"{safe_filename}.{audio_ext}",
                    mime=audio_mime,
                    use_container_width=True,
                )

                if dsp_metrics:
                    st.write("")
                    st.markdown("#### Signal Metrics")
                    m_a, m_b = st.columns(2)
                    m_a.markdown(f"<div class='stat-tile'><div class='stat-val'>{dsp_metrics['lufs']}</div><div class='stat-lbl'>Est. Loudness</div></div>", unsafe_allow_html=True)
                    m_b.markdown(f"<div class='stat-tile'><div class='stat-val'>{dsp_metrics['crest']}</div><div class='stat-lbl'>Crest Factor</div></div>", unsafe_allow_html=True)
                    st.write("")
                    m_c, m_d = st.columns(2)
                    m_c.markdown(f"<div class='stat-tile'><div class='stat-val'>{dsp_metrics['centroid']}</div><div class='stat-lbl'>Spectral Centroid</div></div>", unsafe_allow_html=True)
                    m_d.markdown(f"<div class='stat-tile'><div class='stat-val'>{dsp_metrics['zcr']}</div><div class='stat-lbl'>Zero-Crossing Rate</div></div>", unsafe_allow_html=True)
                elif dsp_error:
                    st.warning(f"Audio analysis error: {dsp_error}")
            else:
                st.info("No audio generated yet. Run Generate Track above or load a backup file in the sidebar.")

        with col_mid:
            st.markdown("#### Mood Profile")
            fig_radar = plot_psychoacoustic_radar(data.get("emotion_vector", {}))
            st.pyplot(fig_radar)
            plt.close(fig_radar)

        with col_right:
            st.markdown("#### Lyrics")
            st.markdown(format_lyrics_html(data.get("lyrics", "")), unsafe_allow_html=True)

    else:
        st.markdown("### Backup Audio Analysis")
        audio_ext, audio_mime = detect_audio_format(st.session_state.audio_bytes)
        st.audio(st.session_state.audio_bytes, format=audio_mime)
        if dsp_metrics:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.markdown(f"<div class='stat-tile'><div class='stat-val'>{dsp_metrics['detected_bpm']}</div><div class='stat-lbl'>Detected Tempo</div></div>", unsafe_allow_html=True)
            m2.markdown(f"<div class='stat-tile'><div class='stat-val'>{dsp_metrics['lufs']}</div><div class='stat-lbl'>Est. Loudness</div></div>", unsafe_allow_html=True)
            m3.markdown(f"<div class='stat-tile'><div class='stat-val'>{dsp_metrics['crest']}</div><div class='stat-lbl'>Crest Factor</div></div>", unsafe_allow_html=True)
            m4.markdown(f"<div class='stat-tile'><div class='stat-val'>{dsp_metrics['centroid']}</div><div class='stat-lbl'>Spectral Centroid</div></div>", unsafe_allow_html=True)
            m5.markdown(f"<div class='stat-tile'><div class='stat-val'>{dsp_metrics['zcr']}</div><div class='stat-lbl'>Zero-Crossing Rate</div></div>", unsafe_allow_html=True)
        elif dsp_error:
            st.warning(f"Audio analysis error: {dsp_error}")

    if fig_dsp is not None:
        st.write("")
        st.markdown("### Audio Feature Analysis")
        st.pyplot(fig_dsp)
        plt.close(fig_dsp)

    if st.session_state.audio_bytes:
        st.write("")
        st.markdown("### Audio Post-Processing")
        try:
            y_len, sr_len = _load_audio_bytes_safe(st.session_state.audio_bytes, max_duration=None)
            dur = max(0.1, float(len(y_len) / sr_len))
        except Exception as e:
            dur = 30.0
            st.warning(f"Could not read audio for editing: {e}")
            y_len = None

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            trim_start = st.number_input("Trim start (s)", min_value=0.0, max_value=float(round(dur, 2)), value=0.0, step=0.1)
        with p2:
            trim_end = st.number_input("Trim end (s)", min_value=0.0, max_value=float(round(dur, 2)), value=float(round(dur, 2)), step=0.1)
        with p3:
            fade_in_ms = st.slider("Fade in (ms)", 0, 5000, 0, 100)
        with p4:
            fade_out_ms = st.slider("Fade out (ms)", 0, 5000, 0, 100)

        e1, e2, e3, e4 = st.columns([1, 1, 1, 1])
        with e1:
            normalize = st.checkbox("Normalize loudness", value=True)
        with e2:
            target_peak = st.slider("Target peak", 0.50, 1.00, 0.95, 0.01)
        with e3:
            export_fmt = st.selectbox("Export format", ["wav", "mp3"])
        with e4:
            st.caption(f"Duration: {dur:.2f}s")

        b1, b2 = st.columns(2)
        apply_proc = b1.button("Apply Post-Processing", use_container_width=True)
        reset_proc = b2.button("Reset to Original Audio", use_container_width=True, disabled=st.session_state.original_audio_bytes is None)

        if reset_proc and st.session_state.original_audio_bytes:
            st.session_state.audio_bytes = st.session_state.original_audio_bytes
            st.success("Restored original audio.")
            st.rerun()

        if apply_proc:
            try:
                if trim_end <= trim_start:
                    st.error("Trim end must be greater than trim start.")
                else:
                    y_proc, sr_proc = postprocess_audio_bytes(
                        st.session_state.audio_bytes,
                        trim_start=trim_start,
                        trim_end=trim_end,
                        fade_in_ms=fade_in_ms,
                        fade_out_ms=fade_out_ms,
                        normalize=normalize,
                        target_peak=target_peak,
                    )
                    out_bytes, out_mime, out_ext = encode_audio_bytes(y_proc, sr_proc, fmt=export_fmt)
                    st.session_state.audio_bytes = out_bytes
                    st.session_state["last_processed_export"] = {
                        "bytes": out_bytes,
                        "mime": out_mime,
                        "ext": out_ext,
                        "name": (str((st.session_state.song_data or {}).get("title", "audio")).strip() or "audio"),
                    }
                    st.success(f"Processed audio applied ({len(y_proc)/sr_proc:.2f}s, {out_ext.upper()}).")
                    st.rerun()
            except Exception as e:
                st.error(f"Post-processing failed: {e}")

        exp = st.session_state.get("last_processed_export")
        if exp and exp.get("bytes"):
            safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(exp.get("name", "audio"))).strip("_") or "audio"
            st.download_button(
                f"Download Processed .{str(exp.get('ext','wav')).upper()}",
                data=exp["bytes"],
                file_name=f"{safe_name}_processed.{exp.get('ext','wav')}",
                mime=exp.get("mime", "audio/wav"),
                use_container_width=False,
            )

if st.session_state.history:
    st.divider()
    st.markdown("### Session History")
    for i, item in enumerate(st.session_state.history):
        label = f"{item.get('title','Untitled')} · {item.get('genre','')}{' · demo' if item.get('is_demo') else ''}"
        with st.expander(label, expanded=(i == 0)):
            if item.get("prompt"):
                st.caption(item["prompt"])
            if item.get("audio_bytes"):
                aext, amime = detect_audio_format(item["audio_bytes"])
                st.audio(item["audio_bytes"], format=amime)
            if st.button("Load this version", key=f"load_hist_{i}"):
                st.session_state.song_data = item.get("song_data")
                st.session_state.audio_bytes = item.get("audio_bytes")
                st.session_state.original_audio_bytes = item.get("audio_bytes")
                st.session_state["audio_is_demo_fallback"] = bool(item.get("is_demo"))
                st.rerun()

