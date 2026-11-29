"""Local speech-to-text with faster-whisper (no cloud, no Lemonade)."""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

logger = logging.getLogger(__name__)


class VoiceError(RuntimeError):
    pass


_MODEL = None
_LOCK = threading.Lock()
_AV_PATCHED = False
_CACHE_DIR = Path(os.environ.get(
    "HEARTH_VOICE_DIR", str(Path.home() / ".local/share/hearth/voice")))
_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# large-v3-turbo keeps large-v3's word accuracy at a fraction of its CPU cost.
# Override with HEARTH_STT_MODEL if a different local model is preferred.
_DEFAULT_MODEL = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"

# The stock Silero VAD settings drop quiet words and accented speech. A lower
# threshold plus wider padding keeps clause boundaries without inventing text.
_VAD_PARAMETERS = {
    "threshold": 0.35,
    "min_speech_duration_ms": 150,
    "min_silence_duration_ms": 1000,
    "speech_pad_ms": 500,
}


def _model_name() -> str:
    return os.environ.get("HEARTH_STT_MODEL", _DEFAULT_MODEL)


def _patch_av_compatibility():
    """faster-whisper 1.x passes av.open(metadata_errors=...), which newer PyAV
    releases removed. Drop only that obsolete keyword for our own process."""
    global _AV_PATCHED
    if _AV_PATCHED:
        return
    try:
        import av
    except ImportError:
        return
    original = av.open
    def compatible_open(*args, **kwargs):
        kwargs.pop("metadata_errors", None)
        return original(*args, **kwargs)
    av.open = compatible_open
    _AV_PATCHED = True


def _get_model():
    global _MODEL
    _patch_av_compatibility()
    with _LOCK:
        if _MODEL is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise VoiceError(
                    "faster-whisper is not installed; install the voice dependencies "
                    "with requirements.txt.") from exc
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            try:
                _MODEL = WhisperModel(_model_name(), device="cpu", compute_type="int8",
                                      download_root=str(_CACHE_DIR / "stt"))
            except Exception as exc:
                raise VoiceError(f"Could not load the local speech model: {exc}") from exc
        return _MODEL


def _to_wav(audio_bytes: bytes) -> bytes:
    if not shutil.which("ffmpeg"):
        raise VoiceError("ffmpeg is required to convert microphone audio (install ffmpeg).")
    with tempfile.NamedTemporaryFile(suffix=".input") as src, \
            tempfile.NamedTemporaryFile(suffix=".wav") as dst:
        src.write(audio_bytes)
        src.flush()
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", src.name, "-ar", "16000", "-ac", "1",
                 "-c:a", "pcm_s16le", dst.name],
                capture_output=True, timeout=30, check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise VoiceError(f"Audio conversion failed: {exc}") from exc
        return dst.read()


def transcribe(audio_bytes: bytes, filename: str | None = None,
               language: str | None = None) -> str:
    """Transcribe recorded microphone audio to text, fully on this machine.

    `language` is optional: mixed-language speakers are usually better served by
    Whisper's auto-detection, so only pass it when an administrator configured one.
    """
    if not audio_bytes:
        raise VoiceError("Empty audio recording.")
    wav = _to_wav(audio_bytes)
    with tempfile.NamedTemporaryFile(suffix=".wav") as handle:
        handle.write(wav)
        handle.flush()
        try:
            options = {
                "beam_size": 5,
                "vad_filter": True,
                "vad_parameters": dict(_VAD_PARAMETERS),
                "condition_on_previous_text": False,
                # Auto-detection on a single 30s chunk mislabels accented speech;
                # sample a few chunks before committing to a language.
                "language_detection_segments": 3,
            }
            if language:
                options["language"] = language
            segments, info = _get_model().transcribe(handle.name, **options)
            text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
        except Exception as exc:
            raise VoiceError(f"Local transcription failed: {exc}") from exc
    logger.info(
        "LOCAL_STT model=%s lang=%s probability=%.2f duration_s=%.1f text_chars=%d",
        _model_name(), info.language, info.language_probability,
        info.duration, len(text),
    )
    return text.strip()
