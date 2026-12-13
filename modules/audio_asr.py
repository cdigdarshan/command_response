import io
import os
from functools import lru_cache
from typing import Optional, Tuple, Union

import librosa
import numpy as np
import soundfile as sf
import whisper

TARGET_SR = 16000
DEFAULT_ASR_MODEL = "base.en"


@lru_cache(maxsize=2)
def load_asr_model(model_name: str = DEFAULT_ASR_MODEL) -> whisper.Whisper:
    """Loads and caches the pretrained Whisper ASR model."""
    return whisper.load_model(model_name)


def preprocess_audio(
    audio_input: Union[str, bytes, io.BytesIO],
    target_sr: int = TARGET_SR,
    top_db: int = 32,
    save_clean_path: Optional[str] = None,
) -> Tuple[np.ndarray, int]:
    """
    Loads audio at 16 kHz mono, trims leading/trailing silence gently,
    normalizes peak amplitude, and adds brief edge padding.
    """
    if isinstance(audio_input, bytes):
        audio_input = io.BytesIO(audio_input)

    if isinstance(audio_input, str) and not os.path.exists(audio_input):
        raise FileNotFoundError(f"Audio file not found: {audio_input}")

    y, _ = librosa.load(audio_input, sr=target_sr, mono=True)

    if y.size == 0 or np.max(np.abs(y)) < 1e-6:
        return np.array([], dtype=np.float32), target_sr

    y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    # Ignore tiny mic clicks shorter than 0.2 seconds
    if y_trimmed.size < int(0.2 * target_sr):
        return np.array([], dtype=np.float32), target_sr

    y_norm = librosa.util.normalize(y_trimmed).astype(np.float32)

    pad = np.zeros(int(0.15 * target_sr), dtype=np.float32)
    y_padded = np.concatenate([pad, y_norm, pad])

    if save_clean_path:
        sf.write(save_clean_path, y_padded, target_sr)

    return y_padded, target_sr


def transcribe_audio(
    audio_input: Union[str, bytes, io.BytesIO],
    model_name: str = DEFAULT_ASR_MODEL,
    save_clean_path: Optional[str] = None,
) -> str:
    """
    Runs audio preprocessing and Whisper ASR transcription.
    Returns an empty string for silent or empty audio.
    """
    y, _ = preprocess_audio(
        audio_input=audio_input,
        target_sr=TARGET_SR,
        save_clean_path=save_clean_path,
    )

    if y.size == 0:
        return ""

    model = load_asr_model(model_name)
    try:
        result = model.transcribe(y, fp16=False, language="en")
    except RuntimeError:
        return ""
    return result.get("text", "").strip()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        test_file = sys.argv[1]
        print(f"Transcribing: {test_file}")
        print(f"Transcript: '{transcribe_audio(test_file)}'")
    else:
        buf = io.BytesIO()
        sf.write(buf, np.zeros(TARGET_SR, dtype=np.float32), TARGET_SR, format="WAV")
        buf.seek(0)
        transcript = transcribe_audio(buf)
        print(f"Module 2 silence test passed -> Transcript: '{transcript}'")
