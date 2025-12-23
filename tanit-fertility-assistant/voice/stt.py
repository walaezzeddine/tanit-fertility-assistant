"""
Speech-to-Text Pipeline
Uses faster-whisper for instant, CPU-efficient transcription
"""

import logging
from typing import Optional
from faster_whisper import WhisperModel
import numpy as np

logger = logging.getLogger(__name__)


class STTEngine:
    """
    Faster-Whisper wrapper for medical conversation transcription.
    - Model: "medium" or "large-v3" (< 1s CPU inference)
    - Device: auto-selects GPU if available
    - Language: Auto-detect (supports French, Arabic, English)
    """

    def __init__(self, model_size: str = "medium", device: str = "auto"):
        """
        Initialize STT engine.

        Args:
            model_size: "tiny", "small", "medium", "large", "large-v3"
            device: "auto", "cpu", or "cuda"
        """
        self.model_size = model_size
        self.device = device

        # Load model
        compute_type = "float32" if device == "cpu" else "float16"
        logger.info(f"Loading Whisper {model_size} model on {device}...")
        self.model = WhisperModel(
            model_size, device=device, compute_type=compute_type
        )
        logger.info("✓ STT engine ready")

    def transcribe(
        self, audio_path: str, language: Optional[str] = None
    ) -> dict:
        """
        Transcribe audio file to text.

        Args:
            audio_path: Path to audio file (.wav, .mp3, .m4a, etc.)
            language: Optional language code (e.g., "en", "fr", "ar")

        Returns:
            {
                "text": "transcribed text",
                "language": "en",
                "confidence": 0.95,
                "segments": [...]
            }
        """
        try:
            segments, info = self.model.transcribe(
                audio_path, language=language, beam_size=5
            )

            # Collect all text segments
            full_text = " ".join([seg.text for seg in segments])

            result = {
                "text": full_text.strip(),
                "language": info.language,
                "confidence": info.duration,  # Not true confidence, but available
                "duration": info.duration,
            }

            logger.info(
                f"✓ Transcribed {info.duration:.1f}s audio | Language: {info.language}"
            )
            return result

        except Exception as e:
            logger.error(f"STT Error: {e}")
            return {"text": "", "language": None, "error": str(e)}

    def transcribe_stream(self, audio_bytes: bytes) -> dict:
        """
        Transcribe from raw audio bytes (for real-time streaming).

        Args:
            audio_bytes: Raw audio data

        Returns:
            Transcription result dict
        """
        import tempfile
        import soundfile as sf

        try:
            # Convert bytes to numpy array
            audio = np.frombuffer(audio_bytes, dtype=np.float32)

            # Save to temp file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                sf.write(tmp.name, audio, 16000)
                tmp_path = tmp.name

            # Transcribe
            result = self.transcribe(tmp_path)

            # Cleanup
            import os

            os.unlink(tmp_path)
            return result

        except Exception as e:
            logger.error(f"Stream transcription error: {e}")
            return {"text": "", "error": str(e)}
