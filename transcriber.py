"""
transcriber.py — Speech-to-text backend abstraction.

Supports:
  - "local"      : OpenAI Whisper running locally (free, private, GPU optional)
  - "openai"     : OpenAI Whisper API (paid, no GPU needed)
  - "groq"       : Groq Whisper API (paid, no GPU needed)
  - "huggingface": Hugging Face Whisper model locally via transformers

For Uzbek support all backends use whisper-large-v3 or the selected model,
which includes Uzbek support (ISO 639-1 code: "uz").
"""

import logging
import os
from typing import Literal, Optional

logger = logging.getLogger("transcriber")

Backend = Literal["local", "openai", "groq", "huggingface", "auto"]


class Transcriber:
    def __init__(
        self,
        backend: Backend = "local",
        openai_api_key: str = "",
        groq_api_key: str = "",
        hf_model: str = "jamshidahmadov/whisper-uz",
    ):
        self.backend = backend
        self.openai_api_key = openai_api_key
        self.groq_api_key = groq_api_key
        self.hf_model = hf_model
        self._model = None
        self._openai_client = None
        self._groq_client = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def load(self):
        """Load the model / initialise the client. Called once at startup."""
        if self.backend == "local":
            self._load_local()
        elif self.backend == "groq":
            self._load_groq()
        elif self.backend == "huggingface":
            self._load_huggingface()
        elif self.backend == "openai":
            self._load_openai()
        elif self.backend == "auto":
            self._load_groq()
            self._load_huggingface()
        else:
            raise ValueError(f"Unknown backend: {self.backend!r}")

    def _load_local(self):
        try:
            import whisper  # openai-whisper package
        except ImportError:
            raise RuntimeError(
                "openai-whisper is not installed. Run: pip install openai-whisper"
            )

        model_name = os.environ.get("WHISPER_MODEL", "large-v3")
        logger.info(f"Loading local Whisper model '{model_name}'…")
        self._model = whisper.load_model(model_name)
        logger.info("Local Whisper model loaded.")

    def _load_openai(self):
        try:
            from openai import OpenAI
        except ImportError:
            raise RuntimeError(
                "openai package is not installed. Run: pip install openai"
            )
        if not self.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is required for backend=openai")
        self._openai_client = OpenAI(api_key=self.openai_api_key)
        logger.info("OpenAI Whisper API client ready.")

    def _load_groq(self):
        try:
            from groq import Groq
        except ImportError:
            raise RuntimeError("groq package is not installed. Run: pip install groq")
        if not self.groq_api_key:
            raise RuntimeError("GROQ_API_KEY environment variable is required for backend=groq")
        self._groq_client = Groq(api_key=self.groq_api_key)
        logger.info("Groq Whisper API client ready.")

    def _load_huggingface(self):
        try:
            from transformers import pipeline
        except ImportError:
            raise RuntimeError("transformers package is not installed. Run: pip install transformers")

        logger.info(f"Loading HuggingFace model: {self.hf_model}")
        self._pipeline = pipeline(
            "automatic-speech-recognition",
            model=self.hf_model,
            chunk_length_s=30,
        )
        logger.info("HuggingFace model loaded.")

    # ── Transcription ─────────────────────────────────────────────────────────

    def transcribe(self, audio_path: str, language: Optional[str] = None) -> dict:
        """
        Transcribe audio file at `audio_path`.

        Args:
            audio_path: Absolute path to an audio file (ogg, mp3, wav, etc.)
            language:   ISO 639-1 language code ("en", "uz", "ru", …) or None for auto-detect.

        Returns:
            {"text": str, "language": str}
        """
        if self.backend == "local":
            return self._transcribe_local(audio_path, language)
        if self.backend == "openai":
            return self._transcribe_openai(audio_path, language)
        if self.backend == "groq":
            return self._transcribe_groq(audio_path, language)
        if self.backend == "huggingface":
            return self._transcribe_huggingface(audio_path, language)
        if self.backend == "auto":
            return self.transcribe_both(audio_path, language)
        raise ValueError(f"Unknown backend: {self.backend!r}")

    def _transcribe_local(self, audio_path: str, language: Optional[str]) -> dict:
        if self._model is None:
            raise RuntimeError("Local model not loaded. Call load() first.")

        options = {}
        if language:
            options["language"] = language

        logger.info(f"Transcribing locally: {audio_path} lang={language or 'auto'}")
        result = self._model.transcribe(audio_path, **options)
        return {
            "text": result.get("text", ""),
            "language": result.get("language", ""),
        }

    def _transcribe_openai(self, audio_path: str, language: Optional[str]) -> dict:
        if self._openai_client is None:
            raise RuntimeError("OpenAI client not initialised. Call load() first.")

        logger.info(f"Transcribing via OpenAI API: {audio_path} lang={language or 'auto'}")
        kwargs = {"model": "whisper-1"}
        if language:
            kwargs["language"] = language

        with open(audio_path, "rb") as f:
            response = self._openai_client.audio.transcriptions.create(
                file=f,
                **kwargs,
            )

        # openai SDK v1 returns an object, not a dict
        text = getattr(response, "text", "") or ""
        # The API doesn't return detected language in basic transcription mode
        return {"text": text, "language": language or ""}

    def _transcribe_groq(self, audio_path: str, language: Optional[str]) -> dict:
        if self._groq_client is None:
            raise RuntimeError("Groq client not initialised. Call load() first.")

        logger.info(f"Transcribing via Groq API: {audio_path} lang={language or 'auto'}")
        kwargs = {"model": "whisper-large-v3", "response_format": "verbose_json"}
        if language:
            kwargs["language"] = language

        with open(audio_path, "rb") as f:
            response = self._groq_client.audio.transcriptions.create(
                file=f,
                **kwargs,
            )

        text = getattr(response, "text", "") or ""
        detected_language = getattr(response, "language", "") or ""
        return {"text": text, "language": detected_language}

    def transcribe_both(self, audio_path: str, language: Optional[str] = None) -> dict:
        """Transcribe with both Groq and HuggingFace, return both results."""
        logger.info(f"Transcribing with both backends: {audio_path}")
        groq_result = self._transcribe_groq(audio_path, language=None)
        hf_result = self._transcribe_huggingface(audio_path, language=None)
        
        groq_text = groq_result.get("text", "").strip()
        hf_text = hf_result.get("text", "").strip()
        
        return {
            "groq": groq_text,
            "huggingface": hf_text,
        }

    def transcribe_auto(self, audio_path: str, language: Optional[str] = None) -> dict:
        # Step 1: Groq with auto-detect
        groq_result = self._transcribe_groq(audio_path, language=None)
        
        logger.info(f"Detected language: {groq_result.get('language', '')}")
        
        # Step 2: Route based on detected language
        TURKIC_LANGS = {
            "uz", "uzbek",
            "tr", "turkish",
            "az", "azerbaijani",
            "ky", "kyrgyz",
            "kk", "kazakh",
            "pl", "polish",
            "cs", "czech",
            "sk", "slovak",
            "hu", "hungarian",
            "ru", "russian",
        }
        
        detected_lang = groq_result.get("language", "").lower().strip()
        
        if detected_lang in TURKIC_LANGS:
            logger.info("Re-transcribing with Groq uz forced...")
            return self._transcribe_groq(audio_path, language="uz")
        else:
            logger.info(f"Using Groq result directly for language: {detected_lang}")
            return groq_result

    def _transcribe_huggingface(self, audio_path: str, language: Optional[str]) -> dict:
        if not hasattr(self, "_pipeline") or self._pipeline is None:
            raise RuntimeError("Hugging Face pipeline not loaded. Call load() first.")

        logger.info(f"Transcribing via Hugging Face model: {audio_path} lang={language or 'auto'}")
        result = self._pipeline(audio_path, return_timestamps=False)
        text = result.get("text", "") if isinstance(result, dict) else ""
        return {"text": text, "language": "uz"}
