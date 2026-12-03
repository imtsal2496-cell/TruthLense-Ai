"""Thread-safe lazy loader and cache for Hugging Face, OCR, and Presidio models."""

import os
import threading
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from config import get_settings
from utils.logger import get_logger

logger = get_logger("truthlens.models")


class ModelRegistry:
    """Singleton cache for CPU/GPU ML models with graceful fallback tracking."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: Dict[str, Any] = {}
        self._status: Dict[str, str] = {
            "text_classifier": "not_loaded",
            "perplexity_model": "not_loaded",
            "image_classifier": "not_loaded",
            "easyocr": "not_loaded",
            "presidio": "not_loaded",
        }
        self._errors: Dict[str, str] = {}

    def get_device(self) -> str:
        """Select CUDA only when USE_GPU=true and hardware is available."""
        settings = get_settings()
        if settings.USE_GPU:
            try:
                import torch

                if torch.cuda.is_available():
                    return "cuda"
            except Exception:
                pass
        return "cpu"

    def _cache_dir(self) -> Optional[str]:
        settings = get_settings()
        return settings.MODEL_CACHE_DIR.strip() or None

    def get_text_classifier(self) -> Optional[Tuple[Any, Any, str]]:
        """Lazy-load HF RoBERTa AI-text sequence classifier."""
        key = "text_classifier"
        if key in self._cache:
            return self._cache[key]

        with self._lock:
            if key in self._cache:
                return self._cache[key]

            settings = get_settings()
            if not settings.ALLOW_MODEL_DOWNLOAD:
                self._status[key] = "disabled_offline"
                return None

            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                device = self.get_device()
                model_id = settings.TEXT_CLASSIFIER_MODEL
                cache_dir = self._cache_dir()
                logger.info("Loading text classifier model: %s on %s", model_id, device)
                tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_id, cache_dir=cache_dir
                )
                model.to(torch.device(device))
                model.eval()
                bundle = (tokenizer, model, device)
                self._cache[key] = bundle
                self._status[key] = f"loaded ({model_id})"
                return bundle
            except Exception as exc:
                self._status[key] = "fallback"
                self._errors[key] = str(exc)[:180]
                logger.warning("Text classifier unavailable, using fallback signals: %s", exc)
                self._cache[key] = None
                return None

    def get_perplexity_model(self) -> Optional[Tuple[Any, Any, str]]:
        """Lazy-load causal LM (DistilGPT-2 / GPT-2) for perplexity scoring."""
        key = "perplexity_model"
        if key in self._cache:
            return self._cache[key]

        with self._lock:
            if key in self._cache:
                return self._cache[key]

            settings = get_settings()
            if not settings.ALLOW_MODEL_DOWNLOAD:
                self._status[key] = "disabled_offline"
                return None

            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer

                device = self.get_device()
                model_id = settings.PERPLEXITY_MODEL
                cache_dir = self._cache_dir()
                logger.info("Loading perplexity model: %s on %s", model_id, device)
                tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=cache_dir)
                model.to(torch.device(device))
                model.eval()
                bundle = (tokenizer, model, device)
                self._cache[key] = bundle
                self._status[key] = f"loaded ({model_id})"
                return bundle
            except Exception as exc:
                self._status[key] = "fallback"
                self._errors[key] = str(exc)[:180]
                logger.warning("Perplexity model unavailable, using fallback signals: %s", exc)
                self._cache[key] = None
                return None

    def get_image_classifier(self) -> Optional[Tuple[Any, Any, str]]:
        """Lazy-load HF vision classifier for AI-generated image detection."""
        key = "image_classifier"
        if key in self._cache:
            return self._cache[key]

        with self._lock:
            if key in self._cache:
                return self._cache[key]

            settings = get_settings()
            if not settings.ALLOW_MODEL_DOWNLOAD:
                self._status[key] = "disabled_offline"
                return None

            try:
                import torch
                from transformers import AutoImageProcessor, AutoModelForImageClassification

                device = self.get_device()
                model_id = settings.IMAGE_CLASSIFIER_MODEL
                cache_dir = self._cache_dir()
                logger.info("Loading image classifier model: %s on %s", model_id, device)
                processor = AutoImageProcessor.from_pretrained(model_id, cache_dir=cache_dir)
                model = AutoModelForImageClassification.from_pretrained(
                    model_id, cache_dir=cache_dir
                )
                model.to(torch.device(device))
                model.eval()
                bundle = (processor, model, device)
                self._cache[key] = bundle
                self._status[key] = f"loaded ({model_id})"
                return bundle
            except Exception as exc:
                self._status[key] = "fallback"
                self._errors[key] = str(exc)[:180]
                logger.warning("Image classifier unavailable, using forensic signals: %s", exc)
                self._cache[key] = None
                return None

    def get_easyocr_reader(self, languages: Optional[List[str]] = None) -> Optional[Any]:
        """Lazy-load EasyOCR reader for multilingual image/PDF OCR."""
        settings = get_settings()
        langs = tuple(languages or settings.ocr_language_list or ["en"])
        key = f"easyocr:{','.join(langs)}"
        if key in self._cache:
            return self._cache[key]

        with self._lock:
            if key in self._cache:
                return self._cache[key]
            if not settings.ALLOW_MODEL_DOWNLOAD:
                self._status["easyocr"] = "disabled_offline"
                return None
            try:
                import easyocr

                use_gpu = self.get_device() == "cuda"
                logger.info("Loading EasyOCR reader for %s (gpu=%s)", langs, use_gpu)
                reader = easyocr.Reader(list(langs), gpu=use_gpu, verbose=False)
                self._cache[key] = reader
                self._status["easyocr"] = f"loaded ({','.join(langs)})"
                return reader
            except Exception as exc:
                self._status["easyocr"] = "unavailable"
                self._errors["easyocr"] = str(exc)[:180]
                logger.warning("EasyOCR unavailable: %s", exc)
                self._cache[key] = None
                return None

    def get_presidio_analyzer(self) -> Optional[Any]:
        """Lazy-load Microsoft Presidio AnalyzerEngine with spaCy NLP when available."""
        key = "presidio"
        if key in self._cache:
            return self._cache[key]

        with self._lock:
            if key in self._cache:
                return self._cache[key]
            try:
                from presidio_analyzer import AnalyzerEngine
                from presidio_analyzer.nlp_engine import NlpEngineProvider
                import spacy

                model_name = None
                for candidate in ("en_core_web_sm", "xx_ent_wiki_sm", "en_core_web_md"):
                    if spacy.util.is_package(candidate):
                        model_name = candidate
                        break

                if model_name:
                    provider = NlpEngineProvider(
                        nlp_configuration={
                            "nlp_engine_name": "spacy",
                            "models": [{"lang_code": "en", "model_name": model_name}],
                        }
                    )
                    nlp_engine = provider.create_engine()
                    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
                    self._status[key] = f"loaded (spacy:{model_name})"
                else:
                    # Fallback blank spaCy pipeline or Presidio pattern recognizers
                    analyzer = None
                    self._status[key] = "fallback_regex_ner"
                self._cache[key] = analyzer
                return analyzer
            except Exception as exc:
                self._status[key] = "fallback_regex_ner"
                self._errors[key] = str(exc)[:180]
                logger.warning("Presidio/spaCy unavailable, using built-in PII engine: %s", exc)
                self._cache[key] = None
                return None

    def status_report(self) -> Dict[str, Any]:
        """Return safe model loading status for health check."""
        return {
            "device": self.get_device(),
            "models": dict(self._status),
            "warnings": dict(self._errors),
        }


model_registry = ModelRegistry()
