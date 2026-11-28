import re
import time
import base64
import json
import cv2
import numpy as np
from typing import List, Optional, Dict

class _LazyOpenAI:
    def __getattr__(self, name):
        import openai
        return getattr(openai, name)

openai = _LazyOpenAI()

import httpx

from .base import register_OCR, OCRBase, TextBlock
from utils.quota_tracker import GEMINI_MODELS, GEMINI_PROVIDERS, QUOTA_TRACKER


@register_OCR("llm_ocr")
class LLM_OCR(OCRBase):
    lang_map = {
        "Auto Detect": None,
        "Afrikaans": "af",
        "Albanian": "sq",
        "Amharic": "am",
        "Arabic": "ar",
        "Armenian": "hy",
        "Assamese": "as",
        "Azerbaijani": "az",
        "Bangla": "bn",
        "Basque": "eu",
        "Belarusian": "be",
        "Bengali": "bn",
        "Bosnian": "bs",
        "Breton": "br",
        "Bulgarian": "bg",
        "Burmese": "my",
        "Catalan": "ca",
        "Cebuano": "ceb",
        "Cherokee": "chr",
        "Chinese (Simplified)": "zh-CN",
        "Chinese (Traditional)": "zh-TW",
        "Corsican": "co",
        "Croatian": "hr",
        "Czech": "cs",
        "Danish": "da",
        "Dutch": "nl",
        "English": "en",
        "Esperanto": "eo",
        "Estonian": "et",
        "Faroese": "fo",
        "Filipino": "fil",
        "Finnish": "fi",
        "French": "fr",
        "Frisian": "fy",
        "Galician": "gl",
        "Georgian": "ka",
        "German": "de",
        "Greek": "el",
        "Gujarati": "gu",
        "Haitian Creole": "ht",
        "Hausa": "ha",
        "Hawaiian": "haw",
        "Hebrew": "he",
        "Hindi": "hi",
        "Hmong": "hmn",
        "Hungarian": "hu",
        "Icelandic": "is",
        "Igbo": "ig",
        "Indonesian": "id",
        "Interlingua": "ia",
        "Irish": "ga",
        "Italian": "it",
        "Japanese": "ja",
        "Javanese": "jv",
        "Kannada": "kn",
        "Kazakh": "kk",
        "Khmer": "km",
        "Korean": "ko",
        "Kurdish": "ku",
        "Kyrgyz": "ky",
        "Lao": "lo",
        "Latin": "la",
        "Latvian": "lv",
        "Lithuanian": "lt",
        "Luxembourgish": "lb",
        "Macedonian": "mk",
        "Malagasy": "mg",
        "Malay": "ms",
        "Malayalam": "ml",
        "Maltese": "mt",
        "Maori": "mi",
        "Marathi": "mr",
        "Mongolian": "mn",
        "Nepali": "ne",
        "Norwegian": "no",
        "Occitan": "oc",
        "Oriya": "or",
        "Pashto": "ps",
        "Persian": "fa",
        "Polish": "pl",
        "Portuguese": "pt",
        "Punjabi": "pa",
        "Quechua": "qu",
        "Romanian": "ro",
        "Russian": "ru",
        "Samoan": "sm",
        "Scots Gaelic": "gd",
        "Serbian (Cyrillic)": "sr-Cyrl",
        "Serbian (Latin)": "sr-Latn",
        "Shona": "sn",
        "Sindhi": "sd",
        "Sinhala": "si",
        "Slovak": "sk",
        "Slovenian": "sl",
        "Somali": "so",
        "Spanish": "es",
        "Sundanese": "su",
        "Swahili": "sw",
        "Swedish": "sv",
        "Tagalog": "tl",
        "Tajik": "tg",
        "Tamil": "ta",
        "Tatar": "tt",
        "Telugu": "te",
        "Thai": "th",
        "Tibetan": "bo",
        "Tigrinya": "ti",
        "Tongan": "to",
        "Turkish": "tr",
        "Ukrainian": "uk",
        "Urdu": "ur",
        "Uyghur": "ug",
        "Uzbek": "uz",
        "Vietnamese": "vi",
        "Welsh": "cy",
        "Xhosa": "xh",
        "Yiddish": "yi",
        "Yoruba": "yo",
        "Zulu": "zu",
    }

    popular_models = [
        "OAI: gpt-4o-mini",
        "OAI: gpt-4-vision-preview",
        "OAI: gpt-4o",
        "OAI: gpt-4",
        *(f"GGL: {model}" for model in GEMINI_MODELS),
    ]

    params = {
        "provider": {
            "type": "selector",
            "options": ["Google", "OpenAI", "OpenRouter", "Ollama"],
            "value": "Google",
            "description": "Select the LLM provider.",
        },
        "api_key": {
            "value": "",
            "description": "API key to use if multiple keys are not provided.",
        },
        "multiple_keys": {
            "type": "editor",
            "value": "",
            "description": "API keys separated by semicolons (;). Requests will rotate.",
        },
        "endpoint": {
            "value": "",
            "description": "Base URL for the API. Leave empty for provider default.",
        },
        "model": {
            "type": "selector",
            "options": popular_models + [
                "OLLAMA: (override model field)"
            ],
            "value": f"GGL: {GEMINI_MODELS[0]}",
            "description": "Select the model to use.",
        },
        "override_model": {
            "value": "",
            "description": "Specify a custom model name to override the selected one.",
        },
        "language": {
            "type": "selector",
            "options": list(lang_map.keys()),
            "value": "English",
            "description": "Language for OCR.",
        },
        "detail_level": {
            "type": "selector",
            "options": ["auto", "low", "high"],
            "value": "auto",
            "description": "Controls image detail level for vision models.",
        },
        "prompt": {
            "type": "editor",
            "value": "Perform strict OCR on the provided manga/comic image crop. The language is **{language}**.\n\nCRITICAL TRANSCRIPTION RULES:\n1. READ EXACTLY WHAT IS VISUALLY PRESENT in the image pixels.\n2. DO NOT translate. DO NOT paraphrase. DO NOT correct grammar or spelling.\n3. DO NOT invent missing words or extrapolate from story context.\n4. PRESERVE exact capitalization: If the comic text is in ALL-CAPS, your output MUST be ALL-CAPS.\n5. PRESERVE all punctuation exactly as visible: apostrophes (I'm, don't), ellipses (...), exclamation/question marks (?!, !?, !).\n6. PRESERVE sound effects (SFX) and character names exactly as lettered.\n7. OUTPUT FORMAT: Return ONLY the exact transcribed text as a single continuous horizontal line. No quotes, no markdown, no conversational filler.",
            "description": "The main prompt for the OCR task. Use {language} placeholder.",
        },
        "system_prompt": {
            "type": "editor",
            "value": "You are an elite, precision computer vision OCR specialist for comic and manga scanlations. Your SOLE duty is verbatim transcription of image text into text strings. You NEVER translate, summarize, normalize, paraphrase, or alter the source text in any way.",
            "description": "Optional system prompt to guide the model's behavior.",
        },
        "proxy": {
            "value": "",
            "description": "Proxy address (e.g., http(s)://user:password@host:port)",
        },
        "delay": {"value": 6.0, "description": "Delay in seconds between requests (10 RPM = 6s min interval)."},
        "requests_per_minute": {
            "value": 10,
            "description": "Maximum number of requests per minute per key.",
        },
        "max_response_tokens": {
            "value": 4096,
            "description": "Maximum number of tokens in the LLM's response.",
        },
        "description": "OCR using various vision-capable LLMs.",
    }

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.last_request_time = 0
        self.client = None
        self.request_count_minute = 0
        self.minute_start_time = time.time()
        self.key_usage = {}
        self.current_key_index = 0

    def _initialize_client(self, api_key_to_use: str):
        endpoint = self.endpoint
        provider = self.provider
        if not endpoint:
            if provider in ["Google", "Gemini Proxy"]:
                endpoint = "https://generativelanguage.googleapis.com/v1beta/openai"
            elif provider == "OpenAI":
                endpoint = "https://api.openai.com/v1"
            elif provider == "OpenRouter":
                endpoint = "https://openrouter.ai/api/v1"
            elif provider == "Ollama":
                endpoint = "http://localhost:11434/v1"

        http_client = None
        if self.proxy:
            try:
                proxy_mounts = {"all://": httpx.HTTPTransport(proxy=self.proxy)}
                http_client = httpx.Client(mounts=proxy_mounts)
            except Exception as e:
                self.logger.error(f"Failed to initialize proxy '{self.proxy}': {e}.")

        self.logger.debug(f"Initializing OCR client for {provider} at {endpoint}")
        gemini_options = {"max_retries": 0, "timeout": httpx.Timeout(30.0, connect=8.0)} if provider in GEMINI_PROVIDERS else {}
        self.client = openai.OpenAI(
            api_key=api_key_to_use, base_url=endpoint, http_client=http_client, **gemini_options
        )

    @property
    def provider(self) -> str:
        return self.get_param_value("provider")

    @property
    def api_key(self) -> str:
        return self.get_param_value("api_key")

    @property
    def multiple_keys_list(self) -> List[str]:
        keys_str = self.get_param_value("multiple_keys")
        if not isinstance(keys_str, str):
            return []
        return [
            key.strip()
            for key in keys_str.strip().replace("\n", ";").split(";")
            if key.strip()
        ]

    @property
    def endpoint(self) -> Optional[str]:
        return self.get_param_value("endpoint") or None

    @property
    def model(self) -> str:
        return self.get_param_value("model")

    @property
    def override_model(self) -> Optional[str]:
        return self.get_param_value("override_model") or None

    @property
    def language(self) -> str:
        return self.get_param_value("language")

    @property
    def detail_level(self) -> str:
        return self.get_param_value("detail_level")

    @property
    def prompt(self) -> str:
        return self.get_param_value("prompt")

    @property
    def system_prompt(self) -> str:
        return self.get_param_value("system_prompt")

    @property
    def proxy(self) -> str:
        return self.get_param_value("proxy")

    @property
    def requests_per_minute(self) -> int:
        return int(self.get_param_value("requests_per_minute"))

    @property
    def max_response_tokens(self) -> int:
        return int(self.get_param_value("max_response_tokens"))

    @property
    def request_delay(self) -> float:
        try:
            return float(self.get_param_value("delay"))
        except (ValueError, TypeError):
            return 1.0

    def _respect_delay(self):
        # This logic is identical to the one in LLM_API_Translator
        current_time = time.time()
        rpm = self.requests_per_minute
        if rpm > 0:
            if current_time - self.minute_start_time >= 60:
                self.request_count_minute = 0
                self.minute_start_time = current_time
            if self.request_count_minute >= rpm:
                wait_time = 60.1 - (current_time - self.minute_start_time)
                if wait_time > 0:
                    self.logger.warning(
                        f"Global RPM limit ({rpm}) reached. Waiting {wait_time:.2f}s."
                    )
                    time.sleep(wait_time)
                self.request_count_minute = 0
                self.minute_start_time = time.time()

        time_since_last_request = current_time - self.last_request_time
        if time_since_last_request < self.request_delay:
            sleep_time = self.request_delay - time_since_last_request
            if self.debug_mode:
                self.logger.debug(f"Global delay: Waiting {sleep_time:.3f}s.")
            time.sleep(sleep_time)

        self.last_request_time = time.time()
        self.request_count_minute += 1

    def _respect_key_limit(self, key: str) -> bool:
        # This logic is identical to the one in LLM_API_Translator
        rpm = self.requests_per_minute
        if rpm <= 0:
            return True
        now = time.time()
        count, start_time = self.key_usage.get(key, (0, now))
        if now - start_time >= 60:
            count, start_time = 0, now
        if count >= rpm:
            wait_time = 60.1 - (now - start_time)
            if wait_time > 0:
                self.logger.warning(
                    f"RPM limit ({rpm}) for key {key[:6]}... reached. Waiting {wait_time:.2f}s."
                )
                time.sleep(wait_time)
            self.key_usage[key] = (0, time.time())
            return False
        return True

    def _select_api_key(self) -> Optional[str]:
        # This logic is identical to the one in LLM_API_Translator
        api_keys = self.multiple_keys_list
        single_key = self.api_key
        if self.provider in GEMINI_PROVIDERS:
            if api_keys:
                key = api_keys[self.current_key_index % len(api_keys)]
                self.current_key_index += 1
                return key
            from utils.gemini_proxy_launcher import get_saved_api_key
            return single_key or get_saved_api_key() or None
        if not api_keys and not single_key:
            return "local-ocr" if self.provider in ("LLM Studio", "Ollama") else None

        if not api_keys:
            if self._respect_key_limit(single_key):
                now = time.time()
                count, start_time = self.key_usage.get(single_key, (0, now))
                self.key_usage[single_key] = (count + 1, start_time)
                return single_key
            return None

        start_index = self.current_key_index
        for i in range(len(api_keys)):
            index = (start_index + i) % len(api_keys)
            key = api_keys[index]
            if self._respect_key_limit(key):
                now = time.time()
                count, start_time = self.key_usage.get(key, (0, now))
                self.key_usage[key] = (count + 1, start_time)
                self.current_key_index = (index + 1) % len(api_keys)
                return key
        self.logger.error("All API keys are rate-limited.")
        return None

    def _request_ocr(self, messages, crop_count: int = 0) -> List[str]:
        api_key = self._select_api_key()
        if not api_key:
            raise ValueError("No API key available for OCR.")
        if self.client is None or self.client.api_key != api_key:
            self._initialize_client(api_key)

        model = (self.override_model or self.model).split(": ", 1)[-1]
        managed_gemini = self.provider in GEMINI_PROVIDERS
        candidates = QUOTA_TRACKER.get_candidate_models(model) if managed_gemini else [model]
        if not candidates:
            raise RuntimeError("Gemini OCR models are cooling down or their daily quota is exhausted.")

        last_error = None
        for candidate in candidates:
            if managed_gemini:
                QUOTA_TRACKER.wait_for_rpm_slot(candidate, self.request_delay, self.requests_per_minute)
            else:
                self._respect_delay()
            options = {"response_format": {"type": "json_object"}} if crop_count else {}
            try:
                response = self.client.chat.completions.create(
                    model=candidate, messages=messages, max_tokens=self.max_response_tokens, **options
                )
                if managed_gemini:
                    QUOTA_TRACKER.record_call(candidate)
                if not response.choices or response.choices[0].finish_reason == "length":
                    raise ValueError("Missing or truncated OCR response.")
                text = (response.choices[0].message.content or "").strip()
                if not crop_count:
                    if text:
                        return [text.replace("\n", " ")]
                    raise ValueError("Empty OCR response.")
                data = json.loads(text)
                expected_ids = [str(index) for index in range(1, crop_count + 1)]
                if not isinstance(data, dict) or not all(isinstance(data.get(key), str) for key in expected_ids):
                    raise ValueError("Batch OCR returned incomplete or invalid crop IDs.")
                return [data[key] for key in expected_ids]
            except Exception as error:
                last_error = error
                if not managed_gemini or getattr(error, "status_code", None) in (401, 403):
                    raise
                QUOTA_TRACKER.record_model_error(candidate, error)
                self.logger.warning(f"OCR with {candidate} failed ({type(error).__name__}).")
        raise last_error

    def ocr(self, img_base64: str, prompt_override: str = None) -> str:
        try:
            lang_name = self.language
            prompt_text = (prompt_override or self.prompt).format(language=lang_name)

            image_content_part = {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"},
            }

            if self.provider in ["OpenAI", "Google", "OpenRouter"]:
                detail_setting = self.detail_level
                if detail_setting in ["low", "high"]:
                    image_content_part["image_url"]["detail"] = detail_setting

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        image_content_part,
                    ],
                }
            ]
            if self.system_prompt:
                messages.insert(0, {"role": "system", "content": self.system_prompt})

            return self._request_ocr(messages)[0]
        except Exception as e:
            self.logger.error(f"OCR error: {e}")
            return f"[ERROR: {type(e).__name__}]"

    def _build_batched_request(
        self,
        img: np.ndarray,
        blk_list: List[TextBlock],
        prompt: str
    ) -> List[str]:
        """Send ALL cropped text blocks in a SINGLE Gemini Vision request.
        1 page = 1 request (independent of block count) - Free-Tier Safe."""
        valid_blks: List[TextBlock] = []
        crops = []
        for blk in blk_list:
            x1, y1, x2, y2 = blk.xyxy
            if 0 <= x1 < x2 <= img.shape[1] and 0 <= y1 < y2 <= img.shape[0]:
                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                valid_blks.append(blk)
                if crop.ndim == 3 and crop.shape[-1] == 4:
                    crop = cv2.cvtColor(crop, cv2.COLOR_RGBA2RGB)
                elif crop.ndim == 2:
                    crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
                _, buffer = cv2.imencode(".jpg", crop)
                crops.append(base64.b64encode(buffer).decode("utf-8"))

        if not valid_blks:
            for blk in blk_list:
                blk.text = ""
            return [""] * len(blk_list)

        lang_name = self.language
        prompt_text = (prompt or self.prompt).format(language=lang_name)
        task_prefix = (
            "You are batch OCR. The following numbered image snippets each correspond to ONE text block.\n"
            "Return results EXACTLY as a JSON object mapping each number to its recognized text.\n"
            'Example: {"1": "Hello world", "2": "NO WAY!"}\n'
            "Recognize ALL text in each snippet (including stylized SFX/brush lettering). "
            "Consolidate each snippet's text into a single horizontal line. No explanations.\n"
            "BATCH INPUT:\n"
        )
        parts = [{"type": "text", "text": task_prefix + prompt_text}]
        for idx, b64 in enumerate(crops, start=1):
            parts.append({"type": "text", "text": f"Image {idx}:"})
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })

        messages = [{"role": "user", "content": parts}]
        if self.system_prompt:
            messages.insert(0, {"role": "system", "content": self.system_prompt})

        try:
            results = self._request_ocr(messages, crop_count=len(crops))
        except Exception as error:
            self.logger.warning(f"Batch OCR failed ({type(error).__name__}); keeping existing OCR text.")
            return [blk.get_text() for blk in valid_blks]

        for blk, text in zip(valid_blks, results):
            if text.strip() or not blk.get_text():
                blk.text = [text] if text else []
        return results

    def _ocr_blk_list(
        self, img: np.ndarray, blk_list: List[TextBlock], *args, **kwargs
    ):
        if len(blk_list) > 1:
            self._build_batched_request(img, blk_list, kwargs.get("prompt"))
            return

        im_h, im_w = img.shape[:2]
        for blk in blk_list:
            x1, y1, x2, y2 = blk.xyxy
            if 0 <= x1 < x2 <= im_w and 0 <= y1 < y2 <= im_h:
                cropped_img = img[y1:y2, x1:x2]
                _, buffer = cv2.imencode(".jpg", cropped_img)
                img_base64 = base64.b64encode(buffer).decode("utf-8")
                text = self.ocr(img_base64, prompt_override=kwargs.get("prompt"))
                if (text and not text.startswith("[ERROR:")) or not blk.get_text():
                    blk.text = [text] if text else []
            else:
                blk.text = ""

    def ocr_img(self, img: np.ndarray, prompt: str = "") -> str:
        _, buffer = cv2.imencode(".jpg", img)
        img_base64 = base64.b64encode(buffer).decode("utf-8")
        return self.ocr(img_base64, prompt_override=prompt)

    def updateParam(self, param_key: str, param_content):
        super().updateParam(param_key, param_content)
        if param_key in ["api_key", "multiple_keys", "endpoint", "proxy", "provider"]:
            self.client = None  # Force re-initialization on next call
        if param_key in ["requests_per_minute", "delay"]:
            self.request_count_minute = 0
            self.minute_start_time = time.time()
            self.last_request_time = 0
            