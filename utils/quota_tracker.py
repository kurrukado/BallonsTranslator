import os
import time
import json
import datetime
import math
import threading
from email.utils import parsedate_to_datetime
from typing import Dict, List, Optional, Any

try:
    import zoneinfo
    PT_TZ = zoneinfo.ZoneInfo("America/Los_Angeles")
except Exception:
    # ponytail: no zoneinfo, DST off by 1hr
    PT_TZ = datetime.timezone(datetime.timedelta(hours=-8))

# Root directory
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT_DIR, "cache")
QUOTA_STATE_FILE = os.path.join(CACHE_DIR, "quota_state.json")
RESUME_STATE_FILE = os.path.join(CACHE_DIR, "translation_resume_state.json")

# Conservative local pacing. The API supplies the actual project limits.
DEFAULT_QUOTA_PROFILES = {
    "gemini-4-hydrogen": {"rpm": 5, "tier": "primary"},
    "gemini-3.8-flash": {"rpm": 5, "tier": "reserve"},
    "gemini-3.6-flash": {"rpm": 5, "tier": "reserve"},
    "gemini-3.5-flash-lite": {"rpm": 10, "tier": "reserve"},
    "gemini-3.1-flash-lite": {"rpm": 10, "tier": "optional"},
    "gemini-3.5-flash": {"rpm": 5, "tier": "optional"},
}
BLACKLISTED_MODELS = {
    "gemini-3.7-flash", "gemini-3-flash-preview", "gemini-3.1-pro-preview",
    "gemini-2.5-pro", "gemini-3.1-pro", "gemini-2-flash", "gemini-2-flash-lite",
    "gemini-pro", "gemini-1.5-pro", "gemini-2.5-flash-lite", "gemini-3-flash", "gemini-2.5-flash",
}
GEMINI_PROVIDERS = ("Google", "Gemini Proxy")
GEMINI_MODELS = tuple(DEFAULT_QUOTA_PROFILES)
GEMINI_FALLBACK_MODELS = tuple(model for model in GEMINI_MODELS if DEFAULT_QUOTA_PROFILES[model]["tier"] != "optional")


class QuotaTracker:
    """
    Thread-safe Quota & Rate-Limit Tracker for Google AI Studio Free Tier.
    Tracks daily request counts (RPD), per-model request intervals (RPM),
    and enforces tiered model selection with safe persistence across app restarts.
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(QuotaTracker, cls).__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        self._mutex = threading.RLock()
        self.profiles = dict(DEFAULT_QUOTA_PROFILES)
        self.usage_today: Dict[str, int] = {}
        self.exhausted_today: Dict[str, bool] = {}
        self.cooldown_until: Dict[str, float] = {}
        self.last_request_time: Dict[str, float] = {}
        self.current_pt_date = self._get_current_pt_date()
        self._load_state()

    def _get_current_pt_date(self) -> str:
        """Get current date in US Pacific Time (UTC-8 / UTC-7) where AI Studio quotas reset at 00:00."""
        return datetime.datetime.now(PT_TZ).strftime("%Y-%m-%d")

    def _check_and_reset_daily(self):
        """Check if day boundary in Pacific Time has rolled over, and reset counts if needed."""
        today = self._get_current_pt_date()
        if today != self.current_pt_date:
            self.current_pt_date = today
            self.usage_today.clear()
            self.exhausted_today.clear()
            self._save_state()

    def _normalize_model_name(self, model: str) -> str:
        if not model:
            return GEMINI_MODELS[0]
        m = model.strip()
        if ": " in m:
            m = m.split(": ", 1)[1]
        if m.startswith("models/"):
            m = m[7:]
        return m

    def _load_state(self):
        """Load persistent quota usage state from cache/quota_state.json."""
        with self._mutex:
            try:
                with open(QUOTA_STATE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                return
            if isinstance(data, dict) and data.get("date") == self.current_pt_date:
                usage = data.get("usage_today")
                if isinstance(usage, dict):
                    self.usage_today = {name: count for name, count in usage.items() if type(count) is int and count >= 0}
                exhausted = data.get("daily_exhausted_models")
                if isinstance(exhausted, dict):
                    self.exhausted_today = {name: True for name, value in exhausted.items() if value is True}

    def _save_state(self):
        """Persist state to cache/quota_state.json."""
        with self._mutex:
            try:
                os.makedirs(CACHE_DIR, exist_ok=True)
                payload = {
                    "date": self.current_pt_date,
                    "updated_at": datetime.datetime.now().isoformat(),
                    "reset_time_pt": "00:00 US Pacific Time",
                    "usage_today": self.usage_today,
                    "daily_exhausted_models": self.exhausted_today,
                    "model_profiles": {
                        k: {
                            "rpm": v["rpm"],
                            "rpd": v.get("rpd"),
                            "tier": v["tier"],
                            "used_today": self.usage_today.get(k, 0),
                            "remaining_today": self.get_remaining_rpd(k),
                            "is_exhausted": self.is_rpd_exhausted(k)
                        }
                        for k, v in self.profiles.items()
                    }
                }
                tmp_path = QUOTA_STATE_FILE + ".tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
                os.replace(tmp_path, QUOTA_STATE_FILE)
            except Exception:
                pass

    def is_blacklisted(self, model: str) -> bool:
        return self._normalize_model_name(model) in BLACKLISTED_MODELS

    def get_remaining_rpd(self, model: str) -> Optional[int]:
        with self._mutex:
            self._check_and_reset_daily()
            name = self._normalize_model_name(model)
            if self.is_blacklisted(name) or self.exhausted_today.get(name):
                return 0
            limit = self.profiles.get(name, {}).get("rpd")
            return None if limit is None else max(0, limit - self.usage_today.get(name, 0))

    def is_rpd_exhausted(self, model: str) -> bool:
        return self.get_remaining_rpd(model) == 0

    def record_429_exhaustion(self, model: str, reason: str = "Daily quota exceeded"):
        with self._mutex:
            self._check_and_reset_daily()
            self.exhausted_today[self._normalize_model_name(model)] = True
            self._save_state()

    def record_model_error(self, model: str, error: Exception) -> bool:
        """Return whether a model-specific failure should trigger immediate fallback."""
        status = getattr(error, "status_code", None)
        name = self._normalize_model_name(model)
        if status == 429:
            body = getattr(error, "body", None)
            if isinstance(body, list):
                body = body[0] if body else None
            if isinstance(body, dict) and isinstance(body.get("error"), dict):
                body = body["error"]
            raw_details = body.get("details") if isinstance(body, dict) else None
            details = [d for d in raw_details if isinstance(d, dict)] if isinstance(raw_details, list) else []
            violations = [
                v for detail in details if isinstance(detail.get("violations"), list)
                for v in detail["violations"] if isinstance(v, dict)
            ]
            if any("perday" in (str(v.get("quotaId", "")) + str(v.get("quotaMetric", ""))).lower()
                   or str(v.get("quotaValue")) == "0" for v in violations):
                self.record_429_exhaustion(name)
                return True
            headers = getattr(getattr(error, "response", None), "headers", None) or {}
            retry_after = headers.get("retry-after") or headers.get("Retry-After")
            delay = 60.0
            for hint in (retry_after, *(d.get("retryDelay") for d in details)):
                if not isinstance(hint, str):
                    continue
                try:
                    seconds = float(hint.removesuffix("s"))
                except ValueError:
                    try:
                        seconds = parsedate_to_datetime(hint).timestamp() - time.time()
                    except (OverflowError, TypeError, ValueError):
                        continue
                if math.isfinite(seconds):
                    delay = max(1.0, seconds)
                    break
        elif status == 404:
            delay = 3600.0
        elif status in (408, 500, 502, 503, 504) or isinstance(error, TimeoutError) or type(error).__name__ == "APITimeoutError":
            delay = 30.0
        else:
            return False
        with self._mutex:
            self.cooldown_until[name] = max(self.cooldown_until.get(name, 0), time.monotonic() + delay)
        return True

    def wait_for_rpm_slot(self, model: str, min_interval: float = 0, max_rpm: int = 0) -> float:
        with self._mutex:
            name = self._normalize_model_name(model)
            rpm = self.profiles.get(name, {}).get("rpm", 10)
            if max_rpm > 0:
                rpm = min(rpm, max_rpm)
            now = time.monotonic()
            start = max(now, self.last_request_time.get(name, now))
            self.last_request_time[name] = start + max(60.0 / rpm, min_interval)
        wait = start - now
        if wait > 0:
            time.sleep(wait)
        return wait

    def record_call(self, model: str):
        with self._mutex:
            self._check_and_reset_daily()
            name = self._normalize_model_name(model)
            self.usage_today[name] = self.usage_today.get(name, 0) + 1
            self._save_state()

    def get_candidate_models(self, preferred_model: Optional[str] = None, *, allow_custom: bool = False) -> List[str]:
        with self._mutex:
            models = list(GEMINI_FALLBACK_MODELS)
            if preferred_model:
                preferred = self._normalize_model_name(preferred_model)
                if preferred in self.profiles or (allow_custom and preferred and not self.is_blacklisted(preferred)):
                    models = [preferred] + [m for m in models if m != preferred]
            now = time.monotonic()
            return [m for m in models if not self.is_rpd_exhausted(m) and self.cooldown_until.get(m, 0) <= now]

    def are_all_quotas_exhausted(self) -> bool:
        with self._mutex:
            return all(self.is_rpd_exhausted(m) for m in GEMINI_FALLBACK_MODELS)

    def get_reset_timing_info(self) -> str:
        """Returns human-readable explanation of when quotas will reset."""
        now_pt = datetime.datetime.now(PT_TZ)
        tomorrow_pt = (now_pt + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        diff_hours = (tomorrow_pt - now_pt).total_seconds() / 3600.0
        return f"00:00 Pacific Time (~{diff_hours:.1f} giờ nữa)"

    def save_resume_state(self, chapter_info: Dict[str, Any], completed_sub_batches: int, total_sub_batches: int, results: Dict[int, Any]) -> str:
        """Save clean checkpoint resume state when quotas are exhausted."""
        with self._mutex:
            os.makedirs(CACHE_DIR, exist_ok=True)
            checkpoint = {
                "saved_at": datetime.datetime.now().isoformat(),
                "quota_reset_estimated": self.get_reset_timing_info(),
                "chapter_info": chapter_info,
                "progress": {
                    "completed_sub_batches": completed_sub_batches,
                    "total_sub_batches": total_sub_batches,
                    "is_complete": completed_sub_batches >= total_sub_batches
                },
                "completed_results": results
            }
            tmp_path = RESUME_STATE_FILE + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(checkpoint, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, RESUME_STATE_FILE)
            return RESUME_STATE_FILE


# Global singleton helper
QUOTA_TRACKER = QuotaTracker()
