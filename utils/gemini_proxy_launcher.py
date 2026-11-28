import hashlib
import hmac
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from utils import shared
from utils.logger import logger as LOGGER

PROXY_ENDPOINT = "http://127.0.0.1:8080/v1"
PROXY_TOKEN_HEADER = "X-Balloons-Proxy-Token"
PROXY_DEFAULT_ALIAS = "gemini-proxy-key"
GOOGLE_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai"

_proxy_lock = threading.RLock()
_proxy_process = None
_proxy_token = ""
_key_version = 0
_key_aliases = {}


def _proxy_ready(timeout=0.2):
    if _proxy_process is None or _proxy_process.poll() is not None:
        return False
    try:
        with closing(HTTPConnection("127.0.0.1", 8080, timeout=timeout)) as connection:
            connection.request("GET", "/api/status")
            response = connection.getresponse()
            if response.status != 200:
                return False
            status = json.loads(response.read(4096))
        expected = hashlib.sha256(_proxy_token.encode("ascii")).hexdigest()
        return (
            status.get("status") == "running"
            and hmac.compare_digest(status.get("instance", ""), expected)
            and status.get("key_version") == _key_version
            and _proxy_process.poll() is None
        )
    except (AttributeError, OSError, TypeError, ValueError, HTTPException):
        return False


def is_proxy_alive(timeout=0.2):
    with _proxy_lock:
        return _proxy_ready(timeout)


def get_saved_api_key():
    # 1. Primary: Try reading from user-setting/secrets.json
    try:
        secrets_path = Path(shared.SECRETS_PATH)
        if secrets_path.exists():
            with open(secrets_path, "r", encoding="utf-8") as f:
                s_data = json.load(f)
            key = (s_data.get("gemini_api_key") or s_data.get("api_key") or "").strip()
            if key and not key.startswith("#") and "YOUR_GEMINI" not in key:
                return key
    except Exception:
        pass

    # 2. Secondary: Try reading from user-setting/config.json
    try:
        cfg_path = Path(shared.CONFIG_PATH)
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                key = data.get("module", {}).get("translator_params", {}).get("LLM_API_Translator", {}).get("apikey", "")
                if isinstance(key, dict):
                    key = key.get("value", "")
                key = key.strip()
            if key and not key.startswith("#") and "YOUR_GEMINI" not in key:
                return key
    except Exception:
        pass

    # 3. Fallback: Try reading legacy api-key.txt
    possible_txt_paths = [
        Path(shared.PROGRAM_PATH) / "gemini-proxy" / "api-key.txt",
        Path("gemini-proxy/api-key.txt"),
    ]
    for txt_path in possible_txt_paths:
        if txt_path.exists():
            try:
                key = txt_path.read_text(encoding="utf-8").strip()
                if key and not key.startswith("#") and "YOUR_GEMINI" not in key:
                    return key
            except Exception:
                pass

    # 3. Try env var
    return os.environ.get("GEMINI_API_KEY", "").strip()


def _register_proxy_key(alias, api_key):
    global _key_version
    try:
        # The inherited pipe connects directly to the child. HTTP clients only
        # receive the temporary alias, even if the proxy port changes hands.
        payload = json.dumps({"Alias": alias, "Key": api_key}).encode("ascii") + b"\n"
        if len(payload) > 4096:
            return False
        _proxy_process.stdin.write(payload)
        _proxy_process.stdin.flush()
        _key_version += 1
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            if _proxy_ready():
                return True
            if _proxy_process.poll() is not None:
                break
            time.sleep(0.025)
    except OSError:
        pass
    stop_gemini_proxy()
    return False


def sync_proxy_api_key(api_key: str):
    with _proxy_lock:
        return bool(api_key and ensure_gemini_proxy_running() and _register_proxy_key(PROXY_DEFAULT_ALIAS, api_key))


def get_gemini_proxy_credentials(api_key: str):
    """Return the HTTP credentials for the owned child, starting it if needed."""
    with _proxy_lock:
        if not ensure_gemini_proxy_running():
            return None
        if not api_key or api_key == PROXY_DEFAULT_ALIAS:
            return PROXY_DEFAULT_ALIAS, _proxy_token
        alias = _key_aliases.get(api_key)
        if alias is None:
            alias = secrets.token_urlsafe(32)
            if not _register_proxy_key(alias, api_key):
                return None
            _key_aliases[api_key] = alias
        return alias, _proxy_token


def create_gemini_client(api_key: str):
    import httpx
    from openai import OpenAI

    credentials = get_gemini_proxy_credentials(api_key)
    if credentials:
        alias, token = credentials
        return OpenAI(
            api_key=alias, base_url=PROXY_ENDPOINT, max_retries=0,
            default_headers={PROXY_TOKEN_HEADER: token}, http_client=httpx.Client(trust_env=False),
        )
    if not api_key:
        raise RuntimeError("A Gemini API key is required for direct Google requests.")
    return OpenAI(api_key=api_key, base_url=GOOGLE_ENDPOINT, max_retries=0)


def stop_gemini_proxy():
    global _proxy_process, _proxy_token, _key_version
    with _proxy_lock:
        process = _proxy_process
        _proxy_process = None
        _proxy_token = ""
        _key_version = 0
        _key_aliases.clear()
        if process is None:
            return
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def restart_gemini_proxy():
    with _proxy_lock:
        stop_gemini_proxy()
        return ensure_gemini_proxy_running()


def ensure_gemini_proxy_running():
    global _proxy_process, _proxy_token
    with _proxy_lock:
        if _proxy_process is not None and _proxy_process.poll() is None:
            return True
        stop_gemini_proxy()
        name = "gemini-proxy.exe" if sys.platform == "win32" else "gemini-proxy"
        proxy_exe = Path(__file__).resolve().parent.parent / "gemini-proxy" / name
        if not proxy_exe.is_file():
            return False

        try:
            _proxy_token = secrets.token_urlsafe(32)
            env = {"BALLOONS_GEMINI_PROXY_TOKEN": _proxy_token}
            if sys.platform == "win32" and "SystemRoot" in os.environ:
                env["SystemRoot"] = os.environ["SystemRoot"]
            _proxy_process = subprocess.Popen(
                [str(proxy_exe)],
                cwd=proxy_exe.parent,
                env=env,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and _proxy_process.poll() is None:
                if _proxy_ready():
                    return True
                time.sleep(0.05)
            LOGGER.warning("[Gemini Proxy] The bundled proxy did not become ready.")
        except OSError as error:
            LOGGER.warning(f"[Gemini Proxy] Failed to start the bundled proxy: {error}")
        stop_gemini_proxy()
        return False
