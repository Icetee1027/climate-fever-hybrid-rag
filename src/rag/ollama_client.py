"""Small Ollama HTTP client with stable error categories."""

import json
import socket
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen


class OllamaError(RuntimeError):
    def __init__(self, message: str, error_type: str = "invalid_response"):
        super().__init__(message)
        self.error_type = error_type


class OllamaClient:
    def __init__(self, url: str = "http://localhost:11434/api/generate", model: str = "llama3.1:8b",
                 temperature: float = 0.1, timeout_sec: int = 180, seed: int | None = None):
        self.url, self.model, self.temperature, self.timeout_sec, self.seed = url, model, temperature, timeout_sec, seed

    @staticmethod
    def _request(request: Request, timeout: int) -> dict:
        try:
            with urlopen(request, timeout=timeout) as response:
                data = json.load(response)
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            return data
        except HTTPError as exc:
            raise OllamaError(f"Ollama HTTP error: {exc}", "http_error") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise OllamaError(f"Ollama request timed out: {exc}", "timeout") from exc
        except URLError as exc:
            kind = "timeout" if isinstance(exc.reason, (TimeoutError, socket.timeout)) else "connection_error"
            raise OllamaError(f"Ollama connection failed: {exc}", kind) from exc
        except (ValueError, UnicodeError) as exc:
            raise OllamaError(f"Invalid Ollama response: {exc}", "invalid_response") from exc
        except OSError as exc:
            raise OllamaError(f"Ollama connection failed: {exc}", "connection_error") from exc

    def generate(self, prompt: str) -> str:
        options = {"temperature": self.temperature}
        if self.seed is not None:
            options["seed"] = self.seed
        payload = json.dumps({"model": self.model, "prompt": prompt, "stream": False, "options": options}).encode()
        data = self._request(Request(self.url, data=payload, headers={"Content-Type": "application/json"}), self.timeout_sec)
        if not isinstance(data.get("response"), str):
            raise OllamaError("Invalid Ollama response: missing response text", "invalid_response")
        return data["response"]

    def check_health(self, timeout_sec: int = 3) -> dict:
        parts = urlsplit(self.url)
        path = parts.path.rsplit("/api/", 1)[0] + "/api/tags" if "/api/" in parts.path else "/api/tags"
        url = urlunsplit((parts.scheme, parts.netloc, path, "", ""))
        try:
            data = self._request(Request(url), timeout_sec)
            models = data.get("models")
            if not isinstance(models, list) or any(not isinstance(m, dict) or not isinstance(m.get("name"), str) for m in models):
                raise OllamaError("Invalid Ollama model list", "invalid_response")
            names = [model["name"] for model in models]
            return {"reachable": True, "models": names, "model_available": self.model in names or (":" not in self.model and self.model + ":latest" in names), "error": None}
        except (OllamaError, ValueError) as exc:
            return {"reachable": False, "models": [], "model_available": False, "error": str(exc)}
