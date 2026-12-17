import json
import re
import urllib.error
import urllib.request

from config import SGLANG_BASE

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLMUnavailable(RuntimeError):
    pass


class QwenClient:
    def __init__(self, base_url: str = SGLANG_BASE):
        self.base_url = base_url.rstrip("/")
        self.model_name = self._model_name()

    def _request(self, path: str, payload: dict | None = None, timeout: int = 30) -> dict:
        url = self.base_url + path
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if payload is None else "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            raise LLMUnavailable(f"连不上 Qwen3-14B 服务 {url}：{exc}") from exc

    def _model_name(self) -> str:
        body = self._request("/models", timeout=10)
        return body["data"][0]["id"]

    def ping(self) -> None:
        self._model_name()

    def generate_result(self, messages: list[dict], max_tokens: int = 160, timeout: int = 30) -> dict:
        try:
            body = self._request(
                "/chat/completions",
                {
                    "model": self.model_name,
                    "messages": messages,
                    "temperature": 0,
                    "max_tokens": max_tokens,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=timeout,
            )
        except LLMUnavailable as exc:
            return {"ok": False, "text": "", "finish_reason": None, "error": str(exc)}
        choice = body["choices"][0]
        content = _THINK.sub("", (choice.get("message") or {}).get("content") or "").strip()
        return {
            "ok": True,
            "text": content,
            "finish_reason": choice.get("finish_reason"),
            "error": None,
        }

    def generate(self, messages: list[dict], max_tokens: int = 160) -> str:
        result = self.generate_result(messages, max_tokens=max_tokens, timeout=60)
        if not result["ok"]:
            raise LLMUnavailable(result["error"])
        return result["text"]
