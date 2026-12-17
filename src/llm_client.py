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

    def _request(self, path: str, payload: dict | None = None, timeout: int = 180) -> dict:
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
        except urllib.error.URLError as exc:
            raise LLMUnavailable(f"连不上 Qwen3-14B 服务 {url}：{exc}") from exc

    def _model_name(self) -> str:
        body = self._request("/models", timeout=10)
        return body["data"][0]["id"]

    def generate(self, messages: list[dict], max_tokens: int = 160) -> str:
        body = self._request(
            "/chat/completions",
            {
                "model": self.model_name,
                "messages": messages,
                "temperature": 0,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        message = body["choices"][0]["message"]
        content = message.get("content") or ""
        content = _THINK.sub("", content).strip()
        return content or "这句我暂时没组织好，请您换个说法或补充一下商品信息。"
