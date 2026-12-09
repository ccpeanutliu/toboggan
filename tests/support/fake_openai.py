"""測試用的假 OpenAI-compatible server，只用標準函式庫。

用途是在沒有 GPU 的機器上把 bench、fixture 錄製與 accept 流程整條跑過一次。
它不是 vLLM 的模擬，回應格式不代表 vLLM 的行為。

  python -m tests.support.fake_openai --port 18000 [--ready-after 0.5] [--token-delay 0.001]
                                      [--reject-token-prompts] [--fail-start]
                                      [--tokens-per-chunk N] [--empty-text]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "fake-model"
CHAT_FIELDS = {
    "model",
    "messages",
    "tools",
    "tool_choice",
    "stream",
    "stream_options",
    "stop",
    "seed",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
    "chat_template_kwargs",
    "reasoning_effort",
}
COMPLETION_FIELDS = (CHAT_FIELDS - {"messages", "tools", "tool_choice", "chat_template_kwargs"}) | {
    "prompt",
    "ignore_eos",
}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "fake-openai"

    def log_message(self, *args) -> None:  # 安靜
        pass

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _text(self, status: int, text: str) -> None:
        body = text.encode()
        self.send_response(status)
        self.send_header("content-type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._json(
            status, {"error": {"message": message, "type": "invalid_request_error", "code": status}}
        )

    def do_GET(self) -> None:  # noqa: N802
        cfg = self.server.cfg
        if self.path == "/health":
            ready = time.time() >= cfg["ready_at"]
            self._json(200 if ready else 503, {})
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})
        elif self.path == "/metrics":
            self._text(
                200, f"# TYPE fake:requests_total counter\nfake:requests_total {cfg['requests']}\n"
            )
        elif self.path == "/version":
            self._json(200, {"version": "fake-0"})
        else:
            self._error(404, "Not Found")

    def do_POST(self) -> None:  # noqa: N802
        cfg = self.server.cfg
        cfg["requests"] += 1
        raw = self.rfile.read(int(self.headers.get("content-length", 0)))
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            return self._error(400, "malformed JSON")
        is_chat = self.path == "/v1/chat/completions"
        if not is_chat and self.path != "/v1/completions":
            return self._error(404, "Not Found")
        unknown = sorted(set(body) - (CHAT_FIELDS if is_chat else COMPLETION_FIELDS))
        if unknown:
            return self._error(400, f"unsupported field: {unknown[0]}")
        if body.get("model") != MODEL:
            return self._error(404, f"The model `{body.get('model')}` does not exist.")
        if is_chat:
            if not body.get("messages"):
                return self._error(400, "messages is required")
            prompt_tokens = sum(len(str(m.get("content", "")).split()) for m in body["messages"])
        else:
            prompt = body.get("prompt")
            if isinstance(prompt, list):
                if cfg["reject_token_prompts"]:
                    return self._error(400, "token id prompts are not supported")
                prompt_tokens = len(prompt)
            else:
                prompt_tokens = 3 * len(str(prompt).split())  # 假裝每個詞 3 個 token
        if not 0 <= body.get("temperature", 1) <= 2:
            return self._error(400, "temperature out of range")
        n = body.get("max_completion_tokens") or body.get("max_tokens") or 16
        if n > 1_000_000:
            return self._error(400, "max_tokens is too large")
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": n,
            "total_tokens": prompt_tokens + n,
        }
        words = [f"tok{i} " for i in range(n)]

        def choice(text: str, finish: str | None, delta: bool) -> dict:
            if not is_chat:
                return {"index": 0, "text": text, "finish_reason": finish}
            key = "delta" if delta else "message"
            return {
                "index": 0,
                key: {"role": "assistant", "content": text},
                "finish_reason": finish,
            }

        base = {
            "id": "fake-1",
            "model": MODEL,
            "object": "chat.completion" if is_chat else "text_completion",
        }
        if not body.get("stream"):
            time.sleep(cfg["token_delay"] * n)
            return self._json(
                200, base | {"choices": [choice("".join(words), "length", False)], "usage": usage}
            )

        self.send_response(200)
        self.send_header("content-type", "text/event-stream; charset=utf-8")
        self.send_header("connection", "close")
        self.end_headers()

        def emit(payload) -> None:
            data = payload if isinstance(payload, str) else json.dumps(payload)
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()

        per_chunk = cfg["tokens_per_chunk"]
        groups = [words[i : i + per_chunk] for i in range(0, n, per_chunk)]
        for i, group in enumerate(groups):
            time.sleep(cfg["token_delay"])
            text = "" if cfg["empty_text"] else "".join(group)
            emit(
                base | {"choices": [choice(text, "length" if i == len(groups) - 1 else None, True)]}
            )
        if (body.get("stream_options") or {}).get("include_usage"):
            emit(base | {"choices": [], "usage": usage})
        emit("[DONE]")
        self.close_connection = True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1", help="在容器裡執行時用 0.0.0.0")
    parser.add_argument("--ready-after", type=float, default=0.0)
    parser.add_argument("--token-delay", type=float, default=0.0)
    parser.add_argument("--reject-token-prompts", action="store_true")
    parser.add_argument(
        "--tokens-per-chunk", type=int, default=1, help="模擬 MTP：一個 chunk 帶多個 token"
    )
    parser.add_argument(
        "--empty-text", action="store_true", help="模擬特殊 token：chunk 的文字是空字串"
    )
    parser.add_argument(
        "--fail-start", action="store_true", help="模擬啟動失敗：印出錯誤後以非零狀態結束"
    )
    args = parser.parse_args(argv)
    if args.fail_start:
        print("INFO loading model weights")
        print(
            "RuntimeError: CUDA error: no kernel image is available for execution on the device",
            file=sys.stderr,
        )
        return 1
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.cfg = {
        "ready_at": time.time() + args.ready_after,
        "token_delay": args.token_delay,
        "reject_token_prompts": args.reject_token_prompts,
        "tokens_per_chunk": args.tokens_per_chunk,
        "empty_text": args.empty_text,
        "requests": 0,
    }
    print(f"fake server listening on {args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
