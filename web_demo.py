from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.agent.graph import run_agent

ROOT_DIR = Path(__file__).resolve().parent
INDEX_PATH = ROOT_DIR / "web" / "index.html"
ALLOWED_PROVIDERS = {"custom", "google", "ollama"}
ALLOWED_ROLES = {"user", "assistant"}
MAX_HISTORY_MESSAGES = 20


def run_order_agent(payload: dict[str, Any]) -> dict[str, Any]:
    query = str(payload.get("query", "")).strip()
    provider = str(payload.get("provider", "custom")).strip().lower()
    model_name = str(payload.get("model_name", "")).strip() or None
    conversation_history = _parse_history(payload.get("history", []))

    if not query:
        raise ValueError("Vui long nhap yeu cau dat hang.")
    if provider not in ALLOWED_PROVIDERS:
        raise ValueError(f"Provider khong hop le: {provider}.")

    result = run_agent(
        query,
        provider=provider,
        model_name=model_name,
        conversation_history=conversation_history,
    )
    return result.model_dump()


def _parse_history(raw_history: Any) -> list[dict[str, str]]:
    if not isinstance(raw_history, list):
        raise ValueError("Lich su hoi thoai phai la danh sach.")
    if len(raw_history) > MAX_HISTORY_MESSAGES:
        raise ValueError(f"Lich su hoi thoai chi duoc toi da {MAX_HISTORY_MESSAGES} tin nhan.")

    history: list[dict[str, str]] = []
    for item in raw_history:
        if not isinstance(item, dict):
            raise ValueError("Moi tin nhan trong lich su phai la object.")
        role = str(item.get("role", "")).strip().lower()
        content = str(item.get("content", "")).strip()
        if role not in ALLOWED_ROLES:
            raise ValueError(f"Role khong hop le trong lich su: {role}.")
        if not content:
            raise ValueError("Noi dung tin nhan trong lich su khong duoc de trong.")
        history.append({"role": role, "content": content})
    return history


class DemoHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path in {"/", "/index.html"}:
            self._send_bytes(INDEX_PATH.read_bytes(), "text/html; charset=utf-8")
            return
        if self.path == "/api/health":
            self._send_json({"status": "ok"})
            return
        self._send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path != "/api/chat":
            self._send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length > 100_000:
                raise ValueError("Request qua lon.")
            payload = json.loads(self.rfile.read(content_length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("JSON payload phai la object.")
            self._send_json(run_order_agent(payload))
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": f"Khong the xu ly yeu cau: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[web] {self.address_string()} - {format % args}")

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(data, "application/json; charset=utf-8", status)

    def _send_bytes(
        self,
        data: bytes,
        content_type: str,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the OrderDesk HTML demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(f"OrderDesk demo: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
