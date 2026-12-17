import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from . import config
from .brain import BrainError, OllamaBrain
from .memory import Store


store = Store(config.DB_PATH)
brain = OllamaBrain(config.OLLAMA_URL, config.MODEL)


class Handler(BaseHTTPRequestHandler):
    server_version = "LyriousLocal/0.1"

    def log_message(self, format, *args):
        print(f"[lyrious] {self.address_string()} {format % args}")

    def send_json(self, status: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_stream_event(self, payload: dict):
        self.wfile.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        self.wfile.flush()

    def read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > config.MAX_REQUEST_BYTES:
            raise ValueError("Request body is empty or too large.")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object.")
        return data

    def is_local_request(self):
        host = urlparse(f"http://{self.headers.get('Host', '')}")
        allowed = {"127.0.0.1", "localhost", "::1"}
        if host.hostname not in allowed or host.port != config.PORT:
            return False
        origin = self.headers.get("Origin")
        if origin:
            parsed_origin = urlparse(origin)
            if (
                parsed_origin.scheme != "http"
                or parsed_origin.hostname not in allowed
                or parsed_origin.port != config.PORT
            ):
                return False
        return True

    def do_GET(self):
        if not self.is_local_request():
            self.send_json(403, {"error": "Local requests only."})
            return
        path = urlparse(self.path).path
        if path == "/api/status":
            reachable, model_available = brain.status()
            self.send_json(200, {
                "app": "Lyrious",
                "model": config.MODEL,
                "ollama_reachable": reachable,
                "model_available": model_available,
                "data_dir": str(config.DATA_DIR),
            })
            return
        if path == "/api/history":
            self.send_json(200, {"messages": store.recent_messages(100)})
            return
        if path == "/api/memories":
            self.send_json(200, {"memories": store.list_memories()})
            return
        self.serve_static(path)

    def do_POST(self):
        if not self.is_local_request():
            self.send_json(403, {"error": "Local requests only."})
            return
        path = urlparse(self.path).path
        try:
            data = self.read_json()
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            self.send_json(400, {"error": str(exc)})
            return

        if path == "/api/chat":
            content = data.get("message")
            reasoning = data.get("reasoning", False)
            if not isinstance(content, str) or not content.strip():
                self.send_json(400, {"error": "Enter a message first."})
                return
            if not isinstance(reasoning, bool):
                self.send_json(400, {"error": "Reasoning must be true or false."})
                return
            content = content.strip()
            if len(content) > config.MAX_MESSAGE_CHARS:
                self.send_json(400, {"error": "Message is too long."})
                return
            if content.lower().startswith("remember:"):
                memory = content[len("remember:"):].strip()
                if not memory:
                    self.send_json(400, {"error": "Write what you want Lyrious to remember."})
                    return
                memory_id = store.add_memory(memory[:1000])
                acknowledgement = "Saved to your local memory. You can review or delete it in Memories."
                store.add_message("user", content)
                store.add_message("assistant", acknowledgement)
                self.send_json(200, {"reply": acknowledgement, "saved_memory_id": memory_id})
                return

            store.add_message("user", content)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            answer_parts = []
            try:
                for chunk in brain.stream_reply(store.recent_messages(24), store.list_memories(), reasoning):
                    answer_parts.append(chunk)
                    self.send_stream_event({"token": chunk})
                answer = "".join(answer_parts).strip()
                if not answer:
                    raise BrainError("Ollama returned an empty reply.")
                store.add_message("assistant", answer)
                self.send_stream_event({"done": True})
            except (BrainError, BrokenPipeError, ConnectionResetError) as exc:
                if isinstance(exc, BrainError):
                    self.send_stream_event({"error": str(exc)})
            return

        if path == "/api/memories":
            content = data.get("content")
            if not isinstance(content, str) or not content.strip():
                self.send_json(400, {"error": "Memory cannot be empty."})
                return
            if len(content) > 1000:
                self.send_json(400, {"error": "Memory must be 1,000 characters or fewer."})
                return
            memory_id = store.add_memory(content.strip())
            self.send_json(201, {"id": memory_id})
            return

        if path == "/api/history/clear":
            store.clear_history()
            self.send_json(200, {"ok": True})
            return

        self.send_json(404, {"error": "Not found."})

    def do_DELETE(self):
        if not self.is_local_request():
            self.send_json(403, {"error": "Local requests only."})
            return
        path = urlparse(self.path).path
        if path.startswith("/api/memories/"):
            try:
                memory_id = int(path.rsplit("/", 1)[1])
            except ValueError:
                self.send_json(400, {"error": "Invalid memory ID."})
                return
            if store.delete_memory(memory_id):
                self.send_json(200, {"ok": True})
            else:
                self.send_json(404, {"error": "Memory not found."})
            return
        self.send_json(404, {"error": "Not found."})

    def serve_static(self, request_path: str):
        relative = "index.html" if request_path in ("", "/") else unquote(request_path.lstrip("/"))
        root = config.WEB_DIR.resolve()
        target = (root / relative).resolve()
        if target != root and root not in target.parents:
            self.send_error(403)
            return
        if not target.is_file():
            self.send_error(404)
            return
        content = target.read_bytes()
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in ("application/javascript",):
            content_type += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)


def main():
    server = ThreadingHTTPServer((config.HOST, config.PORT), Handler)
    print(f"Lyrious running at http://{config.HOST}:{config.PORT}")
    print(f"Model: {config.MODEL} | Data: {config.DATA_DIR}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Lyrious.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
