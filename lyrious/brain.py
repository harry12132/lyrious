import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import urlsplit, urlunsplit


SYSTEM_PROMPT = """You are Lyrious, a grounded, thoughtful local AI companion.
Be natural, useful, and honest. Do not claim to have senses, feelings, or abilities
that are not connected to this prototype. You currently only receive text and can
reply with text. You cannot see the user's room, hear them, control devices, or act
in the background. Treat saved memories as context, not unquestionable truth.
If a memory appears outdated or conflicts with what the user says now, ask or defer
to the user's current statement. Never claim an action was completed unless a tool
actually completed it."""


class BrainError(RuntimeError):
    pass


class OllamaBrain:
    def __init__(
        self,
        endpoint: str,
        model: str,
        timeout: int = 120,
        max_response_tokens: int = 256,
        context_tokens: int = 4096,
    ):
        self.endpoint = endpoint
        self.model = model
        self.timeout = timeout
        self.max_response_tokens = max_response_tokens
        self.context_tokens = context_tokens

    def status(self) -> tuple[bool, bool]:
        parts = urlsplit(self.endpoint)
        base_path = parts.path.rsplit("/", 1)[0]
        tags_url = urlunsplit((parts.scheme, parts.netloc, base_path + "/tags", "", ""))
        request = Request(tags_url, headers={"Accept": "application/json"})
        try:
            with urlopen(request, timeout=2) as response:
                data = json.loads(response.read().decode("utf-8"))
            names = {item.get("name") for item in data.get("models", [])}
            return True, self.model in names
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError, UnicodeDecodeError):
            return False, False

    def _messages(self, messages: list[dict], memories: list[dict], reasoning: bool) -> list[dict]:
        memory_text = "\n".join(f"- {item['content']}" for item in memories)
        system = SYSTEM_PROMPT
        if memory_text:
            system += "\n\nUser-approved saved memories:\n" + memory_text
        prepared = [{"role": item["role"], "content": item["content"]} for item in messages]
        if prepared and prepared[-1]["role"] == "user":
            directive = "/think" if reasoning else "/no_think"
            prepared[-1]["content"] = prepared[-1]["content"].rstrip() + "\n" + directive
        return [{"role": "system", "content": system}, *prepared]

    def _payload(self, messages: list[dict], memories: list[dict], reasoning: bool) -> dict:
        return {
            "model": self.model,
            "stream": True,
            "messages": self._messages(messages, memories, reasoning),
            "options": {
                "temperature": 0.7,
                "num_predict": self.max_response_tokens,
                "num_ctx": self.context_tokens,
            },
        }

    def stream_reply(self, messages: list[dict], memories: list[dict], reasoning: bool = False):
        payload = self._payload(messages, memories, reasoning)
        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                for raw_line in response:
                    if not raw_line.strip():
                        continue
                    try:
                        event = json.loads(raw_line.decode("utf-8"))
                    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                        raise BrainError("Ollama returned an invalid streaming response.") from exc
                    if event.get("error"):
                        raise BrainError(str(event["error"]))
                    content = event.get("message", {}).get("content", "")
                    if content:
                        yield content
                    if event.get("done"):
                        return
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise BrainError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise BrainError(
                "Cannot reach Ollama. Start Ollama and check that the selected model is installed."
            ) from exc
        except TimeoutError as exc:
            raise BrainError("Ollama took too long to respond. Try again.") from exc

    def reply(self, messages: list[dict], memories: list[dict], reasoning: bool = False) -> str:
        return "".join(self.stream_reply(messages, memories, reasoning)).strip()
