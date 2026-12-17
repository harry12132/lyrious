const messagesEl = document.querySelector("#messages");
const welcomeEl = document.querySelector("#welcome");
const chatForm = document.querySelector("#chat-form");
const messageInput = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const reasoningToggle = document.querySelector("#reasoning-toggle");
const memoryList = document.querySelector("#memory-list");
const emptyMemories = document.querySelector("#empty-memories");

function addMessage(role, content, isError = false) {
  welcomeEl?.remove();
  const row = document.createElement("article");
  row.className = `message ${role}${isError ? " error" : ""}`;
  const label = document.createElement("div");
  label.className = "message-role";
  label.textContent = role === "assistant" ? "LYR" : role === "user" ? "YOU" : "ERR";
  const body = document.createElement("div");
  body.className = "message-content";
  body.textContent = content;
  row.append(label, body);
  messagesEl.append(row);
  row.scrollIntoView({ block: "nearest", behavior: "auto" });
  return body;
}

async function request(url, options = {}) {
  const response = await fetch(url, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}

async function loadStatus() {
  const dot = document.querySelector("#connection-dot");
  const label = document.querySelector("#connection-label");
  try {
    const status = await request("/api/status");
    document.querySelector("#model-name").textContent = status.model;
    if (!status.ollama_reachable) throw new Error("Ollama unavailable");
    dot.className = "connection-dot online";
    label.textContent = status.model_available
      ? "Local model ready"
      : "Ollama running · model not installed";
  } catch {
    dot.className = "connection-dot offline";
    label.textContent = "Ollama not reachable";
  }
}

async function loadHistory() {
  try {
    const data = await request("/api/history");
    if (!data.messages.length) return;
    welcomeEl?.remove();
    data.messages.forEach(item => addMessage(item.role, item.content));
  } catch (error) {
    addMessage("error", error.message, true);
  }
}

async function loadMemories() {
  try {
    const data = await request("/api/memories");
    memoryList.replaceChildren();
    document.querySelector("#memory-count").textContent = data.memories.length;
    emptyMemories.hidden = data.memories.length > 0;
    data.memories.forEach(item => {
      const li = document.createElement("li");
      li.className = "memory-item";
      const text = document.createElement("span");
      text.textContent = item.content;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "×";
      remove.setAttribute("aria-label", "Delete memory");
      remove.addEventListener("click", async () => {
        try {
          await request(`/api/memories/${item.id}`, { method: "DELETE" });
          await loadMemories();
        } catch (error) {
          addMessage("error", error.message, true);
        }
      });
      li.append(text, remove);
      memoryList.append(li);
    });
  } catch (error) {
    emptyMemories.textContent = error.message;
  }
}

chatForm.addEventListener("submit", async event => {
  event.preventDefault();
  const message = messageInput.value.trim();
  if (!message || sendButton.disabled) return;
  addMessage("user", message);
  messageInput.value = "";
  sendButton.disabled = true;
  sendButton.textContent = "Thinking…";
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, reasoning: reasoningToggle.checked }),
    });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new Error(data.error || `Request failed (${response.status})`);
    }

    const contentType = response.headers.get("Content-Type") || "";
    if (contentType.includes("application/x-ndjson")) {
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let pending = "";
      let assistantBody = null;
      while (true) {
        const { value, done } = await reader.read();
        pending += decoder.decode(value || new Uint8Array(), { stream: !done });
        const lines = pending.split("\n");
        pending = lines.pop();
        for (const line of lines) {
          if (!line.trim()) continue;
          const event = JSON.parse(line);
          if (event.error) throw new Error(event.error);
          if (event.token) {
            if (!assistantBody) assistantBody = addMessage("assistant", "");
            assistantBody.textContent += event.token;
            assistantBody.parentElement.scrollIntoView({ block: "nearest", behavior: "auto" });
          }
          if (event.done) break;
        }
        if (done) break;
      }
      if (pending.trim()) {
        const event = JSON.parse(pending);
        if (event.error) throw new Error(event.error);
      }
      if (!assistantBody) throw new Error("Lyrious received an empty response.");
    } else {
      const data = await response.json();
      addMessage("assistant", data.reply);
      if (data.saved_memory_id) await loadMemories();
    }
  } catch (error) {
    addMessage("error", error.message, true);
  } finally {
    sendButton.disabled = false;
    sendButton.innerHTML = 'Send <span aria-hidden="true">↗</span>';
    messageInput.focus();
  }
});

document.querySelector("#memory-form").addEventListener("submit", async event => {
  event.preventDefault();
  const input = document.querySelector("#memory-input");
  const content = input.value.trim();
  if (!content) return;
  try {
    await request("/api/memories", {
      method: "POST",
      body: JSON.stringify({ content }),
    });
    input.value = "";
    await loadMemories();
  } catch (error) {
    addMessage("error", error.message, true);
  }
});

document.querySelector("#clear-chat").addEventListener("click", async () => {
  if (!window.confirm("Delete the saved conversation history? This cannot be undone.")) return;
  try {
    await request("/api/history/clear", { method: "POST", body: "{}" });
    messagesEl.replaceChildren();
    messagesEl.append(welcomeEl);
  } catch (error) {
    addMessage("error", error.message, true);
  }
});

messageInput.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

Promise.all([loadStatus(), loadHistory(), loadMemories()]);
