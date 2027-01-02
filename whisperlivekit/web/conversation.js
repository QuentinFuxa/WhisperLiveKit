// The conversation view: what you say and what the language model answers, over
// /v1/realtime. The recording itself stays in live_transcription.js, which talks to
// RealtimeSocket as if it were the WebSocket of /asr.

const conversationDiv = document.getElementById("conversation");
const messagesDiv = document.getElementById("messages");
const introText = document.querySelector(".conversation-intro");
const conversationScroller = document.querySelector(".transcript-container");

const CHUNK_BYTES = 2400; // 50 ms of 24 kHz PCM

let messages = []; // {id, role, text, element}, sent again when a new session starts

function messageFor(id, role) {
  let message = messages.find((item) => item.id === id);
  if (!message) {
    const element = document.createElement("div");
    element.className = `message ${role}`;
    const text = document.createElement("span");
    text.className = "message-text";
    const note = document.createElement("span");
    note.className = "message-note";
    element.append(text, note);
    messagesDiv.append(element);
    message = { id, role, text: "", element };
    messages.push(message);
    introText.hidden = true;
    newConversationButton.hidden = false;
  }
  return message;
}

function showMessage(message, text, note = "") {
  // Follow the answer only if the reader has not scrolled up.
  const { scrollHeight, scrollTop, clientHeight } = conversationScroller;
  const atEnd = scrollHeight - scrollTop - clientHeight < 80;
  message.text = text;
  message.element.querySelector(".message-text").textContent = text;
  message.element.querySelector(".message-note").textContent = note;
  if (atEnd) conversationScroller.scrollTop = conversationScroller.scrollHeight;
}

function dropMessage(message) {
  message.element.remove();
  messages = messages.filter((item) => item !== message);
}

function realtimeUrl() {
  const url = new URL(websocketUrl);
  url.pathname = url.pathname.replace(/\/asr\/?$/, "/v1/realtime");
  const token = url.searchParams.get("token");
  url.search = token ? `?token=${encodeURIComponent(token)}` : "";
  return url;
}

function toBase64(buffers) {
  let binary = "";
  for (const buffer of buffers) {
    for (const byte of new Uint8Array(buffer)) binary += String.fromCharCode(byte);
  }
  return btoa(binary);
}

class RealtimeSocket {
  constructor() {
    this.configured = false;
    this.audio = []; // blocks of the recorder, a few milliseconds each
    this.audioBytes = 0;
    this.pausedItem = null; // the last turn that the server ended by itself
    this.stopping = false; // the user stopped: finish the last turn, then close
    this.lastTurnPending = false; // its transcript is still to come
    this.interrupted = false; // the server answers again if it was only a noise
    this.responding = null; // the placeholder or message of the current answer
    this.socket = new WebSocket(realtimeUrl());
    this.socket.onmessage = (event) => this.receive(JSON.parse(event.data));
    this.socket.onerror = () => this.onerror?.();
    this.socket.onclose = () => {
      if (this.responding) this.endResponse("Connection lost");
      if (!this.configured) this.onerror?.();
      this.onclose?.();
    };
  }

  get readyState() {
    return this.configured ? this.socket.readyState : WebSocket.CONNECTING;
  }

  close() {
    this.socket.close();
  }

  emit(event) {
    this.socket.send(JSON.stringify(event));
  }

  // Audio, or an empty blob at the end of the recording.
  send(data) {
    if (data instanceof ArrayBuffer) {
      this.audio.push(data);
      this.audioBytes += data.byteLength;
      if (this.audioBytes >= CHUNK_BYTES) this.sendAudio();
    } else {
      if (this.audioBytes) this.sendAudio();
      this.stopping = true;
      this.lastTurnPending = true;
      this.emit({ type: "input_audio_buffer.commit", event_id: "stop" });
    }
  }

  sendAudio() {
    this.emit({ type: "input_audio_buffer.append", audio: toBase64(this.audio) });
    this.audio = [];
    this.audioBytes = 0;
  }

  tell(message) {
    this.onmessage?.({ data: JSON.stringify(message) });
  }

  finishIfDone() {
    if (this.stopping && !this.lastTurnPending && !this.responding) {
      this.stopping = false;
      this.tell({ type: "ready_to_stop" });
    }
  }

  endResponse(note) {
    const message = this.responding;
    this.responding = null;
    if (message.text || note !== "Interrupted") showMessage(message, message.text, note);
    else dropMessage(message);
  }

  receive(event) {
    switch (event.type) {
      case "session.created":
        this.emit({
          type: "session.update",
          session: {
            type: "realtime",
            output_modalities: ["text"],
            audio: {
              input: {
                turn_detection: { type: "semantic_vad" },
                transcription: { language: new URL(websocketUrl).searchParams.get("language") },
              },
            },
          },
        });
        break;

      case "session.updated":
        for (const { role, text } of messages.filter((message) => message.text)) {
          const type = role === "assistant" ? "output_text" : "input_text";
          this.emit({
            type: "conversation.item.create",
            item: { type: "message", role, content: [{ type, text }] },
          });
        }
        this.configured = true;
        this.tell({ type: "config", useAudioWorklet: true });
        this.onopen?.();
        break;

      case "input_audio_buffer.speech_stopped":
        this.pausedItem = event.item_id;
        break;

      case "conversation.item.input_audio_transcription.delta": {
        const message = messageFor(event.item_id, "user");
        showMessage(message, message.text + event.delta);
        break;
      }

      case "conversation.item.input_audio_transcription.completed":
        if (event.transcript) showMessage(messageFor(event.item_id, "user"), event.transcript);
        if (this.lastTurnPending && event.item_id !== this.pausedItem) {
          this.lastTurnPending = false;
          // The server answers by itself when it hears a pause, not when the recording stops.
          if (event.transcript) this.emit({ type: "response.create", event_id: "stop" });
          else if (!this.interrupted) this.finishIfDone();
        }
        break;

      case "response.created":
        this.interrupted = false;
        this.responding = messageFor(event.response.id, "assistant");
        showMessage(this.responding, "", "Thinking…");
        break;

      case "response.output_text.delta":
        if (this.responding) showMessage(this.responding, this.responding.text + event.delta);
        break;

      case "response.done": {
        const { status, status_details: details } = event.response;
        this.interrupted = details?.reason === "turn_detected";
        if (this.responding) {
          this.responding.itemId = event.response.output[0]?.id;
          this.endResponse({
            cancelled: "Interrupted",
            failed: `${details?.error?.message} See the server's log.`,
            incomplete: "Cut short",
          }[status] ?? "");
        }
        this.finishIfDone();
        break;
      }

      case "conversation.item.deleted": {
        // A noise interrupted this answer: the server writes it again.
        const message = messages.find((item) => item.itemId === event.item_id);
        if (message) dropMessage(message);
        break;
      }

      case "error":
        if (event.error.event_id === "stop") {
          // Nothing was said since the last turn, or it is being answered already.
          this.lastTurnPending = false;
          this.finishIfDone();
          break;
        }
        console.error("The realtime session reported an error:", event.error);
        statusText.textContent = event.error.message;
        if (!this.configured) {
          this.refusal = event.error.message;
          this.socket.close();
        }
        break;
    }
  }
}

function showMode(mode) {
  const conversation = mode === "conversation";
  if (isRecording) stopRecording();
  conversationDiv.hidden = !conversation;
  linesTranscriptDiv.hidden = conversation;
  openSocket = conversation ? () => new RealtimeSocket() : () => new WebSocket(websocketUrl);
  captureSampleRate = conversation ? 24000 : 16000;
  startHint = conversation ? "Click to start talking" : "Click to start transcription";
  localStorage.setItem("pageMode", mode);
}

newConversationButton.addEventListener("click", async () => {
  // The server keeps the messages of a session, so a new conversation needs a new one.
  if (isRecording) await stopRecording();
  websocket?.close();
  messages = [];
  messagesDiv.replaceChildren();
  introText.hidden = false;
  newConversationButton.hidden = true;
});

const savedMode = localStorage.getItem("pageMode") === "transcript" ? "transcript" : "conversation";
for (const radio of modeInputs) {
  radio.checked = radio.value === savedMode;
  radio.addEventListener("change", () => radio.checked && showMode(radio.value));
}
showMode(savedMode);
