"""Text answers from a language model for ``/v1/realtime`` conversations.

The model sits behind any OpenAI-compatible ``/chat/completions`` endpoint
(Ollama, vLLM, llama.cpp, a hosted API). ``Conversation`` keeps the messages of
one session, asks for one answer at a time and streams it as the ``response.*``
events of the Realtime API. Cancelling an answer closes the HTTP request, which
is how these servers learn to stop generating.
"""

import asyncio
import json
import logging
import os
import re
import uuid
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, AsyncIterator, Awaitable, Callable, Optional
from urllib.parse import urlsplit

import httpx

from whisperlivekit.config import parse_cors_origins

logger = logging.getLogger(__name__)

_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})
DEFAULT_INSTRUCTIONS = (
    "You are a helpful assistant in a spoken conversation. Always reply in the language of the "
    "user's last message, in one to three short sentences of plain text. The user's words come "
    "from speech recognition: ignore its mistakes and never comment on them."
)
# Loading a local model before its first token can take minutes.
_TIMEOUT = httpx.Timeout(10.0, read=300.0)
_MAX_MESSAGES = 200
CLIENT_EVENTS = frozenset({"response.create", "response.cancel", "conversation.item.create"})


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def has_words(transcript: str) -> bool:
    """Whether someone said something, and not only ``[coughs]`` as Whisper writes it."""
    said = re.sub(r"[\[(][^\])]*(?:[\])]|$)", "", transcript)
    said = re.sub(r"^[^\])]*[\])]", "", said)  # the start of the note was not decoded
    return any(character.isalnum() for character in said)


class ClientError(Exception):
    def __init__(self, message: str, *, code: str = "invalid_value", param: Optional[str] = None):
        super().__init__(message)
        self.code = code
        self.param = param


class LLMError(Exception):
    """A failure to report to the client. Details of the LLM server stay in the log."""


def origin_allowed(websocket: Any, config: Any) -> bool:
    """Whether the page that opened this WebSocket may use the language model.

    Browsers let any site open a WebSocket to localhost and do not apply CORS to
    it, so a page the user merely visits could otherwise spend their LLM quota.
    """
    origin = websocket.headers.get("origin")
    if not origin:
        return True  # not a browser
    if config.api_token or os.environ.get("WLK_API_TOKEN"):
        return True  # only a page that was given the token gets here
    allowed = parse_cors_origins(config.cors_origins)
    if "*" in allowed or origin in allowed:
        return True
    page = urlsplit(origin)
    if page.netloc != websocket.headers.get("host"):
        return False
    # A site can make its own name point to this machine, and then looks like our page.
    client = getattr(websocket, "client", None)
    return client is None or client.host not in _LOOPBACK or page.hostname in _LOOPBACK


class ChatClient:
    """Streams chat completions from the configured server."""

    def __init__(self, config: Any) -> None:
        self.model = config.llm_model
        self._options = config.llm_options or {}
        url = httpx.URL(config.llm_url)
        # Some servers need a query, such as ?api-version=...
        self._url = url.copy_with(path=url.path.rstrip("/") + "/chat/completions")
        self._api_key = (config.llm_api_key or os.environ.get("WLK_LLM_API_KEY") or "").strip()
        self._http: Optional[httpx.AsyncClient] = None

    def _connect(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(
                timeout=_TIMEOUT,
                headers={"Authorization": f"Bearer {self._api_key}".encode()} if self._api_key else {},
                # HTTP_PROXY would send what is said to a local model through the proxy.
                trust_env=self._url.host not in _LOOPBACK,
            )
        return self._http

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()

    async def stream(
        self, messages: list[dict], max_tokens: Optional[int]
    ) -> AsyncIterator[tuple[str, Optional[str]]]:
        """Yield ``(text, finish_reason)`` for each chunk of the answer."""
        body = {**self._options, "model": self.model, "messages": messages, "stream": True}
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        finished = False
        half = ""  # of a character that the server cut in two, such as an emoji
        try:
            async with self._connect().stream("POST", self._url, json=body) as response:
                if response.status_code != 200:
                    detail = (await response.aread()).decode(errors="replace")[:2000]
                    logger.error("The LLM server answered HTTP %d: %s", response.status_code, detail)
                    raise LLMError(f"The language model server answered HTTP {response.status_code}.")
                async for line in _lines(response):
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        return
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        logger.error("The LLM server failed while answering: %s", chunk["error"])
                        raise LLMError("The language model failed while answering.")
                    for choice in (chunk.get("choices") or [])[:1]:
                        finish_reason = choice.get("finish_reason")
                        finished = finished or finish_reason is not None
                        text = half + _text((choice.get("delta") or {}).get("content"))
                        half = text[-1:] if "\ud800" <= text[-1:] <= "\udbff" else ""
                        text = text[: len(text) - len(half)]
                        yield text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace"), finish_reason
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            logger.error("The LLM server cannot be reached: %r", exc)
            raise LLMError("The language model server cannot be reached.") from exc
        except (ValueError, AttributeError, KeyError, TypeError) as exc:
            logger.error("The LLM server sent something else than a chat completion stream: %r", exc)
            raise LLMError("The language model server sent an invalid answer.") from exc
        if not finished:
            logger.error("The LLM server closed the stream before the end of the answer")
            raise LLMError("The language model stopped before the end of its answer.")


def _text(content: Any) -> str:
    """The text of a delta. Some servers send a list of parts, with the thinking apart."""
    if isinstance(content, list):
        return "".join(part["text"] for part in content if part.get("type") == "text")
    if content is not None and not isinstance(content, str):
        raise TypeError(f"content is a {type(content).__name__}")
    return content or ""


async def _lines(response: httpx.Response) -> AsyncIterator[bytes]:
    # httpx's own line iterator also splits on characters that JSON strings may contain.
    buffer = b""
    async for data in response.aiter_bytes():
        *lines, buffer = (buffer + data).split(b"\n")
        for line in lines:
            yield line
    yield buffer


async def _nothing() -> AsyncIterator[tuple[str, Optional[str]]]:
    return
    yield


@dataclass
class _Message:
    id: str
    role: str
    text: Optional[str]  # None until the speech is transcribed


def _item(message_id: str, role: str, text: str, status: str) -> dict:
    content_type = "output_text" if role == "assistant" else "input_text"
    return {
        "id": message_id,
        "object": "realtime.item",
        "type": "message",
        "status": status,
        "role": role,
        "content": [{"type": content_type, "text": text}] if text or role != "assistant" else [],
    }


def check_text_only(options: dict, param: str) -> None:
    """Refuse what would otherwise be silently missing from the answers."""
    if options.get("output_modalities") not in (None, ["text"]):
        raise ClientError(
            'WhisperLiveKit answers in text; set output_modalities to ["text"].',
            param=f"{param}.output_modalities",
        )
    if options.get("tools"):
        raise ClientError("Tools are not supported.", param=f"{param}.tools")


def parse_instructions(value: Any, param: str) -> str:
    if not isinstance(value, str):
        raise ClientError("instructions must be a string.", param=f"{param}.instructions")
    return value


def parse_max_output_tokens(value: Any, param: str) -> Optional[int]:
    if value is None or value == "inf":
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ClientError(
            'max_output_tokens must be a positive integer or "inf".',
            param=f"{param}.max_output_tokens",
        )
    return value


class Conversation:
    """The messages of a session, and the answer being generated, if any."""

    def __init__(self, send: Callable[..., Awaitable[None]], config: Any) -> None:
        self._send = send
        self._llm = ChatClient(config)
        self.id = new_id("conv")
        self.model = self._llm.model
        self.instructions = config.llm_instructions or DEFAULT_INSTRUCTIONS
        self.max_output_tokens: Optional[int] = None
        # Turn detection settings: answer at the end of a turn, stop when a turn starts.
        self.answers_turns = True
        self.interruptible = True
        self._messages: list[_Message] = []
        self._transcribed = asyncio.Event()
        self._task: Optional[asyncio.Task] = None
        self._response_id: Optional[str] = None
        self._cancel_reason: Optional[str] = None
        self._answering = False  # the task has started and can be told to stop
        self._closing_response = False
        self._answer_again = False
        # What speech interrupted: the request, and what was already written.
        self._interrupted: Optional[tuple[dict, Optional[_Message]]] = None

    @property
    def active(self) -> bool:
        return self._task is not None and not self._task.done()

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        await self._llm.close()

    # Messages

    def _add(self, message: _Message, after: Optional[str] = None) -> Optional[str]:
        """Insert a message, at the end by default, and return the id of the previous one.

        ``root`` stands for the start of the conversation, as in the Realtime API.
        """
        index = len(self._messages)
        if after == "root":
            index = 0
        elif after is not None:
            index = next((i + 1 for i, other in enumerate(self._messages) if other.id == after), index)
        self._messages.insert(index, message)
        previous = self._messages[index - 1].id if index else None
        del self._messages[:-_MAX_MESSAGES]
        return previous

    def add_speech(self, item_id: str) -> Optional[str]:
        """Take the place of a spoken message whose transcript is still to come."""
        return self._add(_Message(item_id, "user", None))

    async def transcribed(self, item_id: str, transcript: str) -> None:
        said = has_words(transcript)
        for message in self._messages:
            if message.id == item_id:
                message.text = transcript if said else ""
        self._transcribed.set()
        if said:
            self._interrupted = None
        else:
            await self.noise_ended()

    async def create_item(self, event: dict) -> None:
        item = event.get("item")
        if not isinstance(item, dict) or item.get("type", "message") != "message":
            raise ClientError("Only message items can be created.", param="item.type")
        role, content = item.get("role"), item.get("content")
        if role not in ("user", "assistant", "system"):
            raise ClientError("role must be user, assistant or system.", param="item.role")
        expected = "output_text" if role == "assistant" else "input_text"
        if not (isinstance(content, list) and content and all(
            isinstance(part, dict) and part.get("type") == expected and isinstance(part.get("text"), str)
            for part in content
        )):
            raise ClientError(f"content must be a list of {expected} parts.", param="item.content")
        item_id = item.get("id") or new_id("item")
        known = {message.id for message in self._messages}
        if not isinstance(item_id, str) or item_id in known:
            raise ClientError("id must be a new string.", param="item.id")
        after = event.get("previous_item_id")
        if after is not None and not (isinstance(after, str) and after in known | {"root"}):
            raise ClientError("No item has this id.", code="item_not_found", param="previous_item_id")
        text = "".join(part["text"] for part in content)
        previous = self._add(_Message(item_id, role, text), after)
        payload = _item(item_id, role, text, "completed")
        await self._send("conversation.item.added", previous_item_id=previous, item=payload)
        await self._send("conversation.item.done", previous_item_id=previous, item=payload)

    async def _prompt(self, messages: list[_Message], instructions: str) -> list[dict]:
        while any(message.text is None for message in messages):
            self._transcribed.clear()
            await self._transcribed.wait()
        prompt = [{"role": "system", "content": instructions}] if instructions else []
        for message in messages:
            if not message.text:
                continue
            if prompt and prompt[-1]["role"] == message.role:
                # Chat templates often require alternating roles, and a turn that
                # resumes before its answer starts is one message anyway.
                prompt[-1]["content"] += "\n" + message.text
            else:
                prompt.append({"role": message.role, "content": message.text})
        return prompt

    # Turns

    async def speech_started(self) -> None:
        if self.interruptible:
            await self.cancel("turn_detected")

    async def noise_ended(self) -> None:
        """What interrupted the answer had no words, as a cough: answer again."""
        if self._interrupted is None or not self.answers_turns or self.active:
            return
        options, answer = self._interrupted
        self._interrupted = None
        if answer is not None:
            self._messages = [message for message in self._messages if message is not answer]
            await self._send("conversation.item.deleted", item_id=answer.id)
        self._start(options, again=True)

    async def turn_ended(self) -> None:
        self._interrupted = None
        if not self.answers_turns:
            return
        if self.active:
            self._answer_again = True
        else:
            self._start({})

    # Responses

    async def handle(self, event: dict) -> None:
        kind = event["type"]
        if kind == "conversation.item.create":
            await self.create_item(event)
        elif kind == "response.cancel":
            wanted = event.get("response_id")
            if wanted not in (None, self._response_id) or not await self.cancel("client_cancelled"):
                raise ClientError("No such response is in progress.", code="response_cancel_not_active")
        else:
            await self.create_response(event.get("response"))

    async def create_response(self, options: Any) -> None:
        options = {} if options is None else options
        if not isinstance(options, dict):
            raise ClientError("response must be an object.", param="response")
        check_text_only(options, "response")
        if options.get("conversation") not in (None, "auto") or options.get("input") is not None:
            raise ClientError(
                "Responses always use the session's conversation.", param="response.conversation"
            )
        if options.get("instructions") is not None:
            parse_instructions(options["instructions"], "response")
        parse_max_output_tokens(options.get("max_output_tokens"), "response")
        if self.active:
            raise ClientError(
                "A response is already in progress; cancel it or wait for response.done.",
                code="conversation_already_has_active_response",
            )
        self._start(options)

    def _start(self, options: dict, *, again: bool = False) -> None:
        self._response_id = new_id("resp")
        self._cancel_reason = None
        self._answering = False
        self._closing_response = False
        self._answer_again = False
        self._interrupted = None
        self._task = asyncio.create_task(self._answer(self._response_id, options, again))

    async def cancel(self, reason: str) -> bool:
        """Stop the current answer and wait until the client has been told."""
        if not self.active:
            return False
        if reason == "turn_detected":
            self._answer_again = False
        while not self._answering:
            # A task cancelled before its first step would never report the response.
            await asyncio.sleep(0)
        task = self._task
        if self._cancel_reason is None and not self._closing_response:
            self._cancel_reason = reason
            task.cancel()
        await asyncio.wait({task})
        return True

    async def _answer(self, response_id: str, options: dict, again: bool) -> None:
        self._answering = True
        instructions = self.instructions if options.get("instructions") is None else options["instructions"]
        max_tokens = parse_max_output_tokens(
            options.get("max_output_tokens", self.max_output_tokens), "response"
        )
        response = {
            "id": response_id,
            "object": "realtime.response",
            "conversation_id": self.id,
            "status": "in_progress",
            "status_details": None,
            "output": [],
            "output_modalities": ["text"],
            "max_output_tokens": max_tokens or "inf",
            "metadata": options.get("metadata"),
            "usage": None,
        }
        messages = list(self._messages)
        answer: Optional[_Message] = None
        previous: Optional[str] = None
        status, details = "completed", None
        part = {"response_id": response_id, "output_index": 0, "content_index": 0}
        try:
            await self._send("response.created", response=response)
            prompt = await self._prompt(messages, instructions)
            # Nobody spoke between the two presses of a button: there is nothing to answer.
            silent = not again and bool(messages) and messages[-1].role == "user" and not messages[-1].text
            async with aclosing(_nothing() if silent else self._llm.stream(prompt, max_tokens)) as chunks:
                async for text, finish_reason in chunks:
                    if finish_reason in ("length", "content_filter"):
                        status = "incomplete"
                        details = {
                            "type": "incomplete",
                            "reason": "max_output_tokens" if finish_reason == "length" else finish_reason,
                        }
                    if not text:
                        continue
                    if answer is None:
                        answer = _Message(new_id("item"), "assistant", "")
                        part["item_id"] = answer.id
                        previous = self._add(answer, messages[-1].id if messages else None)
                        item = _item(answer.id, "assistant", "", "in_progress")
                        await self._send(
                            "response.output_item.added", response_id=response_id, output_index=0, item=item
                        )
                        await self._send("conversation.item.added", previous_item_id=previous, item=item)
                        await self._send("response.content_part.added", **part, part={"type": "text", "text": ""})
                    answer.text += text
                    await self._send("response.output_text.delta", **part, delta=text)
        except asyncio.CancelledError:
            if self._cancel_reason is None:
                raise  # the session is closing
            status, details = "cancelled", {"type": "cancelled", "reason": self._cancel_reason}
            if self._cancel_reason == "turn_detected":
                self._interrupted = (options, answer)
        except LLMError as exc:
            status = "failed"
            details = {
                "type": "failed",
                "error": {"type": "server_error", "code": "llm_error", "message": str(exc)},
            }
        except Exception:
            logger.exception("An answer stopped on an unexpected error")
            status = "failed"
            details = {
                "type": "failed",
                "error": {"type": "server_error", "code": "server_error", "message": "Internal error."},
            }
        self._closing_response = True
        if answer is not None:
            item = _item(
                answer.id, "assistant", answer.text, "completed" if status == "completed" else "incomplete"
            )
            response["output"] = [item]
            await self._send("response.output_text.done", **part, text=answer.text)
            await self._send("response.content_part.done", **part, part={"type": "text", "text": answer.text})
            await self._send("response.output_item.done", response_id=response_id, output_index=0, item=item)
            await self._send("conversation.item.done", previous_item_id=previous, item=item)
        response.update(status=status, status_details=details)
        await self._send("response.done", response=response)
        if self._answer_again:
            self._start({})
