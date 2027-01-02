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
        self, messages: list[dict], options: dict
    ) -> AsyncIterator[tuple[str, list[dict], Optional[str]]]:
        """Yield ``(text, pieces of tool calls, finish_reason)`` for each chunk of the answer."""
        body = {
            **self._options, **_tool_request(options),
            "model": self.model, "messages": messages, "stream": True,
        }
        if options["max_output_tokens"] is not None:
            body["max_tokens"] = options["max_output_tokens"]
        finished = False
        halves: dict[Any, str] = {}  # of characters that the server cut in two, such as emojis

        def whole(text: str, key: Any) -> str:
            text = halves.pop(key, "") + text
            if "\ud800" <= text[-1:] <= "\udbff":
                halves[key] = text[-1]
                text = text[:-1]
            return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")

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
                        delta = choice.get("delta") or {}
                        pieces = _call_pieces(delta.get("tool_calls"))
                        for piece in pieces:
                            piece["arguments"] = whole(piece["arguments"], piece["index"])
                        yield whole(_text(delta.get("content")), "text"), pieces, finish_reason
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


def _call_pieces(calls: Any) -> list[dict]:
    pieces = []
    for position, call in enumerate(calls or []):
        function = call.get("function") or {}
        arguments = function.get("arguments") or ""
        pieces.append({
            "index": position if call.get("index") is None else call["index"],
            "id": str(call.get("id") or ""),
            "name": str(function.get("name") or ""),
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
        })
    return pieces


async def _lines(response: httpx.Response) -> AsyncIterator[bytes]:
    # httpx's own line iterator also splits on characters that JSON strings may contain.
    buffer = b""
    async for data in response.aiter_bytes():
        *lines, buffer = (buffer + data).split(b"\n")
        for line in lines:
            yield line
    yield buffer


async def _nothing() -> AsyncIterator[tuple[str, list[dict], Optional[str]]]:
    return
    yield


@dataclass
class _Message:
    """A message, or the ``call`` of a tool and its ``output``, which refer to each other."""

    id: str
    role: str
    text: Optional[str]  # None until the speech is transcribed; the arguments of a call
    call_id: str = ""
    name: str = ""
    response_id: str = ""  # of a call
    previous_id: Optional[str] = None


def _item(message: _Message, status: str) -> dict:
    item = {"id": message.id, "object": "realtime.item", "status": status}
    if message.role == "call":
        return {
            **item, "type": "function_call",
            "name": message.name, "call_id": message.call_id, "arguments": message.text,
        }
    if message.role == "output":
        return {**item, "type": "function_call_output", "call_id": message.call_id, "output": message.text}
    content_type = "output_text" if message.role == "assistant" else "input_text"
    return {
        **item,
        "type": "message",
        "role": message.role,
        "content": (
            [{"type": content_type, "text": message.text}] if message.text or message.role != "assistant" else []
        ),
    }


def parse_options(options: dict, param: str, current: dict) -> dict:
    """What a session or a response asks for, on top of the ``current`` options."""
    parsed = dict(current)
    if options.get("output_modalities") not in (None, ["text"]):
        raise ClientError(
            'WhisperLiveKit answers in text; set output_modalities to ["text"].',
            param=f"{param}.output_modalities",
        )
    if options.get("instructions") is not None:
        if not isinstance(options["instructions"], str):
            raise ClientError("instructions must be a string.", param=f"{param}.instructions")
        parsed["instructions"] = options["instructions"]
    if "max_output_tokens" in options:
        limit = options["max_output_tokens"]
        if limit in (None, "inf"):
            limit = None
        elif isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ClientError(
                'max_output_tokens must be a positive integer or "inf".',
                param=f"{param}.max_output_tokens",
            )
        parsed["max_output_tokens"] = limit
    if options.get("tools") is not None:
        parsed["tools"] = _parse_tools(options["tools"], f"{param}.tools")
    if options.get("tool_choice") is not None:
        parsed["tool_choice"] = options["tool_choice"]
    choice = parsed["tool_choice"]
    if isinstance(choice, dict):
        known = choice.get("type") == "function" and choice.get("name") in [
            tool["name"] for tool in parsed["tools"]
        ]
    else:
        known = choice in ("auto", "none") or (choice == "required" and parsed["tools"])
    if not known:
        if options.get("tool_choice") is not None:
            raise ClientError(
                "tool_choice must be auto, none, required or one of the function tools.",
                param=f"{param}.tool_choice",
            )
        parsed["tool_choice"] = "auto"  # the choice was made for other tools
    return parsed


def _parse_tools(tools: Any, param: str) -> list[dict]:
    if not isinstance(tools, list):
        raise ClientError("tools must be a list.", param=param)
    parsed = []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ClientError("Only function tools are supported.", param=param)
        name, description, parameters = (tool.get(key) for key in ("name", "description", "parameters"))
        if not (isinstance(name, str) and name):
            raise ClientError("A tool needs a name.", param=param)
        if not isinstance(description, (str, type(None))) or not isinstance(parameters, (dict, type(None))):
            raise ClientError(
                "description must be a string, and parameters a JSON schema object.", param=param
            )
        parsed.append({
            "type": "function",
            "name": name,
            "description": description or "",
            "parameters": parameters or {"type": "object", "properties": {}},
        })
    return parsed


def _tool_request(options: dict) -> dict:
    """The tools of a request, as chat completions spell them."""
    choice = options["tool_choice"]
    if not options["tools"] or choice == "none":
        return {}  # not every server knows "none", and none can call a tool it was not given
    if isinstance(choice, dict):
        choice = {"type": "function", "function": {"name": choice["name"]}}
    tools = [
        {"type": "function", "function": {key: tool[key] for key in ("name", "description", "parameters")}}
        for tool in options["tools"]
    ]
    return {"tools": tools} if choice == "auto" else {"tools": tools, "tool_choice": choice}


def _is_json_object(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except (ValueError, RecursionError):
        return False


class Conversation:
    """The messages of a session, and the answer being generated, if any."""

    def __init__(self, send: Callable[..., Awaitable[None]], config: Any) -> None:
        self._send = send
        self._llm = ChatClient(config)
        self.id = new_id("conv")
        self.model = self._llm.model
        # What the session asks for, unless a response says otherwise.
        self.options: dict = {
            "instructions": config.llm_instructions or DEFAULT_INSTRUCTIONS,
            "max_output_tokens": None,
            "tools": [],
            "tool_choice": "auto",
        }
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
        self._interrupted: Optional[tuple[dict, list[_Message]]] = None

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
        if not isinstance(item, dict):
            raise ClientError("item must be an object.", param="item")
        message = self._parse_item(item)
        known = {other.id for other in self._messages}
        if not isinstance(message.id, str) or message.id in known:
            raise ClientError("id must be a new string.", param="item.id")
        after = event.get("previous_item_id")
        if after is not None and not (isinstance(after, str) and after in known | {"root"}):
            raise ClientError("No item has this id.", code="item_not_found", param="previous_item_id")
        if message.role == "output" and after is not None:
            before = [other for other in self._messages if other.id == after or other.call_id == message.call_id]
            if after == "root" or before[0].id == after != before[-1].id:
                raise ClientError("A result comes after its call.", param="previous_item_id")
        previous = self._add(message, after)
        payload = _item(message, "completed")
        await self._send("conversation.item.added", previous_item_id=previous, item=payload)
        await self._send("conversation.item.done", previous_item_id=previous, item=payload)

    def _parse_item(self, item: dict) -> _Message:
        kind, item_id = item.get("type", "message"), item.get("id") or new_id("item")
        calls = {message.call_id for message in self._messages if message.role == "call"}
        if kind == "function_call_output":
            call_id, output = item.get("call_id"), item.get("output")
            if not isinstance(call_id, str) or call_id not in calls:
                raise ClientError("No tool call has this id.", code="item_not_found", param="item.call_id")
            if not isinstance(output, str):
                raise ClientError("output must be a string.", param="item.output")
            return _Message(item_id, "output", output, call_id)
        if kind == "function_call":
            call_id, name, arguments = item.get("call_id") or new_id("call"), item.get("name"), item.get("arguments")
            if not isinstance(call_id, str) or call_id in calls:
                raise ClientError("call_id must be a new string.", param="item.call_id")
            if not (isinstance(name, str) and name):
                raise ClientError("A tool call needs a name.", param="item.name")
            if not isinstance(arguments, str) or not _is_json_object(arguments):
                raise ClientError("arguments must be a JSON object, as a string.", param="item.arguments")
            return _Message(item_id, "call", arguments, call_id, name)
        if kind != "message":
            raise ClientError(
                "Only message, function_call and function_call_output items can be created.", param="item.type"
            )
        role, content = item.get("role"), item.get("content")
        if role not in ("user", "assistant", "system"):
            raise ClientError("role must be user, assistant or system.", param="item.role")
        expected = "output_text" if role == "assistant" else "input_text"
        if not (isinstance(content, list) and content and all(
            isinstance(part, dict) and part.get("type") == expected and isinstance(part.get("text"), str)
            for part in content
        )):
            raise ClientError(f"content must be a list of {expected} parts.", param="item.content")
        return _Message(item_id, role, "".join(part["text"] for part in content))

    async def _prompt(self, messages: list[_Message], instructions: str) -> list[dict]:
        while any(message.text is None for message in messages):
            self._transcribed.clear()
            await self._transcribed.wait()
        prompt = [{"role": "system", "content": instructions}] if instructions else []
        outputs = {message.call_id: message.text for message in messages if message.role == "output"}
        calls = {message.call_id: message for message in messages if message.role == "call"}
        waiting: set[str] = set()
        late: set[str] = set()  # the calls whose result came after more words
        for message in messages:
            if message.role == "call":
                waiting.add(message.call_id)
            elif message.role == "output":
                waiting.discard(message.call_id)
            elif message.text:
                late |= waiting & outputs.keys()
        results: list[dict] = []  # of the calls that the last message makes
        response_id = ""  # of these calls

        def add_call(call: _Message) -> None:
            nonlocal response_id
            # Some models only know one call at a time: group only those that were made together.
            if not results or call.call_id in late or call.response_id != response_id or not response_id:
                prompt.extend(results)
                results.clear()
                if not prompt or prompt[-1]["role"] != "assistant":
                    prompt.append({"role": "assistant", "content": ""})
                prompt[-1]["tool_calls"] = []
                response_id = call.response_id
            prompt[-1]["tool_calls"].append({
                "id": call.call_id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.text},
            })
            # Every call must be followed by a result, and someone may speak before it is known.
            result = outputs.get(call.call_id, "No result yet.")
            results.append({"role": "tool", "tool_call_id": call.call_id, "content": result})

        for message in messages:
            if message.role == "call":
                # A late result is news for the model: the call moves next to it.
                if message.call_id not in late:
                    add_call(message)
                continue
            if message.role == "output" and message.call_id in late:
                add_call(calls[message.call_id])
                late.discard(message.call_id)
                continue
            if message.role != "output" and not message.text:
                continue
            prompt += results
            results.clear()
            if message.role == "output":
                continue
            if prompt and prompt[-1]["role"] == "tool" and message.role != "assistant":
                # Someone spoke before the answer. Some chat templates require one.
                prompt.append({"role": "assistant", "content": "..."})
            if prompt and prompt[-1]["role"] == message.role:
                # Chat templates often require alternating roles, and a turn that
                # resumes before its answer starts is one message anyway.
                prompt[-1]["content"] += "\n" + message.text
            else:
                prompt.append({"role": message.role, "content": message.text})
        return prompt + results

    # Turns

    async def speech_started(self) -> None:
        if self.interruptible:
            await self.cancel("turn_detected")

    async def noise_ended(self) -> None:
        """What interrupted the answer had no words, as a cough: answer again."""
        if self._interrupted is None or not self.answers_turns or self.active:
            return
        options, written = self._interrupted
        self._interrupted = None
        self._messages = [message for message in self._messages if message not in written]
        for message in written:
            await self._send("conversation.item.deleted", item_id=message.id)
        self._start(options, again=True)

    async def turn_ended(self) -> None:
        self._interrupted = None
        if not self.answers_turns:
            return
        if self.active:
            self._answer_again = True
        else:
            self._start(self.options)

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
        if options.get("conversation") not in (None, "auto") or options.get("input") is not None:
            raise ClientError(
                "Responses always use the session's conversation.", param="response.conversation"
            )
        parsed = {**parse_options(options, "response", self.options), "metadata": options.get("metadata")}
        if self.active:
            raise ClientError(
                "A response is already in progress; cancel it or wait for response.done.",
                code="conversation_already_has_active_response",
            )
        self._start(parsed)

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
        response = {
            "id": response_id,
            "object": "realtime.response",
            "conversation_id": self.id,
            "status": "in_progress",
            "status_details": None,
            "output": [],
            "output_modalities": ["text"],
            "max_output_tokens": options["max_output_tokens"] or "inf",
            "metadata": options.get("metadata"),
            "usage": None,
        }
        messages = list(self._messages)
        written: list[_Message] = []
        status, details = "completed", None
        try:
            await self._send("response.created", response=response)
            prompt = await self._prompt(messages, options["instructions"])
            # Nobody spoke between the two presses of a button: there is nothing to answer,
            # unless the result of a tool came before.
            silent = not again and bool(messages) and messages[-1].role == "user" and not messages[-1].text
            for message in reversed(messages if silent else []):
                if message.role == "output":
                    silent = False
                if message.role != "user" or message.text:
                    break
            async with aclosing(_nothing() if silent else self._llm.stream(prompt, options)) as chunks:
                offered = {tool["function"]["name"] for tool in _tool_request(options).get("tools", [])}
                finish_reason = await self._write(response_id, chunks, messages[-1:], written, offered)
            if finish_reason in ("length", "content_filter"):
                status = "incomplete"
                details = {
                    "type": "incomplete",
                    "reason": "max_output_tokens" if finish_reason == "length" else finish_reason,
                }
            elif not all(_is_json_object(message.text) for message in written if message.role == "call"):
                logger.error("The language model wrote arguments that are not a JSON object")
                raise LLMError("The language model wrote an invalid tool call.")
        except asyncio.CancelledError:
            if self._cancel_reason is None:
                raise  # the session is closing
            status, details = "cancelled", {"type": "cancelled", "reason": self._cancel_reason}
            if self._cancel_reason == "turn_detected":
                self._interrupted = (options, written)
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
        if status != "completed":
            # The client must not run half a call, and no result will come for it.
            self._messages = [m for m in self._messages if m.role != "call" or m not in written]
        item_status = "completed" if status == "completed" else "incomplete"
        for index, message in enumerate(written):
            item = _item(message, item_status)
            response["output"].append(item)
            place = {"response_id": response_id, "item_id": message.id, "output_index": index}
            if message.role == "call":
                if status == "completed":
                    await self._send(
                        "response.function_call_arguments.done",
                        **place, call_id=message.call_id, name=message.name, arguments=message.text,
                    )
            else:
                part = {"type": "text", "text": message.text}
                await self._send("response.output_text.done", **place, content_index=0, text=message.text)
                await self._send("response.content_part.done", **place, content_index=0, part=part)
            await self._send("response.output_item.done", response_id=response_id, output_index=index, item=item)
            await self._send("conversation.item.done", previous_item_id=message.previous_id, item=item)
        response.update(status=status, status_details=details)
        await self._send("response.done", response=response)
        if self._answer_again:
            self._start(self.options)

    async def _write(
        self, response_id: str, chunks: AsyncIterator, last: list[_Message], written: list[_Message],
        offered: set[str],
    ) -> Optional[str]:
        """Send an answer as it comes, collect its items in ``written`` and return why it ended."""
        answer: Optional[_Message] = None
        calls: dict[int, tuple[str, _Message]] = {}  # by index, with the id that the server uses
        ended = None

        async def add(message: _Message) -> None:
            after = (written or last)[-1:]
            message.previous_id = self._add(message, after[0].id if after else None)
            written.append(message)
            item = _item(message, "in_progress")
            await self._send(
                "response.output_item.added", response_id=response_id, output_index=len(written) - 1, item=item
            )
            await self._send("conversation.item.added", previous_item_id=message.previous_id, item=item)

        def place(message: _Message) -> dict:
            index = next(i for i, other in enumerate(written) if other is message)
            return {"response_id": response_id, "item_id": message.id, "output_index": index}

        async for text, pieces, finish_reason in chunks:
            ended = finish_reason or ended
            if text:
                if answer is None:
                    answer = _Message(new_id("item"), "assistant", "")
                    await add(answer)
                    await self._send(
                        "response.content_part.added",
                        **place(answer), content_index=0, part={"type": "text", "text": ""},
                    )
                answer.text += text
                await self._send("response.output_text.delta", **place(answer), content_index=0, delta=text)
            for piece in pieces:
                server_id, call = calls.get(piece["index"], ("", None))
                if piece["id"] and server_id:
                    new = piece["id"] != server_id
                else:  # without ids, nor indexes maybe
                    new = call is None or bool(piece["name"]) and _is_json_object(call.text)
                if new:
                    if piece["name"] not in offered:
                        logger.error("The language model called %r, which is not one of its tools", piece["name"])
                        raise LLMError("The language model wrote an invalid tool call.")
                    used = {message.call_id for message in self._messages}
                    call_id = piece["id"] if piece["id"] and piece["id"] not in used else new_id("call")
                    call = _Message(new_id("item"), "call", "", call_id, piece["name"], response_id)
                    calls[piece["index"]] = (piece["id"], call)
                    await add(call)
                if piece["arguments"]:
                    call.text += piece["arguments"]
                    await self._send(
                        "response.function_call_arguments.delta",
                        **place(call), call_id=call.call_id, delta=piece["arguments"],
                    )
        for message in written:
            if message.role == "call":
                message.text = message.text or "{}"  # a tool without parameters
        return ended
