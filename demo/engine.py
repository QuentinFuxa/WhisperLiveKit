"""WhisperLiveKit inside a web page: the package itself, with two things replaced.

A page has no shared library to load with ctypes, so ``BrowserLibrary`` passes the calls of
``asr_tinyasr`` to TinyASR's WebAssembly build. Python has no threads there either, so the
decoder runs where it is called. The rest is the code of the server, and a session answers
with the JSON of its ``/asr`` WebSocket.
"""
import asyncio
import json
import os
from pathlib import Path

from whisperlivekit import asr_tinyasr
from whisperlivekit.audio_processor import AudioProcessor
from whisperlivekit.config import WhisperLiveKitConfig
from whisperlivekit.core import TranscriptionEngine
from whisperlivekit.vocabulary import normalize_vocabulary

MODELS = Path("/models")


class BrowserLibrary:
    """The functions of the TinyASR library that ``asr_tinyasr`` calls, over ``tinyasr.js``."""

    def __init__(self, wasm):
        self._wasm = wasm

    def _checked(self, error, call, *arguments):
        try:
            return call(*arguments)
        except Exception as failure:
            error.value = str(failure).encode()[:len(error) - 1]
            return None

    def tinyasr_load_file(self, model, voice, error, _size):
        return self._checked(error, self._wasm.load, os.fsdecode(model), os.fsdecode(voice))

    def tinyasr_session_new(self, models, language, _clock, _beam, _low_cpu, error, _size):
        return self._checked(error, self._wasm.newSession, models, language.decode())

    def tinyasr_session_push(self, session, address, samples):
        return self._wasm.push(session, address, samples)

    def tinyasr_session_finish(self, session):
        return self._wasm.finish(session)

    def tinyasr_session_set_context(self, session, title, description, caption, score):
        texts = [(text or b"").decode() for text in (title, description, caption)]
        self._wasm.setContext(session, *texts, score)

    def tinyasr_session_free(self, session):
        self._wasm.free(session)


async def _run_here(function, /, *args, **kwargs):
    return function(*args, **kwargs)


def install(wasm):
    asr_tinyasr._load_library = lambda _path: BrowserLibrary(wasm)
    asyncio.to_thread = _run_here
    os.environ.update(WLK_TINYASR_LIB="tinyasr.wasm", WLK_TINYASR_MODELS=str(MODELS))


class Session:
    """One stream through ``AudioProcessor``, as the server runs it for a WebSocket.

    Without ``guided``, the phrases do not reach the decoder. They are only looked up in what
    it wrote, to count them the same way on both sides of the page.
    """

    def __init__(self, language, guided, decoded, send):
        engine = TranscriptionEngine(config=WhisperLiveKitConfig(
            backend="tinyasr", lan=language, pcm_input=True,
            # TinyASR has its own voice detection, and the other one needs ONNX Runtime.
            vac=False))
        # The words come with their times, to compare the two sides of the page.
        self._processor = AudioProcessor(transcription_engine=engine, language=language, words=True)
        self._guided, self._decoded, self._send = guided, decoded, send
        self._results = None

    async def start(self):
        self._results = asyncio.ensure_future(self._forward(await self._processor.create_tasks()))

    async def _forward(self, results):
        async for front_data in results:
            self._send(json.dumps(front_data.to_dict()))

    def set_vocabulary(self, phrases):
        phrases = json.loads(phrases)
        if self._guided:
            self._processor.set_vocabulary(phrases)
        else:
            kept, ids, _ = normalize_vocabulary(phrases)
            self._processor._mentions.set_phrases(kept, ids)

    async def push(self, pcm):
        """Return once the audio is decoded: a slow device then falls behind without skipping steps."""
        await self._processor.process_audio(pcm.to_bytes())
        while self._decoded.samples < self._processor.total_pcm_samples:
            if self._processor.processing_error:
                raise RuntimeError(self._processor.processing_error)
            await asyncio.sleep(0)

    async def finish(self):
        await self._processor.process_audio(b"")
        await self._results
        await self._processor.cleanup()

    async def cancel(self):
        await self._processor.cleanup()
        self._results.cancel()
