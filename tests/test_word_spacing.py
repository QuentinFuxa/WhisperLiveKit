"""The words of two decodes in one line: none may be glued to the one before.

A line joins its tokens as they are. A backend that starts over after a pause or a
trim writes a first word again, in the middle of the line.
"""
import importlib.util
import threading
from types import SimpleNamespace

import pytest

from whisperlivekit.core import _ASRTokenNormalizer
from whisperlivekit.timed_objects import ASRToken, Segment, spaced_word


def _line(tokens):
    return Segment.from_tokens(tokens).text.strip()


@pytest.mark.parametrize("word, spaced", [
    ("How", " How"), (" How", " How"), ("你好", "你好"), (".", "."), ("", ""), ("l'eau", " l'eau"),
])
def test_a_word_carries_the_space_of_its_script(word, spaced):
    assert spaced_word(word) == spaced


def test_qwen_words_stay_apart_after_a_reset():
    decodes = iter([["Hello", " world."], ["How", " are", " you"], ["你", "好"], ["Bye"]])

    class Processor:  # The package writes the first word of each decode bare.
        def start_silence(self):
            return [SimpleNamespace(start=0, end=1, text=text) for text in next(decodes)], 1.0

    processor = _ASRTokenNormalizer(Processor())
    tokens = [token for _ in range(4) for token in processor.start_silence()[0]]
    assert _line(tokens) == "Hello world. How are you你好 Bye"


needs_voxtral = pytest.mark.skipif(
    importlib.util.find_spec("mlx") is None or importlib.util.find_spec("mistral_common") is None,
    reason="needs the voxtral-mlx extra")


@needs_voxtral
def test_voxtral_mlx_words_stay_apart_after_a_pause():
    from whisperlivekit.voxtral_mlx_asr import VoxtralMLXOnlineProcessor

    online = object.__new__(VoxtralMLXOnlineProcessor)
    online._word_time_range = lambda index, total: (index, index + 1)
    tokens = []
    for text in ("Hello world.", "How are you"):
        online._full_text, online._n_committed_words = text, 0
        tokens += online._extract_committed_words()
        tokens += online._flush_all_words()
    assert all(isinstance(token, ASRToken) for token in tokens)
    assert _line(tokens) == "Hello world. How are you"


@needs_voxtral
def test_voxtral_mlx_sessions_share_one_model_thread():
    # MLX refuses the arrays of another thread, and two sessions are served by two.
    from whisperlivekit.voxtral_mlx_asr import VoxtralMLXOnlineProcessor

    online, threads = object.__new__(VoxtralMLXOnlineProcessor), set()
    online.end = 0.0
    online._step = lambda is_last: (threads.add(threading.get_ident()) or [], 0.0)
    online._flush_and_reset = online._finish = lambda: threads.add(threading.get_ident()) or []
    for call in (online.process_iter, online.start_silence, online.finish):
        caller = threading.Thread(target=call)
        caller.start()
        caller.join()
    assert len(threads) == 1

    def fail(is_last):
        raise RuntimeError("no stream")

    online._step = fail
    with pytest.raises(RuntimeError, match="no stream"):  # Not an empty transcript.
        online.process_iter()
