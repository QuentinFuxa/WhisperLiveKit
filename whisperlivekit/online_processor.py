"""What a streaming backend gives WLK: the contract behind ``online_factory``.

``AudioProcessor`` drives one of these per session. It cuts the audio at pauses,
calls the methods below from a pool of threads, one call at a time per session, and
publishes the tokens they return. Nothing here is checked at run time; subclassing
is not needed. ``tests/test_online_processor.py`` checks every backend against it.

What has broken backends before:

- **Spaces.** A line joins its tokens as they are. Each word carries the space before
  it, the first one after a pause included. Use ``timed_objects.spaced_word``.
- **Threads.** Two calls may come from two threads. MLX refuses the arrays of another
  thread: keep the model and its state on one.
- **Pauses.** They start 100 ms after the last word, often in the middle of a
  sentence. A model that starts over at each one loses its context and its language.
- **Errors.** Raise them. An empty result reads as silence, and the user sees nothing.
"""
from typing import List, Optional, Protocol, Tuple

import numpy as np

from whisperlivekit.timed_objects import ASRToken, Transcript

# Committed tokens, and the time up to which the audio is processed.
Committed = Tuple[List[ASRToken], float]


class OnlineProcessor(Protocol):
    """One session of a streaming backend. Times are seconds since its start."""

    SAMPLING_RATE: int
    asr: object  # ``asr.sep`` joins the words shown but not committed.

    def insert_audio_chunk(self, audio: np.ndarray, audio_stream_end_time: float) -> None:
        """Take float32 mono samples that end at this time. Runs on the event loop:
        store them, and decode in ``process_iter``."""

    def process_iter(self, is_last: bool = False) -> Committed:
        """Decode what was inserted. Tokens returned here are final: the client,
        the translation and the subtitles all build on them."""

    def get_buffer(self) -> Transcript:
        """The text shown after the committed one, which may still change."""

    def start_silence(self) -> Committed:
        """The user stopped speaking. Commit the words that are still held back:
        nothing else is called until the pause ends."""

    def end_silence(self, silence_duration: float, offset: float) -> Optional[List[ASRToken]]:
        """The pause lasted this long; its audio is not sent. Tokens returned here
        are placed before the pause."""

    def new_speaker(self, change_speaker) -> Committed:
        """Another speaker starts. Commit the words of the previous one."""

    def finish(self) -> Committed:
        """The stream is over: commit everything."""

    # Optional, looked up by name.
    #
    # exact_buffer = True
    #     ``get_buffer`` never repeats committed text, and ``finish`` returns all that
    #     is left: what was shown and is not in it was withdrawn. Without it, the
    #     pipeline removes committed text from the start of the buffer, and commits the
    #     last buffer when ``finish`` returns nothing.
    #
    # flush_utterance() -> Committed
    #     The client asks for what was said so far, without a pause.
    #     ``start_silence`` is called when it is missing.
    #
    # flush_turn() -> Committed
    #     The same, when the client says that the speaker has finished: nothing is worth
    #     waiting for. ``flush_utterance`` is called when it is missing.
    #
    # waiting, release() -> Committed
    #     Words held back after a pause has started, and how to commit them if it lasts.
    #     See ``dictation.DictationProcessor``, which wraps a backend.
    #
    # set_vocabulary(phrases) -> None
    #     The phrases to expect from now on. Declare ``takes_vocabulary`` in
    #     ``asr_capabilities`` with it.
