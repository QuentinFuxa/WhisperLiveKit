#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "pipecat-ai[deepgram,silero]==1.19.0",
#   "deepgram-sdk==7.21.0",
#   "livekit-agents==1.9.8",
#   "livekit-plugins-deepgram==1.9.8",
#   "numpy",
#   "soundfile",
# ]
# ///
"""Run the stock Deepgram clients of Pipecat and LiveKit Agents against WLK.

Both frameworks ship a Deepgram speech-to-text plugin that accepts a custom
base URL. This script points the unmodified plugins at a running
WhisperLiveKit server and plays a clip as several user turns separated by
silence, on one connection per framework:

- Pipecat: ``VADProcessor`` (Silero) in front of ``DeepgramSTTService``. The
  service sends ``Finalize`` at every end of speech and expects a final result
  marked ``from_finalize``.
- LiveKit Agents: ``deepgram.STT().stream()`` with the plugin defaults
  (``language="en-US"``, ``endpointing=25``, ``vad_events=true``), flushed after
  every turn.

With ``--flux``, the plugins are those of Deepgram Flux (``DeepgramFluxSTTService``
and ``deepgram.STTv2``), pointed at ``/v2/listen``: the server closes the turns.

A framework passes when every turn produced final text, every turn was closed
(a finalized transcript for Pipecat, an end of speech for LiveKit), and the
client logged no warning or error, which is how both report a reconnection.
LiveKit must also have opened a single WebSocket. Exits non-zero otherwise.

The frameworks are not WhisperLiveKit dependencies: their requirements conflict
with the project lock, so they are declared inline and resolved by uv in a
separate environment.

Usage
-----
    wlk --model tiny --language en --port 8000 &

    uv run --script scripts/smoke_voice_agents.py \\
        --url ws://127.0.0.1:8000 --audio path/to/16khz_mono.wav

The server needs its VAC enabled (the default) and no ``--diarization``. The
pinned versions are the ones this script was last checked against; bump them
together when re-checking.
"""

import argparse
import asyncio
import logging
import sys

import numpy as np

SAMPLE_RATE = 16000
CHUNK_SAMPLES = SAMPLE_RATE // 50  # 20 ms, the frame size both frameworks use
FLUX_THRESHOLDS = {"eager_eot_threshold": 0.5, "eot_threshold": 0.85}


def load_turns(path: str, turns: int, pause_s: float) -> list[bytes]:
    """Return 20 ms PCM chunks: the clip played ``turns`` times, each followed by silence."""
    import soundfile as sf

    audio, rate = sf.read(path, dtype="int16")
    if audio.ndim != 1 or rate != SAMPLE_RATE:
        raise SystemExit(f"{path}: expected 16 kHz mono audio, got {rate} Hz, shape {audio.shape}")
    pause = np.zeros(int(pause_s * SAMPLE_RATE), dtype=np.int16)
    pcm = np.concatenate([part for _ in range(turns) for part in (audio, pause)])
    pcm = pcm[: len(pcm) // CHUNK_SAMPLES * CHUNK_SAMPLES]
    return [
        pcm[start:start + CHUNK_SAMPLES].tobytes()
        for start in range(0, len(pcm), CHUNK_SAMPLES)
    ]


class Problems(logging.Handler):
    """Collect warnings and errors logged by a framework during a run."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(f"{record.levelname} {record.name}: {record.getMessage()}")


def report(name: str, turns: int, finals: list[str], closed: int, problems: list[str],
           connections: int | None = None) -> bool:
    spoken = [text for text in finals if text.strip()]
    ok = (
        len(spoken) >= turns
        and closed >= turns
        and connections in (None, 1)
        and not problems
    )
    print(f"\n[{name}] {'PASS' if ok else 'FAIL'}")
    if connections is not None:
        print(f"  connections: {connections}")
    print(f"  final transcripts: {len(spoken)}")
    print(f"  closed turns: {closed} of {turns}")
    print(f"  text: {' '.join(spoken)}")
    for message in problems:
        print(f"  problem: {message}")
    return ok


async def run_pipecat(url: str, chunks: list[bytes], turns: int, flux: bool) -> bool:
    from loguru import logger as pipecat_logger
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.frames.frames import (
        EndFrame,
        ErrorFrame,
        InputAudioRawFrame,
        ProposedUserStoppedSpeakingFrame,
        TranscriptionFinalizedFrame,
        TranscriptionFrame,
    )
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker
    from pipecat.processors.audio.vad_processor import VADProcessor
    from pipecat.processors.frame_processor import FrameProcessor
    from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
    from pipecat.services.deepgram.stt import DeepgramSTTService
    from pipecat.workers.runner import WorkerRunner

    finals: list[str] = []
    problems: list[str] = []
    closed = 0

    class Collector(FrameProcessor):
        async def process_frame(self, frame, direction):
            nonlocal closed
            await super().process_frame(frame, direction)
            if isinstance(frame, TranscriptionFrame):
                finals.append(frame.text)
                if frame.finalized and not flux:
                    closed += 1
            elif isinstance(frame, ProposedUserStoppedSpeakingFrame):
                closed += 1
            elif isinstance(frame, TranscriptionFinalizedFrame):
                closed += 1
            elif isinstance(frame, ErrorFrame):
                problems.append(f"ErrorFrame: {frame.error}")
            await self.push_frame(frame, direction)

    pipecat_logger.remove()
    sink = pipecat_logger.add(
        lambda message: problems.append(message.strip()),
        level="WARNING",
        format="{level} {name}: {message}",
    )
    if flux:
        services = [DeepgramFluxSTTService(
            api_key="unused",
            url=f"{url}/v2/listen",
            sample_rate=SAMPLE_RATE,
            enable_eager_end_of_turn=True,
            settings=DeepgramFluxSTTService.Settings(**FLUX_THRESHOLDS),
        )]
    else:
        services = [
            VADProcessor(vad_analyzer=SileroVADAnalyzer()),
            DeepgramSTTService(api_key="unused", base_url=url, sample_rate=SAMPLE_RATE),
        ]
    worker = PipelineWorker(
        Pipeline([*services, Collector()]),
        params=PipelineParams(audio_in_sample_rate=SAMPLE_RATE),
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    async def feed():
        for chunk in chunks:
            await worker.queue_frame(
                InputAudioRawFrame(audio=chunk, sample_rate=SAMPLE_RATE, num_channels=1)
            )
            await asyncio.sleep(CHUNK_SAMPLES / SAMPLE_RATE)
        # Leave the last Finalize answer time to arrive before the pipeline ends.
        await asyncio.sleep(3.0)
        await worker.queue_frame(EndFrame())

    try:
        await asyncio.gather(runner.run(), feed())
    finally:
        pipecat_logger.remove(sink)
    return report("pipecat", turns, finals, closed, problems)


async def run_livekit(url: str, chunks: list[bytes], turns: int, flux: bool) -> bool:
    import aiohttp
    from livekit import rtc
    from livekit.agents import stt as agents_stt
    from livekit.plugins import deepgram

    finals: list[str] = []
    counts = {"closed": 0, "connections": 0}
    problems = Problems()
    logging.getLogger("livekit").addHandler(problems)

    http_url = url.replace("ws://", "http://", 1).replace("wss://", "https://", 1)
    chunks_per_turn = len(chunks) // turns

    async with aiohttp.ClientSession() as session:
        connect = session.ws_connect

        def counting_connect(*args, **kwargs):
            counts["connections"] += 1
            return connect(*args, **kwargs)

        session.ws_connect = counting_connect
        if flux:
            stt = deepgram.STTv2(
                api_key="unused", base_url=f"{url}/v2/listen", http_session=session, **FLUX_THRESHOLDS
            )
        else:
            stt = deepgram.STT(api_key="unused", base_url=f"{http_url}/v1/listen", http_session=session)
        stream = stt.stream()

        async def feed():
            for index, chunk in enumerate(chunks, start=1):
                stream.push_frame(
                    rtc.AudioFrame(
                        data=chunk,
                        sample_rate=SAMPLE_RATE,
                        num_channels=1,
                        samples_per_channel=CHUNK_SAMPLES,
                    )
                )
                await asyncio.sleep(CHUNK_SAMPLES / SAMPLE_RATE)
                if index % chunks_per_turn == 0:
                    stream.flush()
            stream.end_input()

        feeder = asyncio.create_task(feed())
        try:
            async for event in stream:
                if event.type == agents_stt.SpeechEventType.FINAL_TRANSCRIPT:
                    finals.append(event.alternatives[0].text)
                elif event.type == agents_stt.SpeechEventType.END_OF_SPEECH:
                    counts["closed"] += 1
        except Exception as exc:
            # The plugin raises once its reconnection attempts are exhausted.
            problems.messages.append(f"{type(exc).__name__}: {exc}")
        finally:
            feeder.cancel()
            await asyncio.gather(feeder, return_exceptions=True)
            await stream.aclose()
            logging.getLogger("livekit").removeHandler(problems)
    return report(
        "livekit", turns, finals, counts["closed"], problems.messages, counts["connections"]
    )


async def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--url", default="ws://127.0.0.1:8000", help="WLK server origin.")
    parser.add_argument("--audio", required=True, help="16 kHz mono WAV or FLAC clip.")
    parser.add_argument("--turns", type=int, default=2, help="Times the clip is played.")
    parser.add_argument("--pause", type=float, default=2.0, help="Silence after each turn, in seconds.")
    parser.add_argument(
        "--framework",
        choices=("pipecat", "livekit", "both"),
        default="both",
    )
    parser.add_argument("--flux", action="store_true", help="Use the Deepgram Flux plugins and /v2/listen.")
    args = parser.parse_args()

    chunks = load_turns(args.audio, args.turns, args.pause)
    url = args.url.rstrip("/")
    results = []
    if args.framework in ("pipecat", "both"):
        results.append(await run_pipecat(url, chunks, args.turns, args.flux))
    if args.framework in ("livekit", "both"):
        results.append(await run_livekit(url, chunks, args.turns, args.flux))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
