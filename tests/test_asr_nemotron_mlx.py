"""The nemotron profile of the mlx-audio backend: RNNT commits and session boundaries.

PCM buffering, mid-stream symbols and the space handling are exercised on the MLX
CPU device without loading weights; ``whisperlivekit/asr_mlx_audio.py`` holds the
profile these tests pin.
"""
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip('mlx.core')
pytest.importorskip('mlx_audio')

from whisperlivekit.asr_mlx_audio import (  # noqa: E402
    NEMOTRON_PROFILE,
    MlxAudioRnnOnlineProcessor,
    _model_pieces,
    _rnnt_context,
)
from whisperlivekit.core import online_factory  # noqa: E402


@pytest.fixture
def shared(monkeypatch):
    from mlx_audio.stt.models.nemotron_asr import audio, streaming

    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)

    class Mel:
        def __init__(self, config):
            self.samples = np.empty(0)

        def push(self, samples, *, final):
            self.samples = np.concatenate([self.samples, np.array(samples)])
            frames = len(self.samples) // 1280
            if final and len(self.samples) % 1280:
                frames += 1
            emitted = [self.samples[i*1280] for i in range(frames)]
            self.samples = self.samples[frames*1280:]
            return mx.array(emitted).reshape(1, frames, 1)

    class Encoder:
        opened = 0

        def __init__(self, encoder, **kwargs):
            Encoder.opened += 1

        def push(self, mel, *, final):
            return [mel] if mel.shape[1] else []

        def materialize(self, *arrays):
            mx.eval(*arrays)

    class Model:
        buffered = False
        thread_ids = set()
        encoder = None
        encoder_config = SimpleNamespace(subsampling_factor=8)
        preprocessor_config = SimpleNamespace(hop_length=160)
        prompt_dictionary = {'en-US': 0, 'zh-CN': 1, 'fr-FR': 2}
        vocabulary = ['<unk>', '▁Bonjour', '▁monde', '.', '你好', '世界']
        blank_id = 6
        max_symbols = 10

        def decoder(self, current, hidden):
            self.thread_ids.add(threading.get_ident())
            last = -1 if current is None else int(current.item())
            count = 1 if hidden is None else int(hidden[0].item()) + 1
            return mx.array([[[last]]]), (mx.array([count]), mx.array([0]))

        def joint(self, feature, decoded):
            token = int(feature.item())
            prediction = self.blank_id if int(decoded.item()) == token else token
            return mx.array([int(i == prediction) for i in range(self.blank_id + 1)])

        def apply_prompt(self, encoded, language):
            return encoded

    monkeypatch.setattr(audio, 'StreamingLogMelSpectrogram', Mel)
    monkeypatch.setattr(streaming, 'ConformerStreamingState', Encoder)
    profile = NEMOTRON_PROFILE
    yield SimpleNamespace(model=Model(), original_language='fr-FR', att_context=[56, 6],
                          encoder=Encoder, backend_choice='mlx-audio-asr', profile=profile,
                          capabilities=profile.capabilities())
    mx.set_default_device(previous_device)


def _script(model):
    """A list of the symbols to emit, one per joint call over non-silent audio."""
    scripted = []

    def joint(feature, decoded):
        prediction = scripted.pop(0) if feature.item() else model.blank_id
        return mx.array([int(i == prediction) for i in range(model.blank_id + 1)])

    model.joint = joint
    return scripted


def test_stream_drains_partial_frame_at_pause_and_eof_without_repeating_words(shared):
    online = MlxAudioRnnOnlineProcessor(shared)
    online.insert_audio_chunk(np.ones(1280), 0.08)
    assert online._encoder is None  # No decoding on the PCM insertion path.
    first, _ = online.process_iter()
    online.insert_audio_chunk(np.full(640, 2), 0.12)
    assert online.process_iter()[0] == []
    tail, _ = online.start_silence()
    assert online.finish()[0] == []
    online.end_silence(1.0, 0.12)
    online.insert_audio_chunk(np.full(800, 3), 1.17)
    last, _ = online.finish()
    assert ''.join(t.text for t in first + tail + last) == ' Bonjour monde.'
    np.testing.assert_allclose([(t.start, t.end) for t in first + tail + last],
                               [(0, 0.08), (0.08, 0.12), (1.12, 1.17)])
    assert online.get_buffer().text == ''
    assert online.finish()[0] == []


def test_pauses_keep_the_model_state_and_the_session_clock(shared):
    # WLK cuts at every 100 ms pause. Starting the model over there loses the
    # sentence and its language, so it hears a fixed length of silence instead,
    # while the words keep the times of the session.
    shared.model.vocabulary = ['<unk>', '▁un', '▁deux', '▁trois']
    shared.model.blank_id = 4
    online = MlxAudioRnnOnlineProcessor(shared)
    assert online.start_silence()[0] == []  # A session that opens on silence.
    online.end_silence(2.0, 0.0)
    assert online._encoder is None
    tokens = []
    for value, end, pause, opened in ((1, 2.08, 0.1, 1), (2, 2.26, 30.0, 1), (3, 32.34, 0.1, 2)):
        online.insert_audio_chunk(np.full(1280, value), end)
        tokens += online.process_iter()[0]
        assert shared.encoder.opened == opened  # Only the long pause starts over.
        tokens += online.start_silence()[0]
        tokens += online.end_silence(pause, end)
    assert [t.text for t in tokens] == [' un', ' deux', ' trois']
    np.testing.assert_allclose([(t.start, t.end) for t in tokens],
                               [(2.0, 2.08), (2.18, 2.26), (32.26, 32.34)])
    online.finish()
    online.insert_audio_chunk(np.full(1280, 1), 40.08)
    assert [(t.start, t.text) for t in online.finish()[0]] == [(pytest.approx(40.0), ' un')]


def test_a_word_emitted_in_the_silence_of_a_pause_stays_before_the_next_speech(shared):
    # The pause lasts 0.1 s in the session and longer for the model. A symbol that
    # comes out late, in that silence, must not be timed after the next words.
    shared.model.vocabulary = ['<unk>', '▁un', '.', '▁deux']
    shared.model.blank_id = 4
    online = MlxAudioRnnOnlineProcessor(shared)
    online.insert_audio_chunk(np.full(1280, 1), 0.08)
    online._append(np.zeros(1280 * 4, dtype=np.float32))
    online._append(np.full(1280, 2, dtype=np.float32))  # The late symbol.
    online.insert_audio_chunk(np.full(1280, 3), 0.26)
    tokens, _ = online.finish()
    assert [t.text for t in tokens] == [' un', '.', ' deux']
    np.testing.assert_allclose([(t.start, t.end) for t in tokens],
                               [(0, 0.08), (0.18, 0.18), (0.18, 0.26)])


def test_the_loaded_model_decides_what_its_attention_context_means():
    cached, buffered = SimpleNamespace(buffered=False), SimpleNamespace(buffered=True)
    assert _rnnt_context(cached, None) == [56, 6]
    assert _rnnt_context(buffered, None) == [70, 7, 7]
    assert _rnnt_context(buffered, [70, 2, 5]) == [70, 2, 5]
    for model, context in ((cached, [70, 7, 7]), (buffered, [56, 6]),
                           (buffered, [70, 0, 7]), (cached, [56, -1])):
        with pytest.raises(ValueError, match='attention context'):
            _rnnt_context(model, context)


@pytest.fixture
def unified(shared, monkeypatch):
    """The real buffered encoder state over a stand-in for the network."""
    from mlx_audio.stt.models.nemotron_asr import buffered

    model = shared.model
    model.buffered = True
    model.compute_dtype = mx.float32
    # One value per 10 ms hop, then one per 80 ms frame.
    monkeypatch.setattr(buffered, 'log_mel_spectrogram',
                        lambda samples, config: samples[::160].reshape(1, -1, 1))
    model.encoder = lambda mel, lengths, att_context_size: (mel[:, ::8], (lengths + 7) // 8)
    shared.att_context = [70, 7, 7]
    return shared


def test_unified_commits_after_its_right_context_and_flushes_at_a_pause(unified):
    unified.model.vocabulary = ['<unk>', '▁un', '▁deux', '▁trois']
    unified.model.blank_id = 4
    online = MlxAudioRnnOnlineProcessor(unified)
    online.insert_audio_chunk(np.full(1280, 1), 0.08)
    assert online.process_iter()[0] == []  # Chunk and right context: 1.12 s.
    online.insert_audio_chunk(np.zeros(1280 * 14), 1.20)
    assert [t.text for t in online.process_iter()[0]] == [' un']
    online.insert_audio_chunk(np.full(1280, 2), 1.28)
    assert online.process_iter()[0] == []
    second, _ = online.start_silence()
    online.end_silence(0.1, 1.28)
    online.insert_audio_chunk(np.full(1280, 3), 1.46)
    third, _ = online.finish()
    assert [t.text for t in second + third] == [' deux', ' trois']
    np.testing.assert_allclose([(t.start, t.end) for t in second + third],
                               [(1.20, 1.28), (1.38, 1.46)])


def test_token_starts_are_populated_and_monotonic_before_finish(shared):
    # The transducer times come out of the greedy decode, so they exist while the
    # utterance is still open.
    shared.model.vocabulary = ['<unk>', '▁un', '▁deux', '▁trois', '▁quatre']
    shared.model.blank_id = 5
    online = MlxAudioRnnOnlineProcessor(shared)
    online.insert_audio_chunk(
        np.concatenate([np.full(1280, value) for value in (1, 2, 3, 4)]), 0.32)
    tokens, _ = online.process_iter()
    assert online._encoder is not None  # Mid-utterance: finish() never ran.
    assert [token.text for token in tokens] == [' un', ' deux', ' trois', ' quatre']
    starts = [token.start for token in tokens]
    ends = [token.end for token in tokens]
    assert all(start is not None for start in starts + ends)
    assert starts == sorted(starts), 'token starts must not go backwards'
    assert len(set(starts)) == len(starts), 'each frame must carry its own start time'
    assert ends == sorted(ends)
    np.testing.assert_allclose(starts, [0.0, 0.08, 0.16, 0.24])
    np.testing.assert_allclose(ends, [0.08, 0.16, 0.24, 0.32])


def test_sentence_boundary_keeps_one_space(shared):
    # Reproduces the real token sequence: the model closes an utterance with a
    # standalone space token and opens the next one with a space-prefixed word.
    # Joined verbatim that reads 'We.  We'.
    shared.model.vocabulary = ['<unk>', '▁', '▁We', '.']
    shared.model.blank_id = 4
    online = MlxAudioRnnOnlineProcessor(shared)
    online.insert_audio_chunk(
        np.concatenate([np.full(1280, 2), np.full(1280, 3), np.full(1280, 1)]), 0.24)
    first, _ = online.finish()
    online.insert_audio_chunk(np.concatenate([np.full(1280, 2), np.full(1280, 3)]), 0.40)
    second, _ = online.finish()
    assert ''.join(t.text for t in first) == ' We.'
    assert ''.join(t.text for t in second) == ' We.'
    assert ''.join(t.text for t in first + second) == ' We. We.'


def test_space_ending_line_survives_a_tokenless_finish(shared):
    # A trailing-silence chunk finishes with no tokens, so the line already
    # committed still ends in a space. Reading the trailing-space flag off that
    # empty chunk drops it, the next utterance keeps its leading space, and the
    # joined text reads 'We.  We'.
    shared.model.vocabulary = ['<unk>', '▁', '▁We', '.']
    shared.model.blank_id = 4
    online = MlxAudioRnnOnlineProcessor(shared)
    online.insert_audio_chunk(
        np.concatenate([np.full(1280, 2), np.full(1280, 3), np.full(1280, 1)]), 0.24)
    head, _ = online.process_iter()
    assert ''.join(t.text for t in head) == ' We. '
    assert online.finish()[0] == []  # Trailing-silence chunk commits no token.
    online.insert_audio_chunk(
        np.concatenate([np.full(1280, 1), np.full(1280, 2), np.full(1280, 3)]), 0.48)
    tail, _ = online.finish()
    assert [t.text for t in tail] == ['We', '.']
    joined = ''.join(t.text for t in head + tail)
    assert joined == ' We. We.'
    assert '  ' not in joined


def test_space_only_final_chunk_does_not_glue_the_next_utterance(shared):
    # A final chunk whose only committed token is the closing space returns nothing
    # after the trim. That space was never handed to the caller, so the next
    # utterance must keep its leading space; clearing the flag instead glues the two
    # lines into 'WeWe.'.
    shared.model.vocabulary = ['<unk>', '▁', 'We', '.']
    shared.model.blank_id = 4
    scripted = _script(shared.model)
    online = MlxAudioRnnOnlineProcessor(shared)
    scripted.extend(value for piece in [2] for value in (piece, shared.model.blank_id))
    online.insert_audio_chunk(np.ones(1280, dtype=np.float32), 0.16)
    head, _ = online.process_iter()
    scripted.extend(value for piece in [1] for value in (piece, shared.model.blank_id))
    online.insert_audio_chunk(np.ones(1280, dtype=np.float32), 0.32)
    tail, _ = online.finish()
    assert [t.text for t in head] == ['We']
    assert tail == []  # Only the closing space token arrived, and it was trimmed.
    scripted.extend(value for piece in [1, 2, 3] for value in (piece, shared.model.blank_id))
    online.insert_audio_chunk(np.ones(1280 * 3, dtype=np.float32), 0.80)
    second, _ = online.finish()
    joined = ''.join(t.text for t in head + tail + second)
    assert joined == 'We We.'
    assert 'WeWe' not in joined


def test_utterance_start_collapses_repeated_space_tokens(shared):
    # The next utterance's first decode can emit two space-only pieces before its
    # first word (`first_tokens=[' ', ' ', 'I']`), a seam inside one call that the
    # previous utterance's trailing trim cannot reach: joined verbatim that reads
    # 'We.  We'. The separator space must survive as exactly one.
    shared.model.vocabulary = ['<unk>', '▁', 'We', '.']
    shared.model.blank_id = 4
    scripted = _script(shared.model)
    online = MlxAudioRnnOnlineProcessor(shared)
    utterances = []
    for pieces in ([2, 3], [1, 1, 2, 3], [1, 1, 2, 3]):
        # One mel frame per scripted piece, plus a blank frame to advance past it.
        scripted.extend(value for piece in pieces for value in (piece, shared.model.blank_id))
        online.insert_audio_chunk(np.ones(1280 * len(pieces), dtype=np.float32), 0.16 * len(pieces))
        utterances.append(online.finish()[0])
    first, second, third = utterances
    assert [t.text for t in first] == ['We', '.']
    assert [t.text for t in second] == [' ', 'We', '.']
    assert [t.text for t in third] == [' ', 'We', '.']
    assert [t.text for t in first + second + third] == ['We', '.', ' ', 'We', '.', ' ', 'We', '.']
    joined = ''.join(t.text for t in first + second + third)
    assert joined == 'We. We. We.'
    assert '  ' not in joined


def test_intra_utterance_space_run_collapses_before_the_next_word(shared):
    # Mid-utterance the decoder emits a standalone space token and then a
    # space-prefixed word in the SAME batch ('the.  The'), a seam an utterance-start
    # rule never reaches. The run collapses to one space; the word keeps its letters.
    shared.model.vocabulary = ['<unk>', '▁', 'We', '.', '▁The']
    shared.model.blank_id = 5
    scripted = _script(shared.model)
    online = MlxAudioRnnOnlineProcessor(shared)
    pieces = [2, 3, 1, 4]
    scripted.extend(value for piece in pieces for value in (piece, shared.model.blank_id))
    online.insert_audio_chunk(np.ones(1280 * len(pieces), dtype=np.float32), 0.16 * len(pieces))
    tokens, _ = online.process_iter()
    assert online._encoder is not None  # One decode batch, nothing finalised.
    assert [t.text for t in tokens] == ['We', '.', ' ', 'The']
    joined = ''.join(t.text for t in tokens)
    assert joined == 'We. The'
    assert '  ' not in joined


def test_space_run_across_decode_batches_collapses(shared):
    # The run can also straddle two batches of one utterance: a batch ends on a
    # standalone space token and the next opens with a space-prefixed word, which the
    # utterance-flush trim never sees. Joined verbatim that read 'We.  The'.
    shared.model.vocabulary = ['<unk>', '▁', 'We', '.', '▁The']
    shared.model.blank_id = 5
    scripted = _script(shared.model)
    online = MlxAudioRnnOnlineProcessor(shared)
    scripted.extend(value for piece in [2, 3, 1] for value in (piece, shared.model.blank_id))
    online.insert_audio_chunk(np.ones(1280 * 3, dtype=np.float32), 0.48)
    head, _ = online.process_iter()
    assert ''.join(t.text for t in head) == 'We. '
    scripted.extend(value for piece in [1, 4] for value in (piece, shared.model.blank_id))
    online.insert_audio_chunk(np.ones(1280 * 2, dtype=np.float32), 0.80)
    tail, _ = online.finish()
    assert ''.join(t.text for t in tail) == 'The'
    joined = ''.join(t.text for t in head + tail)
    assert joined == 'We. The'
    assert '  ' not in joined


def test_interleaved_sessions_have_separate_decoder_state_and_language(shared):
    args = SimpleNamespace(backend='nemotron-mlx-asr', backend_policy='simulstreaming')
    chinese = online_factory(args, shared, language='zh')
    french = online_factory(args, shared, language='fr')
    automatic = online_factory(args, shared, language='auto')
    chinese.insert_audio_chunk(np.full(1280, 4), 0.08)
    fr_audio = np.concatenate([np.ones(1280), np.full(1280, 2)])
    french.insert_audio_chunk(fr_audio, 0.16)
    with ThreadPoolExecutor(max_workers=2) as callers:
        zh_result = callers.submit(chinese.process_iter)
        fr_result = callers.submit(french.process_iter)
        zh_head, _ = zh_result.result()
        fr_tokens, _ = fr_result.result()
    chinese.insert_audio_chunk(np.full(800, 5), 0.13)
    zh_tail, _ = chinese.new_speaker()
    assert ''.join(t.text for t in zh_head + zh_tail) == '你好世界'
    assert ''.join(t.text for t in fr_tokens) == ' Bonjour monde'
    assert all(t.detected_language == 'zh-CN' for t in zh_head + zh_tail)
    assert all(t.detected_language == 'fr-FR' for t in fr_tokens)
    assert automatic.language is None and shared.original_language == 'fr-FR'
    assert french.finish()[0] == []
    # A lock alone allows calls to migrate between caller threads, which breaks
    # cached MLX streams. Both sessions must keep the same model thread.
    assert len(shared.model.thread_ids) == 1
    with pytest.raises(ValueError, match='not supported'):
        online_factory(args, shared, language='not-a-language')
    with pytest.raises(ValueError, match='context'):
        online_factory(args, shared, context='unsupported terminology prompt')


@pytest.fixture
def listening(shared):
    """A transducer whose joint network reads a table: heard sound, last symbol."""
    pieces = ['<unk>', '▁Tu', '▁Tsu', 'na', 'kawa', '▁Bank', '.', '▁Ban']
    model, blank = shared.model, len(pieces)
    model.vocabulary, model.blank_id = pieces, blank
    # Sound 1 is "Tu", or less likely "Tsu"; the others are clear. A sound just
    # written leaves nothing more to write.
    table = np.full((6, blank + 1, blank + 1), -10.0, dtype=np.float32)
    table[..., blank] = 0.0
    for sound, heard in {1: {1: 5.0, 2: 3.0}, 2: {3: 5.0}, 3: {4: 5.0}, 4: {5: 5.0}, 5: {6: 5.0}}.items():
        for symbol, logit in heard.items():
            table[sound, :, symbol] = logit
        table[sound, list(heard), :blank] = -10.0
    table = mx.array(table)

    def joint(feature, decoded):
        sounds, last = feature[0, :, 0].astype(mx.int32), decoded[0, :, 0].astype(mx.int32)
        return table[sounds][:, last][None]

    model.joint = joint
    shared.pieces = lambda: _model_pieces(model)
    spelled = {'Tsunakawa': [2, 3, 4], 'Tunakawa': [1, 3, 4], 'Tsunakawa Bank': [2, 3, 4, 5],
               'Tanagawa': [7, 3, 4]}
    shared.encode_text = lambda text: spelled[text.rstrip('.')] + [6] * text.endswith('.')

    def hear(online, *sounds):
        online.insert_audio_chunk(
            np.concatenate([np.full(1280, sound) for sound in sounds]),
            online._audio_end + 0.08 * len(sounds))
        return online.process_iter()[0]

    return SimpleNamespace(asr=shared, hear=hear)


def _written(tokens):
    return ''.join(token.text for token in tokens)


def test_a_listed_name_replaces_what_sounds_like_it(listening):
    online = MlxAudioRnnOnlineProcessor(listening.asr)
    assert _written(listening.hear(online, 1, 2, 3, 0, 0, 0, 0)) == ' Tunakawa'
    online.finish()

    online = MlxAudioRnnOnlineProcessor(listening.asr)
    online.set_vocabulary(['Tsunakawa'])
    assert listening.hear(online, 1, 2, 3) == []  # The word may go on.
    assert online.get_buffer().text == ' Tunakawa'  # Shown meanwhile.
    tokens = listening.hear(online, 0, 0, 0, 0)
    assert _written(tokens) == ' Tsunakawa'
    assert (tokens[0].start, tokens[0].end) == (pytest.approx(0.0), pytest.approx(0.24))
    assert online.get_buffer().text == ''
    listening.hear(online, 1, 2, 3)
    assert _written(online.start_silence()[0]) == ' Tsunakawa'  # A pause settles it.


def test_a_listed_name_that_the_audio_contradicts_is_not_written(listening):
    online = MlxAudioRnnOnlineProcessor(listening.asr)
    online.set_vocabulary(['Tanagawa'])
    assert _written(listening.hear(online, 1, 2, 3, 5, 0, 0, 0, 0)) == ' Tunakawa.'


def test_the_start_of_a_longer_phrase_waits_for_the_next_word(listening):
    online = MlxAudioRnnOnlineProcessor(listening.asr)
    online.set_vocabulary(['Tsunakawa Bank'])
    assert listening.hear(online, 1, 2, 3, 0, 0, 0, 0) == []
    assert _written(listening.hear(online, 4, 5, 0, 0, 0, 0)) == ' Tsunakawa Bank.'


def test_a_new_list_applies_at_once_and_loses_no_word(listening):
    online = MlxAudioRnnOnlineProcessor(listening.asr)
    online.set_vocabulary(['Export'])
    assert listening.hear(online, 1, 2) == []
    online.set_vocabulary(['Tsunakawa'])  # In the middle of the word.
    assert _written(listening.hear(online, 3, 0, 0, 0, 0)) == ' Tsunakawa'
    listening.hear(online, 1, 2, 3)
    online.set_vocabulary([])
    assert _written(listening.hear(online, 0, 0, 0, 0)) == ' Tunakawa'
    assert _written(listening.hear(online, 1)) == ' Tu'  # Nothing waits any more.
