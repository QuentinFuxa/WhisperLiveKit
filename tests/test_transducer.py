"""The transducer session: commits, pauses, spaces, vocabulary and provisional text.

A stand-in for the networks writes the value of each sound it hears, so no model is
needed. ``whisperlivekit/transducer.py`` is the same for the GPU and the CPU engines.
"""
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from whisperlivekit.asr_capabilities import declared_capabilities
from whisperlivekit.core import online_factory
from whisperlivekit.transducer import (
    BufferedEncoder,
    DecoderState,
    RnntOnlineProcessor,
    Transducer,
    bpe_encoder,
    checked_context,
    phrase_pieces,
    prompt_key,
)

FRAME = 1280
PROMPTS = {'en-US': 0, 'zh-CN': 1, 'fr-FR': 2}


class Networks(Transducer):
    """Each sound is the number of the piece to write, once."""

    def __init__(self, *vocabulary):
        self.vocabulary = list(vocabulary)
        self.max_symbols = 10
        self.threads = set()

    @property
    def blank_id(self):
        return len(self.vocabulary)

    @property
    def start(self):
        return DecoderState(self.blank_id, np.int64(-1), ())

    def project(self, frames):
        self.threads.add(threading.get_ident())
        return frames[:, 0].astype(int)

    def _read(self, tokens, layers):
        return layers, np.array(tokens)

    def logits(self, sound, last):
        return np.eye(self.blank_id + 1)[self.blank_id if last == sound else sound]


class Sounds:
    """An encoder that gives each 80 ms its first sample."""

    ahead = ()

    def __init__(self):
        self.samples = np.empty(0)

    def push(self, audio, *, final=False):
        self.samples = np.concatenate([self.samples, audio])
        count = len(self.samples) // FRAME + bool(final and len(self.samples) % FRAME)
        frames, self.samples = self.samples[:count * FRAME:FRAME], self.samples[count * FRAME:]
        return [frames[:, None]] if count else []


@pytest.fixture
def shared():
    asr = SimpleNamespace(
        transducer=Networks('<unk>', '▁Bonjour', '▁monde', '.', '你好', '世界'),
        original_language='fr-FR', att_context=[56, 6], frame_samples=FRAME, opened=0,
        executor=ThreadPoolExecutor(max_workers=1),
        language_prompt=lambda language: prompt_key(language, PROMPTS),
        backend_choice='nemotron-onnx', capabilities=declared_capabilities('nemotron-onnx'))

    def open_encoder(language):
        asr.opened += 1
        return Sounds()

    asr.open_encoder = open_encoder
    yield asr
    asr.executor.shutdown()


def _script(networks):
    """A list of the symbols to write, one per call over sounds that are not silence."""
    scripted = []
    networks.logits = lambda sound, last: np.eye(networks.blank_id + 1)[
        scripted.pop(0) if sound else networks.blank_id]
    return scripted


def test_stream_drains_partial_frame_at_pause_and_eof_without_repeating_words(shared):
    online = RnntOnlineProcessor(shared)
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
    shared.transducer.vocabulary = ['<unk>', '▁un', '▁deux', '▁trois']
    online = RnntOnlineProcessor(shared)
    assert online.start_silence()[0] == []  # A session that opens on silence.
    online.end_silence(2.0, 0.0)
    assert online._encoder is None
    tokens = []
    for value, end, pause, opened in ((1, 2.08, 0.1, 1), (2, 2.26, 30.0, 1), (3, 32.34, 0.1, 2)):
        online.insert_audio_chunk(np.full(1280, value), end)
        tokens += online.process_iter()[0]
        assert shared.opened == opened  # Only the long pause starts over.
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
    shared.transducer.vocabulary = ['<unk>', '▁un', '.', '▁deux']
    online = RnntOnlineProcessor(shared)
    online.insert_audio_chunk(np.full(1280, 1), 0.08)
    online._append(np.zeros(1280 * 4, dtype=np.float32))
    online._append(np.full(1280, 2, dtype=np.float32))  # The late symbol.
    online.insert_audio_chunk(np.full(1280, 3), 0.26)
    tokens, _ = online.finish()
    assert [t.text for t in tokens] == [' un', '.', ' deux']
    np.testing.assert_allclose([(t.start, t.end) for t in tokens],
                               [(0, 0.08), (0.18, 0.18), (0.18, 0.26)])


def test_token_starts_are_populated_and_monotonic_before_finish(shared):
    # The transducer times come out of the greedy decode, so they exist while the
    # utterance is still open.
    shared.transducer.vocabulary = ['<unk>', '▁un', '▁deux', '▁trois', '▁quatre']
    online = RnntOnlineProcessor(shared)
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
    shared.transducer.vocabulary = ['<unk>', '▁', '▁We', '.']
    online = RnntOnlineProcessor(shared)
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
    shared.transducer.vocabulary = ['<unk>', '▁', '▁We', '.']
    online = RnntOnlineProcessor(shared)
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
    shared.transducer.vocabulary = ['<unk>', '▁', 'We', '.']
    scripted = _script(shared.transducer)
    online = RnntOnlineProcessor(shared)
    scripted.extend(value for piece in [2] for value in (piece, shared.transducer.blank_id))
    online.insert_audio_chunk(np.ones(1280, dtype=np.float32), 0.16)
    head, _ = online.process_iter()
    scripted.extend(value for piece in [1] for value in (piece, shared.transducer.blank_id))
    online.insert_audio_chunk(np.ones(1280, dtype=np.float32), 0.32)
    tail, _ = online.finish()
    assert [t.text for t in head] == ['We']
    assert tail == []  # Only the closing space token arrived, and it was trimmed.
    scripted.extend(value for piece in [1, 2, 3] for value in (piece, shared.transducer.blank_id))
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
    shared.transducer.vocabulary = ['<unk>', '▁', 'We', '.']
    scripted = _script(shared.transducer)
    online = RnntOnlineProcessor(shared)
    utterances = []
    for pieces in ([2, 3], [1, 1, 2, 3], [1, 1, 2, 3]):
        # One mel frame per scripted piece, plus a blank frame to advance past it.
        scripted.extend(value for piece in pieces for value in (piece, shared.transducer.blank_id))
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
    shared.transducer.vocabulary = ['<unk>', '▁', 'We', '.', '▁The']
    scripted = _script(shared.transducer)
    online = RnntOnlineProcessor(shared)
    pieces = [2, 3, 1, 4]
    scripted.extend(value for piece in pieces for value in (piece, shared.transducer.blank_id))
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
    shared.transducer.vocabulary = ['<unk>', '▁', 'We', '.', '▁The']
    scripted = _script(shared.transducer)
    online = RnntOnlineProcessor(shared)
    scripted.extend(value for piece in [2, 3, 1] for value in (piece, shared.transducer.blank_id))
    online.insert_audio_chunk(np.ones(1280 * 3, dtype=np.float32), 0.48)
    head, _ = online.process_iter()
    assert ''.join(t.text for t in head) == 'We. '
    scripted.extend(value for piece in [1, 4] for value in (piece, shared.transducer.blank_id))
    online.insert_audio_chunk(np.ones(1280 * 2, dtype=np.float32), 0.80)
    tail, _ = online.finish()
    assert ''.join(t.text for t in tail) == 'The'
    joined = ''.join(t.text for t in head + tail)
    assert joined == 'We. The'
    assert '  ' not in joined


def test_interleaved_sessions_have_separate_decoder_state_and_language(shared):
    args = SimpleNamespace(backend='nemotron-onnx', backend_policy='simulstreaming')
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
    assert len(shared.transducer.threads) == 1
    with pytest.raises(ValueError, match='not supported'):
        online_factory(args, shared, language='not-a-language')
    with pytest.raises(ValueError, match='context'):
        online_factory(args, shared, context='unsupported terminology prompt')


@pytest.fixture
def listening(shared):
    """A transducer that reads a table: the sound heard, then the last symbol."""
    networks = shared.transducer
    networks.vocabulary = ['<unk>', '▁Tu', '▁Tsu', 'na', 'kawa', '▁Bank', '.', '▁Ban']
    blank = networks.blank_id
    # Sound 1 is "Tu", or less likely "Tsu"; the others are clear. A sound just
    # written leaves nothing more to write.
    table = np.full((6, blank + 1, blank + 1), -10.0, dtype=np.float32)
    table[..., blank] = 0.0
    for sound, heard in {1: {1: 5.0, 2: 3.0}, 2: {3: 5.0}, 3: {4: 5.0}, 4: {5: 5.0}, 5: {6: 5.0}}.items():
        for symbol, logit in heard.items():
            table[sound, :, symbol] = logit
        table[sound, list(heard), :blank] = -10.0
    networks.logits = lambda sounds, last: table[sounds, last]
    pieces = phrase_pieces(networks)
    shared.pieces = lambda: pieces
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
    online = RnntOnlineProcessor(listening.asr)
    assert _written(listening.hear(online, 1, 2, 3, 0, 0, 0, 0)) == ' Tunakawa'
    online.finish()

    online = RnntOnlineProcessor(listening.asr)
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
    online = RnntOnlineProcessor(listening.asr)
    online.set_vocabulary(['Tanagawa'])
    assert _written(listening.hear(online, 1, 2, 3, 5, 0, 0, 0, 0)) == ' Tunakawa.'


def test_a_word_with_other_vowel_signs_is_not_the_listed_one(listening):
    listening.asr.transducer.vocabulary[5] = '▁खोलें'  # "Open", and "game" is listed.
    listening.asr.encode_text = lambda text: [2]
    online = RnntOnlineProcessor(listening.asr)
    online.set_vocabulary(['खेल'])
    assert _written(listening.hear(online, 4, 0, 0, 0, 0)) == ' खोलें'


def test_the_start_of_a_longer_phrase_waits_for_the_next_word(listening):
    online = RnntOnlineProcessor(listening.asr)
    online.set_vocabulary(['Tsunakawa Bank'])
    assert listening.hear(online, 1, 2, 3, 0, 0, 0, 0) == []
    assert _written(listening.hear(online, 4, 5, 0, 0, 0, 0)) == ' Tsunakawa Bank.'


def test_a_new_list_applies_at_once_and_loses_no_word(listening):
    online = RnntOnlineProcessor(listening.asr)
    online.set_vocabulary(['Export'])
    assert listening.hear(online, 1, 2) == []
    online.set_vocabulary(['Tsunakawa'])  # In the middle of the word.
    assert _written(listening.hear(online, 3, 0, 0, 0, 0)) == ' Tsunakawa'
    listening.hear(online, 1, 2, 3)
    online.set_vocabulary([])
    assert _written(listening.hear(online, 0, 0, 0, 0)) == ' Tunakawa'
    assert _written(listening.hear(online, 1)) == ' Tu'  # Nothing waits any more.


@pytest.fixture
def unified(shared):
    """The real buffered encoder over the same sounds."""
    shared.transducer.vocabulary = ['<unk>', '▁un', '▁deux', '▁trois']
    shared.att_context = [70, 7, 7]
    shared.open_encoder = lambda language: BufferedEncoder(
        lambda windows: [window[::FRAME, None] for window in windows], shared.att_context, FRAME)
    return shared


def test_a_chunk_is_committed_after_its_right_context_and_at_a_pause(unified):
    online = RnntOnlineProcessor(unified)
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


def _hear(online, *sounds):
    online.insert_audio_chunk(np.concatenate([np.full(FRAME, sound) for sound in sounds]),
                              online._audio_end + 0.08 * len(sounds))
    return online.process_iter()[0]


def test_words_are_shown_before_they_are_final(unified):
    online = RnntOnlineProcessor(unified)
    assert _hear(online, 1, 0, 0, 0, 0, 0) == []
    assert online.get_buffer().text == ' un'
    assert _written(_hear(online, 0, 2, 0, 0, 0, 0, 0)) == ' un'
    assert online.get_buffer().text == ' deux'
    assert _hear(online, 0) == []
    assert online.get_buffer().text == ' deux'  # Shown until it is final.
    assert _written(_hear(online, 0, 0, 0, 0, 0, 0)) == ' deux'
    assert online.get_buffer().text == ''


def test_a_word_cut_by_a_chunk_is_committed_whole(unified):
    # Committed as it came, "ra" would be shown next to "ment": "ra ment".
    unified.transducer.vocabulary = ['<unk>', '▁très', '▁ra', 're', 'ment', '.']
    online = RnntOnlineProcessor(unified)
    # After the opening silence, the chunk of the first two sounds ends at the third.
    assert _hear(online, 0, 0, 0, 1, 2, 3, 4, 0, 5, 0, 0) == []
    assert online.get_buffer().text == ' très ra'
    assert _written(_hear(online, 0, 0)) == ' très'
    assert online.get_buffer().text == ' rarement.'
    tokens = _hear(online, 0, 0, 0, 0, 0, 0, 0)
    assert _written(tokens) == ' rarement.'
    assert [t.start for t in tokens] == sorted(t.start for t in tokens)
    assert online.get_buffer().text == ''


def test_a_pause_leaves_nothing_provisional(unified):
    online = RnntOnlineProcessor(unified)
    _hear(online, 1, 0, 0, 0, 0, 0)
    assert online.get_buffer().text == ' un'
    assert _written(online.start_silence()[0]) == ' un'
    assert online.get_buffer().text == ''


def test_the_buffered_encoder_covers_the_audio_once():
    windows = []

    def encode(batch):
        windows.extend(batch)
        return [window[::FRAME, None] for window in batch]

    audio = np.repeat(np.arange(100.0), FRAME)[:-300]
    encoder = BufferedEncoder(encode, (10, 4, 2), FRAME)
    frames = [chunk for part in np.array_split(audio, 37) for chunk in encoder.push(part)]
    assert encoder.ahead[:, 0].tolist() == [96, 97]
    frames += encoder.push(np.empty(0), final=True)
    assert np.concatenate(frames)[:, 0].tolist() == list(range(100))
    assert max(len(window) for window in windows) == 16 * FRAME
    assert encoder.push(np.empty(0), final=True) == []


def test_greedy_decoding_and_likelihood_follow_the_networks():
    # Checked against PyTorch's LSTM and a sum over every alignment.
    torch = pytest.importorskip('torch')
    rng = np.random.default_rng(0)

    def dense(rows, columns):
        return rng.normal(size=(rows, columns)).astype(np.float32), rng.normal(size=rows).astype(np.float32)

    lstm = torch.nn.LSTM(4, 4, 2)
    weights = {name: value.detach().numpy() for name, value in lstm.named_parameters()}
    embedding = rng.normal(size=(5, 4)).astype(np.float32)
    encoder, prediction, output = dense(6, 3), dense(6, 4), dense(6, 6)
    networks = Transducer(
        ['<unk>', '▁a', 'b', '<fr-FR>', '▁c'], embedding=embedding,
        layers=[(np.concatenate([weights[f'weight_ih_l{i}'], weights[f'weight_hh_l{i}']], axis=1),
                 weights[f'bias_ih_l{i}'] + weights[f'bias_hh_l{i}']) for i in (0, 1)],
        encoder=encoder, prediction=prediction, output=output, blank_id=5)
    state = networks.start
    for token in (1, 2, 4):
        state = networks.advance(state, token)
    out, _ = lstm(torch.tensor(np.stack([np.zeros(4), *embedding[[1, 2, 4]]])[:, None], dtype=torch.float32))
    np.testing.assert_allclose(state.prediction, prediction[0] @ out[-1, 0].detach().numpy() + prediction[1], rtol=1e-4)

    projected = networks.project(rng.normal(size=(3, 3)).astype(np.float32))

    def paths(frame, left, state):
        if frame == len(projected):
            return 0.0 if left else 1.0
        logits = networks.logits(projected[frame], state.prediction).astype(float)
        odds = np.exp(logits - logits.max())
        odds /= odds.sum()
        total = odds[5] * paths(frame + 1, left, state)
        if left:
            total += odds[left[0]] * paths(frame, left[1:], networks.advance(state, left[0]))
        return total

    texts = [[1, 4], [1, 2, 4], [1], [2, 4]]
    assert networks.log_likelihoods(projected, texts, networks.start) == pytest.approx(
        [np.log(paths(0, text, networks.start)) for text in texts], rel=1e-4)
    assert [networks.text(i) for i in range(6)] == ['', ' a', 'b', '', ' c', '']
    assert [networks.language(i) for i in (1, 3, 5)] == [None, 'fr-FR', None]


def test_text_is_cut_into_the_pieces_learned_first():
    encode = bpe_encoder(['<unk>', '▁t', 'he', '▁the', 're', 't', 'h', 'e', 'r', '▁'])
    assert encode('the there') == [3, 3, 4]
    assert encode('t☃☃e') == [1, 0, 7]


def test_a_language_names_its_prompt():
    prompts = {'en-US': 0, 'en-GB': 1, 'fr-FR': 2, 'fr-CA': 3, 'nl-NL': 4}
    named = {code: prompt_key(code, prompts) for code in ('en', 'en_gb', 'fr', 'fr-CA', 'nl', 'auto', None)}
    assert named == {'en': 'en-US', 'en_gb': 'en-GB', 'fr': 'fr-FR', 'fr-CA': 'fr-CA', 'nl': 'nl-NL',
                     'auto': None, None: None}
    with pytest.raises(ValueError, match='not supported'):
        prompt_key('zh', prompts)


def test_an_attention_context_has_one_count_per_name():
    names = ('left', 'chunk', 'right')
    assert checked_context((70, 2, 5), names) == [70, 2, 5]
    for context, wanted in (([56, 6], names), ([70, 0, 7], names), ([56, -1], names[::2]), ([70, 7, 7], names[::2])):
        with pytest.raises(ValueError, match='attention context'):
            checked_context(context, wanted)
