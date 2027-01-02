"""The mlx-audio profile table and the declarations it publishes.

One backend serves every mlx-audio speech model, so what used to be a backend
name is now a profile resolved from the model id (``whisperlivekit/asr_mlx_audio.py``),
and what used to be a per-call-site guess about a backend is its declaration
(``whisperlivekit/asr_capabilities.py``). These tests pin the two: which profile a
repository selects, what each profile declares, and that the declaration — not
the name — is what a session's processor is chosen from.
"""
from types import SimpleNamespace

from whisperlivekit import core
from whisperlivekit.asr_capabilities import (
    COMMIT_TOKEN,
    COMMIT_WINDOW,
    AsrCapabilities,
    canonical_backend,
    declared_capabilities,
)
from whisperlivekit.asr_mlx_audio import (
    COHERE_PROFILE,
    DEFAULT_MLX_AUDIO_MODEL,
    GENERIC_PROFILE,
    MLX_AUDIO_BACKEND,
    NEMOTRON_PROFILE,
    profile_for,
)
from whisperlivekit.local_agreement.online_asr import OnlineASRProcessor

NEMOTRON_MODEL = "mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit"
COHERE_MODEL = "mlx-community/cohere-transcribe-2.0-nano-8bit"


def test_the_model_repository_selects_the_profile():
    """The quant suffix and a local path's leaf are the same name, so the leaf is
    what selects a family."""
    assert profile_for(NEMOTRON_MODEL) is NEMOTRON_PROFILE
    assert profile_for("mlx-community/nemotron-3.5-asr-streaming-0.6b") is NEMOTRON_PROFILE
    assert profile_for("/models/nemotron_asr") is NEMOTRON_PROFILE
    assert profile_for(COHERE_MODEL) is COHERE_PROFILE
    assert profile_for("mlx-community/some-other-family-8bit") is GENERIC_PROFILE


def test_the_transducer_declares_token_commits_and_no_provisional_tail():
    """The RNNT loop commits symbols as it emits them; ``get_buffer()`` is empty,
    so a display that waits for a provisional waits forever."""
    capabilities = NEMOTRON_PROFILE.capabilities()

    assert capabilities.commit_shape == COMMIT_TOKEN
    assert capabilities.requires_local_agreement is False
    assert capabilities.emits_provisionals is False
    # Encoder emission times, not word alignments: no word-accurate frontier.
    assert capabilities.has_word_timestamps is False
    assert capabilities.resolves_language_region is True


def test_the_cohere_profile_declares_window_commits_and_word_timestamps():
    capabilities = COHERE_PROFILE.capabilities()

    assert capabilities.commit_shape == COMMIT_WINDOW
    assert capabilities.requires_local_agreement is True
    # LocalAgreement's hypothesis buffer is the rolling tail.
    assert capabilities.emits_provisionals is True
    assert capabilities.has_word_timestamps is True
    assert capabilities.resolves_language_region is False


def test_an_unknown_family_claims_nothing_it_cannot_prove():
    capabilities = GENERIC_PROFILE.capabilities()

    assert capabilities.commit_shape == COMMIT_WINDOW
    assert capabilities.has_word_timestamps is False


def test_a_legacy_backend_name_declares_what_its_model_declares():
    """The alias is a name for the same backend, so it cannot declare otherwise."""
    assert canonical_backend("nemotron-mlx-asr") == MLX_AUDIO_BACKEND
    assert canonical_backend("cohere-mlx") == MLX_AUDIO_BACKEND
    assert canonical_backend("whisper") == "whisper"
    assert declared_capabilities("cohere-mlx", COHERE_MODEL) == declared_capabilities(
        MLX_AUDIO_BACKEND, COHERE_MODEL)
    assert declared_capabilities("nemotron-mlx-asr", NEMOTRON_MODEL) == (
        declared_capabilities(MLX_AUDIO_BACKEND, NEMOTRON_MODEL))


def test_an_absent_model_id_declares_the_backends_default_model():
    """A config with no ``asr_model`` gets the default model, so a declaration
    asked without one must describe that model and not a generic guess."""
    from whisperlivekit.config import WhisperLiveKitConfig

    config = WhisperLiveKitConfig(backend=MLX_AUDIO_BACKEND, lan="en")

    assert config.asr_model == DEFAULT_MLX_AUDIO_MODEL
    assert declared_capabilities(config.backend, config.asr_model) == (
        NEMOTRON_PROFILE.capabilities())
    assert declared_capabilities(MLX_AUDIO_BACKEND) == NEMOTRON_PROFILE.capabilities()


def test_a_backend_that_declares_nothing_is_left_to_the_run_s_policy():
    capabilities = declared_capabilities("whisper")

    assert capabilities.commit_shape == "policy"
    assert capabilities.requires_local_agreement is False


def test_online_factory_routes_a_token_commit_to_the_rnnt_loop(monkeypatch):
    """The declaration picks the processor: a token commit is the RNNT loop's."""
    import whisperlivekit.transducer as transducer

    built = []

    class _Recorder:
        def __init__(self, asr):
            built.append(asr)

    monkeypatch.setattr(transducer, "RnntOnlineProcessor", _Recorder)
    asr = SimpleNamespace(
        backend_choice=MLX_AUDIO_BACKEND,
        capabilities=AsrCapabilities(emits_provisionals=False,
                                     has_word_timestamps=False,
                                     commit_shape=COMMIT_TOKEN),
    )
    args = SimpleNamespace(backend="nemotron-mlx-asr", backend_policy="localagreement")

    assert isinstance(core.online_factory(args, asr), _Recorder)
    assert built == [asr]


def test_online_factory_leaves_a_window_commit_to_the_local_agreement_policy():
    """A window commit is committed by the policy, so the generic processor drives
    it — there is no second streaming loop for it."""
    asr = SimpleNamespace(
        backend_choice=MLX_AUDIO_BACKEND,
        capabilities=AsrCapabilities(emits_provisionals=True,
                                     has_word_timestamps=True,
                                     commit_shape=COMMIT_WINDOW),
        tokenizer=None,
        confidence_validation=False,
        buffer_trimming="segment",
        buffer_trimming_sec=15.0,
    )
    args = SimpleNamespace(backend=MLX_AUDIO_BACKEND, backend_policy="localagreement")

    assert isinstance(core.online_factory(args, asr), OnlineASRProcessor)


def test_parakeet_sentences_become_timed_words():
    from types import SimpleNamespace

    from whisperlivekit.asr_mlx_audio import MlxAudioASR, _segments, _Window

    def token(text, start):
        return SimpleNamespace(text=text, start=start, end=start + 0.1)

    sentence = SimpleNamespace(text=" I find it.", tokens=[
        token(" I", 0.0), token(" f", 0.5), token("ind", 0.6), token(" it", 1.0), token(".", 1.2)])
    segments = _segments(SimpleNamespace(text="", sentences=[sentence, SimpleNamespace(text="", tokens=[])]))
    asr = MlxAudioASR.__new__(MlxAudioASR)
    asr.profile = profile_for("mlx-community/parakeet-tdt-0.6b-v3")
    assert asr.profile.name == "parakeet"
    words = asr.ts_words(_Window(segments, "en"))
    assert [(w.text, w.start, round(w.end, 1)) for w in words] == [
        (" I", 0.0, 0.1), (" find", 0.5, 0.7), (" it.", 1.0, 1.3)]
