"""Bengali is a generation option for OmniVoice and Whisper transcription, not other TTS engines."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from backend.backends import get_tts_model_configs
from backend.models import (
    CaptureRetranscribeRequest,
    GenerationRequest,
    SpeakRequest,
    TranscriptionRequest,
    VoiceProfileCreate,
)
from backend.services.engine_capabilities import build_engine_capabilities, check_generation_controls

REPO = Path(__file__).resolve().parents[2]


def test_bengali_is_an_omnivoice_only_tts_option():
    data = GenerationRequest(profile_id="profile", text="নমস্কার।", language="bn")
    engines = {
        config.engine for config in get_tts_model_configs() if data.language in config.languages
    }
    assert engines == {"omnivoice"}

    controls = dict(
        model_size=None,
        language=data.language,
        instruct=None,
        personality=False,
        profile=SimpleNamespace(personality=None),
    )
    check_generation_controls(engine="omnivoice", **controls)

    for other_engine, size in (
        ("qwen", "1.7B"),
        ("qwen_custom_voice", "1.7B"),
        ("qwen_voice_design", "1.7B"),
        ("luxtts", None),
        ("chatterbox", None),
        ("chatterbox_turbo", None),
        ("tada", "1B"),
        ("tada", "3B"),
        ("kokoro", None),
    ):
        with pytest.raises(ValueError, match="can't speak language 'bn'"):
            check_generation_controls(
                engine=other_engine,
                model_size=size,
                language=data.language,
                instruct=None,
                personality=False,
                profile=SimpleNamespace(personality=None),
            )


def test_bengali_is_accepted_by_profile_transcription_and_speak_schemas():
    assert VoiceProfileCreate(name="Bengali", language="bn").language == "bn"
    assert TranscriptionRequest(language="bn").language == "bn"
    assert CaptureRetranscribeRequest(language="bn").language == "bn"
    assert SpeakRequest(text="নমস্কার।", language="bn").language == "bn"

    with pytest.raises(ValidationError):
        VoiceProfileCreate(name="Invalid", language="xx")
    with pytest.raises(ValidationError):
        TranscriptionRequest(language="xx")
    with pytest.raises(ValidationError):
        CaptureRetranscribeRequest(language="xx")
    with pytest.raises(ValidationError):
        SpeakRequest(text="Hello.", language="xx")


def test_omnivoice_passes_bn_straight_through():
    pytest.importorskip("torch")
    from backend.backends.omnivoice_backend import LANGUAGE_CODE_OVERRIDES

    assert LANGUAGE_CODE_OVERRIDES.get("bn", "bn") == "bn"


def test_frontend_engine_languages_match_server():
    source = (REPO / "app/src/lib/constants/languages.ts").read_text(encoding="utf-8")
    block = source.split("export const ENGINE_LANGUAGES", 1)[1].split("} as const;", 1)[0]
    app = {
        engine: set(re.findall(r"'([a-z]{2})'", body))
        for engine, body in re.findall(r"(\w+): \[([^\]]*)\]", block)
    }
    for entry in build_engine_capabilities():
        server = set().union(*(m["languages"] for m in entry["models"]))
        assert app[entry["engine"]] == server, entry["engine"]
