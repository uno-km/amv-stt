# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""Files of the user are neither overwritten, nor deleted, nor taken for a result."""
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from amv_stt import create_engine
from amv_stt.cli import diarize, transcribe
from amv_stt.exceptions import InferenceExecutionError
from amv_stt.models.hub import ModelHub


def make_wav(path):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\0\0" * 1600)
    return path


def result_json(*texts):
    return json.dumps({"transcription": [{"offsets": {"from": 0, "to": 100}, "text": t} for t in texts]})


@pytest.fixture
def whisper(monkeypatch):
    """A whisper engine whose program is a function: it gets the command and returns what was written where."""
    engine = create_engine("whisper", model="base", device="cpu")
    state = SimpleNamespace(engine=engine, cmd=None, json=result_json("new"), stdout="", code=0)

    def run(cmd, **kw):
        state.cmd = cmd
        if state.json is not None:
            base = cmd[len(cmd) - cmd[::-1].index("-of")] if "-of" in cmd else cmd[cmd.index("-f") + 1]
            Path(base + ".json").write_text(state.json, encoding="utf-8")
        return SimpleNamespace(returncode=state.code, stdout=state.stdout, stderr="engine log")

    monkeypatch.setattr("amv_stt.platform.process_pool.run_isolated", run)
    monkeypatch.setattr(ModelHub, "ensure_model", classmethod(lambda cls, *a, **k: "model.bin"))
    monkeypatch.setattr(engine, "_get_binary_path", lambda: "whisper-cli")
    return state


def test_a_json_file_of_the_user_next_to_the_audio_stays(whisper, tmp_path):
    audio = make_wav(tmp_path / "meeting.wav")
    mine = tmp_path / "meeting.wav.json"
    mine.write_text(result_json("old"), encoding="utf-8")

    assert whisper.engine.transcribe(str(audio)).text == "new"
    assert mine.read_text(encoding="utf-8") == result_json("old")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["meeting.wav", "meeting.wav.json"]
    assert not Path(whisper.cmd[whisper.cmd.index("-of") + 1]).parent.exists()


def test_an_old_json_file_is_not_the_result(whisper, tmp_path):
    audio = make_wav(tmp_path / "meeting.wav")
    (tmp_path / "meeting.wav.json").write_text(result_json("old"), encoding="utf-8")
    whisper.json = None

    with pytest.raises(InferenceExecutionError, match="without a result"):
        whisper.engine.transcribe(str(audio))


@pytest.mark.parametrize("output", ["{", "[]", '{"other": 1}', '{"transcription": [1]}'])
def test_unreadable_engine_output_is_an_error(whisper, tmp_path, output):
    whisper.json = output
    with pytest.raises(InferenceExecutionError, match="cannot be read"):
        whisper.engine.transcribe(str(make_wav(tmp_path / "a.wav")))


def test_output_files_of_extra_args_are_not_thrown_away(whisper, tmp_path):
    audio = str(make_wav(tmp_path / "a.wav"))
    with pytest.raises(ValueError, match="-of"):
        whisper.engine.transcribe(audio, extra_args="-osrt")
    assert whisper.cmd is None
    assert whisper.engine.transcribe(audio, extra_args=["-osrt", "-of", str(tmp_path / "keep")]).text == "new"
    assert (tmp_path / "keep.json").exists()


@pytest.mark.parametrize("module", [transcribe, diarize])
def test_output_must_not_be_the_input(module, monkeypatch, tmp_path):
    audio = make_wav(tmp_path / "a.wav")
    before = audio.read_bytes()
    monkeypatch.setattr(diarize, "ensure_diarization_installed_interactive", lambda: pytest.fail("went on"))
    monkeypatch.setattr(ModelHub, "ensure_model_interactive", classmethod(lambda cls, *a: pytest.fail("went on")))
    args = SimpleNamespace(file=str(audio), output=str(tmp_path / "." / "a.wav"))

    with pytest.raises(ValueError, match="overwritten"):
        getattr(module, f"run_{module.__name__.rsplit('.', 1)[1]}")(args)
    assert audio.read_bytes() == before


@pytest.fixture
def model_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(ModelHub, "CACHE_DIR", str(tmp_path / "models"))
    return tmp_path / "models"


def test_remove_model_takes_no_paths(model_folder, tmp_path):
    victim = tmp_path / "keep.bin"
    victim.write_bytes(b"x")
    for engine, name in (("sherpa", str(victim)), ("sherpa", "../../keep.bin"), ("whisper", "..\\x"),
                         ("sherpa", ".."), ("..", "keep.bin"), ("sherpa", "")):
        with pytest.raises(ValueError, match="not a model name"):
            ModelHub.remove_model(engine, name)
    assert victim.exists()


def test_remove_model_removes_files_and_unpacked_folders(model_folder):
    whisper_model = model_folder / "whisper" / "ggml-base.bin"
    archive = model_folder / "sherpa" / "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
    folder = model_folder / "sherpa" / "sherpa-onnx-pyannote-segmentation-3-0"
    for path in (whisper_model, archive, folder / "model.onnx"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    assert ModelHub.remove_model("whisper", "base") and not whisper_model.exists()
    assert ModelHub.remove_model("sherpa", "pyannote-segmentation-3-0")
    assert not archive.exists() and not folder.exists()
    assert ModelHub.remove_model("sherpa", "pyannote-segmentation-3-0") is False
