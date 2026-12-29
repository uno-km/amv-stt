# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
import tempfile

import pytest


@pytest.fixture
def sample_audio_path():
    return "dummy_audio.mp3"

@pytest.fixture
def sample_wav_path():
    return "dummy_audio.wav"

@pytest.fixture
def tmp_output_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture(autouse=True)
def no_connection_to_other_computers(monkeypatch):
    """A test that forgets to replace a download would fetch a model of hundreds of megabytes."""
    import socket
    real = socket.socket.connect

    def connect(self, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise OSError(f"This test tried to connect to {address[0]}; tests must work without a network.")
        return real(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
