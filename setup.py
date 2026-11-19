# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
from setuptools import find_packages, setup

setup(
    name="amv-stt",
    version="3.0.1",
    description="Android on-device STT framework for Termux - whisper.cpp, vosk, sherpa-onnx unified",
    author="Eunho Kim (@uno-km)",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "cffi>=1.15.0",
        "srt>=3.5.0",
    ],
    extras_require={
        "dev": ["pytest", "ruff", "mypy"]
    },
    entry_points={
        "console_scripts": [
            "amv-stt = amv_stt.cli.main:main",
            "amv-stt-install = amv_stt.platform.installer:main",
        ]
    }
)
