/**
 * Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 OR Commercial-License
 */
/**
 * SherpaEngine for Node.js - Non-Autoregressive SenseVoice STT & Neural Diarization
 */

const { Engine } = require('./engine');
const { runCli } = require('./python');

class SherpaEngine extends Engine {
  constructor(config = {}) {
    super(config);
    this.model = config.model || 'sensevoice-small-int8';
    this.lang = config.lang || 'ko';
    this.threads = config.threads || 4;
  }

  async transcribe(audioPath, options = {}) {
    const args = ['transcribe', '--engine', 'sherpa', '--model', this.model, '--lang', this.lang];
    return runCli('Sherpa transcription', args, audioPath, this.lang);
  }

  async diarize(audioPath, numSpeakers = 2) {
    const args = ['diarize', '--engine', 'sherpa', '--speakers', String(numSpeakers)];
    return runCli('Sherpa diarization', args, audioPath, this.lang);
  }

  getInfo() {
    return {
      name: 'Sherpa-ONNX (Node.js)',
      model: this.model,
      language: this.lang,
      threads: this.threads
    };
  }
}

module.exports = { SherpaEngine };
