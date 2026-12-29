/**
 * Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 OR Commercial-License
 */
/**
 * HybridEngine for Node.js - Vosk X-Vector Diarization + Whisper STT
 */

const { Engine } = require('./engine');
const { runCli } = require('./python');

class HybridEngine extends Engine {
  constructor(config = {}) {
    super(config);
    this.model = config.model || 'base';
    this.lang = config.lang || 'ko';
    this.numSpeakers = config.numSpeakers || 2;
  }

  async transcribe(audioPath, options = {}) {
    return this.diarize(audioPath, this.numSpeakers);
  }

  async diarize(audioPath, numSpeakers = 2) {
    const args = [
      'diarize',
      '--speakers', String(numSpeakers),
      '--lang', this.lang,
      ...(this.config.model ? ['--model', this.config.model] : []),
    ];
    return runCli('Hybrid diarization', args, audioPath, this.lang);
  }

  getInfo() {
    return {
      name: 'Hybrid Neural Diarizer + Whisper (Node.js)',
      model: this.model,
      language: this.lang,
      numSpeakers: this.numSpeakers
    };
  }
}

module.exports = { HybridEngine };
