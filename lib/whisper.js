/**
 * Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 OR Commercial-License
 */
/**
 * WhisperEngine for Node.js - wraps whisper.cpp via spawn or amv-stt CLI
 */

const { Engine } = require('./engine');
const { runCli } = require('./python');

class WhisperEngine extends Engine {
  constructor(config = {}) {
    super(config);
    this.model = config.model || 'base';
    this.lang = config.lang || 'ko';
    this.threads = config.threads || null;
    this.device = config.device || 'auto';
  }

  async transcribe(audioPath, options = {}) {
    const device = options.device || this.device || 'auto';
    const model = options.model || this.model || 'base';
    const lang = options.lang || this.lang || 'ko';
    const threads = options.threads || this.threads;

    const args = ['transcribe', '--engine', 'whisper', '--model', model, '--lang', lang, '--device', device];
    if (threads) {
      args.push('--threads', String(threads));
    }
    return runCli('whisper transcription', args, audioPath, lang);
  }

  getInfo() {
    return {
      name: 'whisper.cpp (Node.js)',
      model: this.model,
      language: this.lang,
      threads: this.threads,
      device: this.device,
    };
  }
}

module.exports = { WhisperEngine };
