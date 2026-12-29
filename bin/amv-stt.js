#!/usr/bin/env node
/**
 * Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 OR Commercial-License
 */
/**
 * AMEVA Standard Node.js CLI Runner for amv_stt.
 * Automatically resolves Python 3 environment and dispatches to python -m amv_stt.
 */
const { spawn } = require('child_process');
const { findPython } = require('../lib/python');

const pythonBin = findPython();
const args = ['-m', 'amv_stt.platform.installer', ...process.argv.slice(2)];

const child = spawn(pythonBin, args, {
  stdio: 'inherit',
  env: process.env
});

child.on('error', (err) => {
  console.error(`[${'amv_stt'}] Failed to spawn python process (${pythonBin}):`, err.message);
  process.exit(1);
});

child.on('exit', (code, signal) => {
  if (signal) {
    process.kill(process.pid, signal);
  } else {
    process.exit(code || 0);
  }
});
