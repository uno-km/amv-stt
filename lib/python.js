/**
 * Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 OR Commercial-License
 */
/**
 * The one place that finds Python and runs the amv-stt command line with it.
 */

const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');
const { TranscriptResult, Segment } = require('./engine');

function findPython() {
  // A PYTHON that does not work is reported by the caller, not replaced by another one
  if (process.env.PYTHON) return process.env.PYTHON;
  const windows = process.platform === 'win32';
  const names = windows ? ['python', 'python3'] : ['python3', 'python'];
  const dirs = (process.env.PATH || '').split(path.delimiter).filter(Boolean);
  const found = names.find((name) => dirs.some((dir) => fs.existsSync(path.join(dir, windows ? `${name}.exe` : name))));
  if (found) return dirs.map((dir) => path.join(dir, windows ? `${found}.exe` : found)).find((file) => fs.existsSync(file));
  // Started without the PATH of Termux, for example by a service. The first in PATH, a virtual environment, goes before.
  const termux = ['/data/data/com.termux/files/usr/bin/python3', '/data/data/com.termux/files/usr/bin/python'];
  return termux.find((file) => fs.existsSync(file)) || names[0];
}

/** Run a command with `--format json` and turn its output into a TranscriptResult. */
function runCli(label, args, audioPath, lang) {
  return new Promise((resolve, reject) => {
    const python = findPython();
    // After "--" a path that starts with "-" stays a path
    const proc = spawn(python, ['-m', 'amv_stt.cli.main', ...args, '--format', 'json', '--', audioPath], {
      env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
    });
    let stdout = '';
    let stderr = '';
    proc.stdout.setEncoding('utf8');
    proc.stderr.setEncoding('utf8');
    proc.stdout.on('data', (d) => { stdout += d; });
    proc.stderr.on('data', (d) => { stderr += d; });

    proc.on('error', (err) => reject(new Error(`${label} failed: cannot run Python '${python}': ${err.message}`)));
    proc.on('close', (code) => {
      if (code !== 0) {
        return reject(new Error(`${label} failed (code ${code}): ${stderr}`));
      }
      try {
        const parsed = JSON.parse(stdout);
        const segments = (parsed.segments || []).map(
          s => new Segment(s.start, s.end, s.text, s.speaker, s.confidence)
        );
        resolve(new TranscriptResult(parsed.text, segments, parsed.language || lang, parsed.duration));
      } catch (e) {
        reject(new Error(`${label} failed: the output is not a result (${e.message}): ${stdout.slice(0, 500)}${stderr}`));
      }
    });
  });
}

module.exports = { findPython, runCli };
