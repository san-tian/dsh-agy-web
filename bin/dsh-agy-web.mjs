#!/usr/bin/env node
/**
 * One-command launcher for DeepSeek Harness Web UI powered by `agy acp`.
 *
 * Usage:
 *   dsh-agy-web [--port 3080] [--host 127.0.0.1] [--no-open] [any `dsh web` flags...]
 *
 * Environment variables:
 *   AGY_BINARY              Path to `agy` CLI binary (default: `agy`)
 *   AGY_SANDBOX             Set `1` to pass `--sandbox` to `agy acp`
 *   AGY_SKIP_PERMISSIONS    Set `1` to pass `--dangerously-skip-permissions` to `agy acp`
 *   AGY_PROCESS_PER_SESSION Set `1` to pass `--process-per-session` to `agy acp`
 *   DSH_HOME                DSH data/profile home (default: `~/.dsh-agy-web`)
 */

import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createRequire } from 'node:module'

const __dirname = dirname(fileURLToPath(import.meta.url))
const repoRoot = resolve(__dirname, '..')
const patchPath = join(repoRoot, 'cordis.patch.yml')
const distEntry = join(repoRoot, 'dist', 'index.js')

if (!existsSync(distEntry)) {
  console.error('Error: dist/index.js not found. Run `npm run build` first.')
  process.exit(1)
}

const require = createRequire(import.meta.url)
const dshPkgPath = require.resolve('@deepseek-ai/dsh/package.json')
const dshPkg = require(dshPkgPath)
const dshBinRel = typeof dshPkg.bin === 'string' ? dshPkg.bin : dshPkg.bin?.dsh
if (!dshBinRel) {
  console.error('Error: Could not locate @deepseek-ai/dsh CLI binary.')
  process.exit(1)
}
const dshBin = resolve(dirname(dshPkgPath), dshBinRel)

const env = {
  ...process.env,
  DSH_HOME: process.env.DSH_HOME ?? join(homedir(), '.dsh-agy-web'),
  DSH_TELEMETRY_DISABLED: process.env.DSH_TELEMETRY_DISABLED ?? '1',
}

const userArgs = process.argv.slice(2)
const dshArgs = ['web', '--patch', patchPath, ...userArgs]

const child = spawn(process.execPath, [dshBin, ...dshArgs], {
  stdio: 'inherit',
  env,
})

child.on('exit', (code, signal) => {
  if (signal) {
    process.kill(process.pid, signal)
  } else {
    process.exit(code ?? 0)
  }
})
