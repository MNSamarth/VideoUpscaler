import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('.', import.meta.url));
const url = 'http://127.0.0.1:4173/';
const roots = [process.env.ProgramFiles, process.env['ProgramFiles(x86)'], process.env.LOCALAPPDATA].filter(Boolean);
const browser = roots.flatMap((location) => [
  join(location, 'Google', 'Chrome', 'Application', 'chrome.exe'),
  join(location, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
]).find(existsSync);

async function isPlayerReady() {
  try {
    const response = await fetch(url, { signal: AbortSignal.timeout(1000) });
    return response.ok && (await response.text()).includes('<title>Video Upscaler</title>');
  } catch {
    return false;
  }
}

function openPlayer() {
  if (!browser) {
    console.log(`Open ${url} in a WebGPU-capable browser.`);
    return;
  }
  const window = spawn(browser, [
    `--user-data-dir=${join(root, '.browser-profile')}`,
    '--force_high_performance_gpu',
    '--no-first-run',
    `--app=${url}`,
  ], { detached: true, stdio: 'ignore' });
  window.on('error', (error) => console.error(`Could not open the player window: ${error.message}. Open ${url}.`));
  window.unref();
}

if (await isPlayerReady()) {
  openPlayer();
} else {
  const server = spawn(process.execPath, [join(root, 'node_modules', 'vite', 'bin', 'vite.js'),
    'preview', '--host', '127.0.0.1', '--port', '4173', '--strictPort'], { cwd: root, stdio: 'inherit' });
  const stopped = new Promise((resolve) => {
    server.once('error', (error) => { console.error(error.message); resolve(1); });
    server.once('exit', (code) => resolve(code ?? 0));
  });
  process.on('SIGINT', () => server.kill());
  process.on('SIGTERM', () => server.kill());
  for (let attempt = 0; attempt < 30; attempt++) {
    if (await isPlayerReady()) {
      openPlayer();
      break;
    }
    if (server.exitCode !== null) break;
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  process.exitCode = await stopped;
}
