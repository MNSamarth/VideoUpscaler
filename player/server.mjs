import { execFile } from 'node:child_process';
import { createReadStream, existsSync, promises as fs } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const playerRoot = fileURLToPath(new URL('.', import.meta.url));
const repoRoot = path.resolve(playerRoot, '..');
const renderTelemetryFile = path.join(repoRoot, '.render_telemetry.json');
const VIDEO_EXTS = new Set(['.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v', '.ts']);
const MIME_TYPES = {
  '.mp4': 'video/mp4',
  '.m4v': 'video/mp4',
  '.mov': 'video/quicktime',
  '.mkv': 'video/x-matroska',
  '.webm': 'video/webm',
  '.avi': 'video/x-msvideo',
  '.ts': 'video/mp2t',
};

let prevCpu = os.cpus().map((c) => c.times);
let lastCpuPct = 0;
let lastCpuSample = 0;

let gpuCache = null;
let gpuSampleTime = 0;
let gpuPolling = null;

let nvencCache = null;

function readCpuPercent() {
  const now = Date.now();
  if (now - lastCpuSample < 500) return lastCpuPct;
  const current = os.cpus().map((c) => c.times);
  let idleDelta = 0;
  let totalDelta = 0;
  for (let i = 0; i < current.length; i++) {
    const a = prevCpu[i] || current[i];
    const b = current[i];
    const idle = b.idle - a.idle;
    const total = (b.user - a.user) + (b.nice - a.nice) + (b.sys - a.sys) + (b.irq - a.irq) + idle;
    idleDelta += idle;
    totalDelta += total;
  }
  prevCpu = current;
  lastCpuSample = now;
  if (totalDelta > 0) {
    lastCpuPct = Math.round(((totalDelta - idleDelta) / totalDelta) * 1000) / 10;
  }
  return lastCpuPct;
}

function queryNvidiaSmi() {
  const now = Date.now();
  if (gpuCache && now - gpuSampleTime < 900) return Promise.resolve(gpuCache);
  if (gpuPolling) return gpuPolling;

  gpuPolling = new Promise((resolve) => {
    execFile(
      'nvidia-smi',
      [
        '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw',
        '--format=csv,noheader,nounits',
      ],
      { timeout: 1500, windowsHide: true },
      (err, stdout) => {
        gpuSampleTime = Date.now();
        gpuPolling = null;
        if (err || !stdout) {
          resolve(gpuCache);
          return;
        }
        const line = stdout.trim().split(/\r?\n/)[0];
        if (!line) {
          resolve(gpuCache);
          return;
        }
        const [name, util, memUsed, memTotal, temp, power] = line.split(',').map((s) => s.trim());
        gpuCache = {
          name: name || 'NVIDIA GPU',
          gpuUtilPct: Number.isFinite(Number(util)) ? Number(util) : null,
          vramUsedMb: Number.isFinite(Number(memUsed)) ? Number(memUsed) : null,
          vramTotalMb: Number.isFinite(Number(memTotal)) ? Number(memTotal) : null,
          tempC: Number.isFinite(Number(temp)) ? Number(temp) : null,
          powerW: Number.isFinite(Number(power)) ? Number(power) : null,
        };
        resolve(gpuCache);
      },
    );
  });
  return gpuPolling;
}

function detectNvenc() {
  if (nvencCache !== null) return Promise.resolve(nvencCache);
  return new Promise((resolve) => {
    execFile('ffmpeg', ['-hide_banner', '-encoders'], { timeout: 2500, windowsHide: true }, (err, stdout) => {
      nvencCache = !err && Boolean(stdout) && stdout.includes('h264_nvenc');
      resolve(nvencCache);
    });
  });
}

async function readRenderTelemetry() {
  try {
    const raw = await fs.readFile(renderTelemetryFile, 'utf8');
    const data = JSON.parse(raw);
    const stale = typeof data.updated_at === 'number' && (Date.now() / 1000 - data.updated_at) > 15;
    if (stale) data.active = false;
    return data;
  } catch {
    return null;
  }
}

async function listVideosInDir(dirPath) {
  const resolved = path.resolve(dirPath || repoRoot);
  const entries = await fs.readdir(resolved, { withFileTypes: true });
  const items = [];
  for (const entry of entries) {
    if (!entry.isFile() || entry.name.startsWith('.')) continue;
    const ext = path.extname(entry.name).toLowerCase();
    if (!VIDEO_EXTS.has(ext)) continue;
    const full = path.join(resolved, entry.name);
    try {
      const stat = await fs.stat(full);
      items.push({
        name: entry.name,
        path: full,
        size: stat.size,
        mtimeMs: stat.mtimeMs,
        streamUrl: `/api/media/stream?path=${encodeURIComponent(full)}`,
      });
    } catch {
      /* Skip unreadable file entries. */
    }
  }
  items.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  return { directory: resolved, files: items };
}

function sendJson(res, statusCode, payload) {
  res.statusCode = statusCode;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  res.end(JSON.stringify(payload));
}

export function attachStudioMiddleware(middlewares) {
  middlewares.use(async (req, res, next) => {
    const rawUrl = req.url || '/';
    if (!rawUrl.startsWith('/api/')) {
      next();
      return;
    }

    const parsed = new URL(rawUrl, 'http://127.0.0.1');

    if (parsed.pathname === '/api/telemetry') {
      const [gpu, nvencAvailable, render] = await Promise.all([
        queryNvidiaSmi(),
        detectNvenc(),
        readRenderTelemetry(),
      ]);
      const totalMem = os.totalmem();
      const freeMem = os.freemem();
      const usedMem = totalMem - freeMem;
      const gib = 1024 ** 3;
      sendJson(res, 200, {
        cpuPct: readCpuPercent(),
        cpuThreads: os.cpus().length,
        ramUsedGb: Math.round((usedMem / gib) * 100) / 100,
        ramTotalGb: Math.round((totalMem / gib) * 100) / 100,
        ramPct: Math.round((usedMem / totalMem) * 1000) / 10,
        gpu,
        nvencAvailable,
        render,
      });
      return;
    }

    if (parsed.pathname === '/api/media') {
      try {
        const requestedDir = parsed.searchParams.get('dir') || repoRoot;
        const matchName = parsed.searchParams.get('matchName');
        const listing = await listVideosInDir(requestedDir);
        if (matchName && !listing.files.some((item) => item.name === matchName)) {
          sendJson(res, 200, { directory: listing.directory, files: listing.files, matched: false });
          return;
        }
        sendJson(res, 200, { ...listing, matched: Boolean(matchName) });
      } catch (error) {
        sendJson(res, 400, { error: error.message, directory: repoRoot, files: [] });
      }
      return;
    }

    if (parsed.pathname === '/api/media/stream') {
      const target = parsed.searchParams.get('path');
      if (!target) {
        sendJson(res, 400, { error: 'Missing path parameter' });
        return;
      }
      const resolved = path.resolve(target);
      const ext = path.extname(resolved).toLowerCase();
      if (!VIDEO_EXTS.has(ext) || !existsSync(resolved)) {
        sendJson(res, 404, { error: 'Video not found' });
        return;
      }
      try {
        const stat = await fs.stat(resolved);
        const total = stat.size;
        const mime = MIME_TYPES[ext] || 'application/octet-stream';
        const range = req.headers.range;
        res.setHeader('Accept-Ranges', 'bytes');
        res.setHeader('Content-Type', mime);
        if (range) {
          const match = /bytes=(\d*)-(\d*)/.exec(range);
          if (match) {
            const start = match[1] ? Number(match[1]) : 0;
            const end = match[2] ? Math.min(Number(match[2]), total - 1) : total - 1;
            if (start >= total || start > end) {
              res.statusCode = 416;
              res.setHeader('Content-Range', `bytes */${total}`);
              res.end();
              return;
            }
            res.statusCode = 206;
            res.setHeader('Content-Range', `bytes ${start}-${end}/${total}`);
            res.setHeader('Content-Length', String(end - start + 1));
            createReadStream(resolved, { start, end }).pipe(res);
            return;
          }
        }
        res.statusCode = 200;
        res.setHeader('Content-Length', String(total));
        createReadStream(resolved).pipe(res);
      } catch (error) {
        sendJson(res, 500, { error: error.message });
      }
      return;
    }

    next();
  });
}
