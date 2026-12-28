import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium } from 'playwright-core';

const url = process.env.PLAYER_URL || 'http://127.0.0.1:4173/';
const clip = resolve(process.env.PLAYER_TEST_VIDEO || '../test4.mp4');
const artifacts = process.env.PLAYER_TEST_ARTIFACTS;
const chrome = process.env.PLAYER_CHROME;
const browser = await chromium.launch({
  ...(chrome ? { executablePath: chrome } : { channel: 'chrome' }),
  headless: process.env.PLAYER_HEADED !== '1',
  args: process.env.PLAYER_HIGH_PERFORMANCE === '1' ? ['--force_high_performance_gpu'] : [],
});

async function waitForFilter(page) {
  await page.waitForFunction(() => !document.querySelector('#output').hidden ||
    document.querySelector('#status').textContent.startsWith('Filter could not run'), undefined, { timeout: 90000 });
  assert.ok(await page.locator('#output').isVisible(), await page.locator('#status').textContent());
}

async function hasPicture(locator) {
  const screenshot = await locator.screenshot();
  return locator.page().evaluate(async (image) => {
    const source = new Image();
    source.src = `data:image/png;base64,${image}`;
    await source.decode();
    const probe = document.createElement('canvas');
    probe.width = 32;
    probe.height = 24;
    const context = probe.getContext('2d');
    context.drawImage(source, 0, 0, probe.width, probe.height);
    return context.getImageData(0, 0, probe.width, probe.height).data.some((value, i) => i % 4 !== 3 && value > 12);
  }, screenshot.toString('base64'));
}

try {
  const page = await browser.newPage({ viewport: { width: 1360, height: 900 } });
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
  await page.goto(url);
  const gpu = await page.evaluate(async () => {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    return adapter ? { vendor: adapter.info?.vendor, description: adapter.info?.description,
      architecture: adapter.info?.architecture, fallback: adapter.info?.isFallbackAdapter } : null;
  });
  assert.ok(gpu, 'Chromium must expose a WebGPU adapter for the filter test');
  console.log('Chromium adapter:', gpu);

  // Verify Cardinal Red & Gold theme, folder media library thumbnails, and taskbar resource overlay.
  const themeTokens = await page.evaluate(() => {
    const styles = getComputedStyle(document.documentElement);
    return {
      cardinal: styles.getPropertyValue('--cardinal').trim().toLowerCase(),
      gold: styles.getPropertyValue('--gold').trim().toLowerCase(),
    };
  });
  assert.equal(themeTokens.cardinal, '#9e1b32');
  assert.equal(themeTokens.gold, '#d4af37');

  // Start in Side by side view (default) and verify taskbar view switcher exists.
  assert.equal(await page.locator('#view-sbs').getAttribute('aria-pressed'), 'true');
  assert.equal(await page.locator('#view-split').getAttribute('aria-pressed'), 'false');

  await page.waitForFunction(() => document.querySelectorAll('#media-list .media-item').length > 0, undefined, { timeout: 15000 });
  await page.waitForFunction(() => document.querySelectorAll('#media-list .media-thumb img').length > 0, undefined, { timeout: 25000 });
  const thumbCount = await page.locator('#media-list .media-thumb img').count();
  console.log('Folder media thumbnails generated:', thumbCount);

  const hudToggle = page.locator('#hud-toggle');
  await hudToggle.click();
  await page.waitForFunction(() => !document.querySelector('#resource-hud').hidden &&
    document.querySelector('#hud-cpu').textContent.includes('%'), undefined, { timeout: 10000 });
  assert.equal(await hudToggle.getAttribute('aria-pressed'), 'true');
  const hudSnapshot = await page.evaluate(() => ({
    fps: document.querySelector('#hud-fps').textContent,
    res: document.querySelector('#hud-res').textContent,
    cpu: document.querySelector('#hud-cpu').textContent,
    gpu: document.querySelector('#hud-gpu').textContent,
    ram: document.querySelector('#hud-ram').textContent,
  }));
  console.log('Overlay telemetry active:', hudSnapshot);

  await page.locator('#file').setInputFiles(clip);

  await waitForFilter(page);
  assert.ok(await hasPicture(page.locator('#output')), 'The first filtered frame must contain visible pixels');
  const sizes = await page.evaluate(() => {
    const video = document.querySelector('#video');
    const canvas = document.querySelector('#output');
    return { source: [video.videoWidth, video.videoHeight], output: [canvas.width, canvas.height] };
  });
  assert.ok(sizes.output[0] > sizes.source[0] && sizes.output[1] > sizes.source[1], JSON.stringify(sizes));
  console.log('Default upscale output:', sizes);
  await page.getByRole('button', { name: 'Play', exact: true }).click();
  await page.waitForFunction(() => document.querySelector('#video').currentTime > 1.0);
  await page.getByRole('button', { name: 'Pause', exact: true }).click();
  await page.getByRole('button', { name: 'Mute', exact: true }).click();
  assert.equal(await page.locator('#video').evaluate((node) => node.muted), true);

  const upscale = page.getByRole('switch', { name: 'Enable upscale' });
  await upscale.uncheck();
  assert.equal(await page.locator('#output').isVisible(), false);
  await page.locator('#seek').evaluate((input) => {
    input.value = 5.2;
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
  });
  await page.waitForFunction(() => {
    const video = document.querySelector('#video');
    return !video.seeking && Math.abs(video.currentTime - 5.2) < 0.1;
  });
  const modeOptions = await page.locator('#mode option').allTextContents();
  assert.deepEqual(modeOptions, [
    'Movie · FSRCNNX',
    'Old / Compressed · Deblock + RAVU',
    'HD Movie · Detail & Clarity',
    'Animation',
  ]);
  const original = await page.locator('#stage').screenshot();
  await page.locator('#mode').selectOption('old-compressed');
  await upscale.check();
  await waitForFilter(page);
  const filteredOld = await page.locator('#stage').screenshot();
  assert.ok(!original.equals(filteredOld), 'Old / Compressed · Deblock + RAVU should change the pixels');
  await page.locator('#mode').selectOption('hd-detail');
  await waitForFilter(page);
  await page.locator('#mode').selectOption('movie-fsrcnnx');
  await waitForFilter(page);
  const filtered = await page.locator('#stage').screenshot();
  assert.ok(!original.equals(filtered), 'Movie · FSRCNNX should change the pixels of the paused frame');
  await page.getByRole('slider', { name: 'Filter strength' }).fill('80');
  assert.equal(await page.locator('#strength-value').textContent(), '80%');
  await page.getByRole('slider', { name: 'Film grain' }).fill('8');
  assert.equal(await page.locator('#grain-value').textContent(), '0.8%');
  await page.getByRole('switch', { name: 'Darken lines' }).check();
  await page.getByRole('switch', { name: 'Thin lines' }).check();
  await page.getByRole('switch', { name: 'Compare with original' }).check();
  if (artifacts) {
    await mkdir(artifacts, { recursive: true });
    await page.waitForTimeout(300);
    await page.screenshot({ path: resolve(artifacts, 'view-sbs.png'), fullPage: true });
  }
  // Switch to Split cinema view in taskbar to verify split divider overlay and bottom media strip.
  await page.locator('#view-split').click();
  assert.equal(await page.locator('#app-layout').getAttribute('data-view'), 'split');
  assert.ok(await page.locator('#split-overlay').isVisible());
  assert.ok(await page.locator('#media-list').isVisible());
  await page.getByRole('slider', { name: 'Comparison divider' }).fill('62');
  assert.equal(await page.locator('#split').inputValue(), '62');
  if (artifacts) {
    await page.waitForTimeout(300);
    await page.screenshot({ path: resolve(artifacts, 'view-split.png'), fullPage: true });
    await page.locator('#stage').screenshot({ path: resolve(artifacts, 'player-webgpu-split.png') });
  }
  await hudToggle.click();
  assert.equal(await page.locator('#resource-hud').isHidden(), true);
  await hudToggle.click();
  assert.equal(await page.locator('#resource-hud').isHidden(), false);
  // Switch back to Side by side view with Filters open for remaining controls checks.
  await page.locator('#view-sbs').click();
  await upscale.uncheck();
  assert.equal(await page.locator('#mode').inputValue(), 'movie-fsrcnnx');
  assert.equal(await page.locator('#strength').inputValue(), '80');
  await upscale.check();
  await waitForFilter(page);
  await page.getByRole('switch', { name: 'Compare with original' }).uncheck();
  await page.locator('#resolution').selectOption('2160');
  await waitForFilter(page);
  await page.getByRole('switch', { name: 'Bilateral denoise' }).check();
  await waitForFilter(page);
  assert.ok(await hasPicture(page.locator('#output')), '4K with denoise must preserve the picture');
  const start = await page.locator('#video').evaluate((node) => node.currentTime);
  await page.getByRole('button', { name: 'Play', exact: true }).click();
  await page.waitForFunction((time) => document.querySelector('#video').currentTime >= time + 5, start);
  await page.getByRole('button', { name: 'Pause', exact: true }).click();
  assert.ok(await page.locator('#output').isVisible(), await page.locator('#status').textContent());
  assert.ok(Number(await page.locator('#processed').textContent()) > 2, '4K denoise must process moving video');
  assert.ok(await hasPicture(page.locator('#output')), '4K denoise must keep presenting a picture');
  if (existsSync(resolve('../models/ArtCNN_C4F16_DS.glsl'))) {
    await upscale.uncheck();
    await page.locator('#mode').selectOption('animation');
    await page.locator('#denoise').uncheck();
    await upscale.check();
    await waitForFilter(page);
    const clean = await page.locator('#stage').screenshot();
    await page.getByRole('switch', { name: 'Edge clarity' }).check();
    await page.getByRole('switch', { name: 'Vivid SDR color' }).check();
    await page.waitForFunction(() => Number(document.querySelector('#processed').textContent) > 1);
    const finished = await page.locator('#stage').screenshot();
    assert.ok(!clean.equals(finished), 'Finishing controls must change the rendered picture');
    assert.ok(await hasPicture(page.locator('#output')), 'Animation preset with finishing must show a picture');
    console.log('Passed Animation preset and the edge clarity and SDR color controls.');
  }
  assert.deepEqual(errors, []);
  await page.close();

  const fallback = await browser.newPage();
  await fallback.addInitScript(() => Object.defineProperty(navigator, 'gpu', { value: undefined }));
  await fallback.goto(url);
  await fallback.locator('#file').setInputFiles(clip);
  await fallback.getByRole('button', { name: 'Play', exact: true }).click();
  await fallback.waitForFunction(() => document.querySelector('#video').currentTime > 0.25);
  assert.equal(await fallback.locator('#output').isVisible(), false);
  console.log('Passed local open, upscale, playback, mute, seek, A+A UL, toggles, same-frame split, 4K bilateral denoise, and no-GPU fallback.');

  const broken = await browser.newPage();
  await broken.addInitScript(() => {
    const writeTexture = GPUQueue.prototype.writeTexture;
    GPUQueue.prototype.copyExternalImageToTexture = () => {};
    window.decodedUploads = 0;
    GPUQueue.prototype.writeTexture = function (...args) {
      window.decodedUploads += 1;
      if (!window.blockDecodedUpload) return writeTexture.apply(this, args);
    };
    HTMLVideoElement.prototype.requestVideoFrameCallback = () => 1;
  });
  await broken.goto(url);
  await broken.locator('#file').setInputFiles(clip);
  await waitForFilter(broken);
  assert.ok(await broken.evaluate(() => window.decodedUploads > 0), 'A blank direct upload must trigger decoded upload');
  assert.ok(await hasPicture(broken.locator('#output')), 'The compatibility upload must restore visible video');
  await broken.getByRole('button', { name: 'Play', exact: true }).click();
  await broken.waitForFunction(() => Number(document.querySelector('#output').dataset.frameTime) > 0.25);
  assert.ok(await hasPicture(broken.locator('#output')), 'Frames must advance without a video frame callback');
  await broken.getByRole('button', { name: 'Pause', exact: true }).click();
  const brokenUpscale = broken.getByRole('switch', { name: 'Enable upscale' });
  await brokenUpscale.uncheck();
  await broken.evaluate(() => { window.blockDecodedUpload = true; });
  await brokenUpscale.check();
  await broken.waitForFunction(() => document.querySelector('#status').textContent.includes('blank frame'));
  assert.equal(await broken.locator('#output').isVisible(), false);
  assert.ok(await hasPicture(broken.locator('#video')), 'Original picture must remain visible when both uploads fail');
  await broken.getByRole('button', { name: 'Play', exact: true }).click();
  await broken.waitForFunction((time) => document.querySelector('#video').currentTime > time + 0.25,
    await broken.locator('#video').evaluate((node) => node.currentTime));
  console.log('Passed silent blank GPU upload recovery, missing frame callbacks, and original playback after failed recovery.');
} finally {
  await browser.close();
}
