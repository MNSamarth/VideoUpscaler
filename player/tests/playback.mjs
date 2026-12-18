import assert from 'node:assert/strict';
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
  await page.locator('#file').setInputFiles(clip);

  async function waitForFilter() {
    await page.waitForFunction(() => !document.querySelector('#output').hidden ||
      document.querySelector('#status').textContent.startsWith('Filter could not run'), undefined, { timeout: 90000 });
    assert.ok(await page.locator('#output').isVisible(), await page.locator('#status').textContent());
  }

  await waitForFilter();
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
  const original = await page.locator('#stage').screenshot();
  await page.locator('#mode').selectOption('quality');
  await upscale.check();
  await waitForFilter();
  const filtered = await page.locator('#stage').screenshot();
  assert.ok(!original.equals(filtered), 'A+A UL should change the pixels of the paused frame');
  await page.getByRole('slider', { name: 'Filter strength' }).fill('80');
  assert.equal(await page.locator('#strength-value').textContent(), '80%');
  await page.getByRole('switch', { name: 'Darken lines' }).check();
  await page.getByRole('switch', { name: 'Thin lines' }).check();
  await page.getByRole('switch', { name: 'Compare with original' }).check();
  assert.ok(await page.locator('#split-overlay').isVisible());
  await page.getByRole('slider', { name: 'Comparison divider' }).fill('62');
  assert.equal(await page.locator('#split').inputValue(), '62');
  if (artifacts) {
    await mkdir(artifacts, { recursive: true });
    await page.screenshot({ path: resolve(artifacts, 'player-webgpu-review.png'), fullPage: true });
    await page.locator('#stage').screenshot({ path: resolve(artifacts, 'player-webgpu-split.png') });
  }
  await upscale.uncheck();
  assert.equal(await page.locator('#mode').inputValue(), 'quality');
  assert.equal(await page.locator('#strength').inputValue(), '80');
  await upscale.check();
  await waitForFilter();
  await page.getByRole('switch', { name: 'Bilateral denoise' }).check();
  await waitForFilter();
  assert.deepEqual(errors, []);

  const fallback = await browser.newPage();
  await fallback.addInitScript(() => Object.defineProperty(navigator, 'gpu', { value: undefined }));
  await fallback.goto(url);
  await fallback.locator('#file').setInputFiles(clip);
  await fallback.getByRole('button', { name: 'Play', exact: true }).click();
  await fallback.waitForFunction(() => document.querySelector('#video').currentTime > 0.25);
  assert.equal(await fallback.locator('#output').isVisible(), false);
  console.log('Passed local open, upscale, playback, mute, seek, A+A UL, toggles, same-frame split, and no-GPU fallback.');
} finally {
  await browser.close();
}
