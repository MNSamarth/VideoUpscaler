import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium } from 'playwright-core';

const url = process.env.PLAYER_URL || 'http://127.0.0.1:4173/';
const artifacts = resolve(process.env.PLAYER_TEST_ARTIFACTS || 'quality-results');
const low = process.env.PLAYER_QUALITY_LOW;
const master = process.env.PLAYER_QUALITY_MASTER;
const full = resolve(process.env.PLAYER_TEST_VIDEO || '../test4.mp4');
if (!low || !master) throw new Error('Set PLAYER_QUALITY_LOW and PLAYER_QUALITY_MASTER to matched local files.');
await mkdir(artifacts, { recursive: true });

const browser = await chromium.launch({
  channel: 'chrome',
  args: process.env.PLAYER_HIGH_PERFORMANCE === '1' ? ['--force_high_performance_gpu'] : [],
});

try {
  const page = await browser.newPage({ viewport: { width: 1870, height: 1300 } });
  await page.goto(url);
  const adapter = await page.evaluate(async () => {
    const gpu = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    return gpu?.info.vendor;
  });
  assert.ok(adapter, 'A hardware WebGPU adapter is required for the quality comparison');
  console.log('WebGPU vendor:', adapter);

  const mode = page.locator('#mode');
  const enabled = page.getByRole('switch', { name: 'Enable upscale' });
  const output = page.locator('#output');
  const stage = page.locator('#stage');

  async function load(path) {
    await enabled.uncheck();
    await page.locator('#file').setInputFiles(resolve(path));
    await page.waitForFunction(() => document.querySelector('#video').readyState >= 2);
  }

  async function seek(time) {
    await page.evaluate((value) => { document.querySelector('#video').currentTime = value; }, time);
    await page.waitForFunction((value) => {
      const video = document.querySelector('#video');
      return !video.seeking && Math.abs(video.currentTime - value) < 0.05;
    }, time);
  }

  async function activate(profile, resolution) {
    await page.locator('#resolution').evaluate((select, value) => { select.value = value; }, resolution);
    await mode.selectOption(profile);
    await enabled.check();
    await page.waitForFunction(() => !document.querySelector('#output').hidden ||
      document.querySelector('#status').textContent.startsWith('Filter could not run'), undefined, { timeout: 90000 });
    assert.ok(await output.isVisible(), await page.locator('#status').textContent());
  }

  const frames = [0.6, 3.75];
  await load(master);
  const size = await page.locator('#video').evaluate((video) => ({ width: video.videoWidth, height: video.videoHeight }));
  const comparisonStyle = await page.addStyleTag({ content: `.layout{max-width:none;grid-template-columns:${size.width + 2}px 270px}
    .viewer{overflow:visible}
    #stage{width:${size.width}px;height:${size.height}px;max-height:none;aspect-ratio:auto!important}` });
  for (const time of frames) {
    await seek(time);
    await stage.screenshot({ path: resolve(artifacts, `reference-${time}.png`) });
  }
  const profiles = ['balanced', 'tuned', 'quality'];
  for (const profile of ['original', ...profiles]) {
    await load(low);
    if (profile !== 'original') await activate(profile, 'source2x');
    for (const time of frames) {
      await seek(time);
      if (profile !== 'original') {
        await page.waitForFunction((value) => Math.abs(Number(document.querySelector('#output').dataset.frameTime) - value) < 0.05, time);
      }
      await stage.screenshot({ path: resolve(artifacts, `${profile}-${time}.png`) });
    }
    console.log(`Matched ${profile} captures at ${size.width} × ${size.height}`);
  }
  await comparisonStyle.evaluate((style) => style.remove());

  for (const profile of profiles) {
    await load(full);
    await seek(9.3);
    await activate(profile, '2160');
    const startCount = Number(await page.locator('#processed').textContent());
    const started = performance.now();
    await page.getByRole('button', { name: 'Play', exact: true }).click();
    await page.waitForTimeout(5100);
    const mediaTime = await page.locator('#video').evaluate((video) => {
      video.pause();
      return video.currentTime;
    });
    const rendered = Number(await page.locator('#processed').textContent()) - startCount;
    const latency = await page.locator('#gpu-time').textContent();
    const skipped = await page.locator('#skipped').textContent();
    const outputSize = await page.locator('#output-size').textContent();
    console.log(`${profile}: ${outputSize}, ${(rendered * 1000 / (performance.now() - started)).toFixed(1)} filtered frames/s, ${latency} filter latency, ${skipped} skipped callbacks, video reached ${mediaTime.toFixed(2)}s`);
  }

  if (process.env.PLAYER_TEST_VIDEO_60) {
    await load(process.env.PLAYER_TEST_VIDEO_60);
    await activate('balanced', '1080');
    const startCount = Number(await page.locator('#processed').textContent());
    const started = performance.now();
    await page.getByRole('button', { name: 'Play', exact: true }).click();
    await page.waitForTimeout(4400);
    await page.locator('#video').evaluate((video) => video.pause());
    const rendered = Number(await page.locator('#processed').textContent()) - startCount;
    console.log(`Native 60 fps source, balanced 1080p: ${(rendered * 1000 / (performance.now() - started)).toFixed(1)} filtered frames/s`);
  }
} finally {
  await browser.close();
}
