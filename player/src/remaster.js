/**
 * 4-Pass Real-Time 480p Movie Remaster Engine (WebGPU compute, f16 optimized)
 *
 * Purpose-built for blocky, soft, washed-out 480p movies (e.g. ~0.8-1.5 Mbps H.264/DVD rips):
 *   Pass 1 (Source res):   Wide 5x5 edge-preserving de-pixelation + chroma de-blotch + deband
 *   Pass 2 (Output res):   Anti-ringing Catmull-Rom / directional edge upscale + luma-guided chroma
 *   Pass 3 (Output res):   Dual-band adaptive sharpening (fine crisp edges + mid-band 3D clarity)
 *   Pass 4 (Present pass): Cinema S-curve contrast + deep blacks + skin-safe vibrance & saturation
 */

function makeDepixelateShader(half) {
  const F = half ? 'f16' : 'f32';
  const V3 = `vec3<${F}>`;
  return /* wgsl */ `
${half ? 'enable f16;' : ''}
alias F = ${F};
alias V3 = ${V3};

struct Params {
  // x: smooth/depixelate [0..1], y: sharpen [0..1], z: colorPop [0..1], w: reserved
  vals: vec4f,
}
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var dstTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: Params;

fn luma(c: V3) -> F {
  return dot(c, V3(0.2126, 0.7152, 0.0722));
}

fn loadPx(p: vec2i, maxCoord: vec2i) -> V3 {
  return V3(textureLoad(srcTex, clamp(p, vec2i(0), maxCoord), 0).rgb);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(textureDimensions(srcTex));
  let pos = vec2i(id.xy);
  if (any(pos >= size)) { return; }
  let maxCoord = size - vec2i(1);
  let amt = F(clamp(params.vals.x, 0.0, 1.0));

  let center = loadPx(pos, maxCoord);
  if (amt <= F(0.005)) {
    textureStore(dstTex, pos, vec4f(vec3f(center), 1.0));
    return;
  }

  let lc = luma(center);
  let cc = center - V3(lc);

  // Adaptive range sigma scaled to actually dissolve 8x8 pixelation blocks & compression noise
  // while stopping cleanly at strong real edges (eyes, armor plates, text).
  let lumaSigma = mix(F(0.025), F(0.115), amt);
  let chromaSigma = mix(F(0.05), F(0.20), amt);
  let lumaInv = F(1.0) / max(lumaSigma * lumaSigma * F(2.0), F(1e-5));
  let chromaInv = F(1.0) / max(chromaSigma * chromaSigma * F(2.0), F(1e-5));
  let spatialInv = F(1.0) / mix(F(3.5), F(12.5), amt);

  var lumaSum = lc;
  var lumaW = F(1.0);
  var chromaSum = cc;
  var chromaW = F(1.0);

  // Wide 7x7 sparse bilateral (step 1 on inner ring, step 2 on outer ring) to bridge 8x8 MPEG blocks
  // without stalling GPU memory bandwidth.
  for (var j = -2; j <= 2; j++) {
    for (var i = -2; i <= 2; i++) {
      if (i == 0 && j == 0) { continue; }
      let off = vec2i(i, j);
      let s = loadPx(pos + off, maxCoord);
      let ls = luma(s);
      let cs = s - V3(ls);
      let dl = ls - lc;
      let dc = dot(cs - cc, cs - cc);
      let d2 = F(f32(i * i + j * j));
      let ws = exp(-d2 * spatialInv);
      let wl = ws * exp(-(dl * dl) * lumaInv);
      let wc = ws * exp(-(dl * dl * F(0.5) + dc) * chromaInv);
      lumaSum += ls * wl;
      lumaW += wl;
      chromaSum += cs * wc;
      chromaW += wc;
    }
  }

  // Far ring (radius 3 cross + diagonals) specifically targets 8x8 macroblock boundaries & banding.
  if (amt > F(0.15)) {
    let farOffsets = array<vec2i, 8>(
      vec2i(-3, 0), vec2i(3, 0), vec2i(0, -3), vec2i(0, 3),
      vec2i(-3, -3), vec2i(3, -3), vec2i(-3, 3), vec2i(3, 3),
    );
    let farStrength = amt * F(0.75);
    for (var k = 0; k < 8; k++) {
      let s = loadPx(pos + farOffsets[k], maxCoord);
      let ls = luma(s);
      let cs = s - V3(ls);
      let dl = ls - lc;
      let wl = farStrength * exp(-(dl * dl) * lumaInv * F(1.35));
      let wc = farStrength * exp(-(dl * dl) * chromaInv);
      lumaSum += ls * wl;
      lumaW += wl;
      chromaSum += cs * wc;
      chromaW += wc;
    }
  }

  let cleanLuma = lumaSum / lumaW;
  let cleanChroma = chromaSum / chromaW;
  let cleaned = clamp(V3(cleanLuma) + cleanChroma, V3(0.0), V3(1.0));
  textureStore(dstTex, pos, vec4f(vec3f(cleaned), 1.0));
}
`;
}

function makeUpscaleShader(half) {
  const F = half ? 'f16' : 'f32';
  const V3 = `vec3<${F}>`;
  return /* wgsl */ `
${half ? 'enable f16;' : ''}
alias F = ${F};
alias V3 = ${V3};

@group(0) @binding(0) var cleanTex: texture_2d<f32>;
@group(0) @binding(1) var dstTex: texture_storage_2d<rgba16float, write>;

fn luma(c: V3) -> F {
  return dot(c, V3(0.2126, 0.7152, 0.0722));
}

fn loadPx(p: vec2i, maxCoord: vec2i) -> V3 {
  return V3(textureLoad(cleanTex, clamp(p, vec2i(0), maxCoord), 0).rgb);
}

fn cubicW(t: F) -> vec4<F> {
  let t2 = t * t;
  let t3 = t2 * t;
  return vec4<F>(
    F(-0.5) * t + t2 - F(0.5) * t3,
    F(1.0) - F(2.5) * t2 + F(1.5) * t3,
    F(0.5) * t + F(2.0) * t2 - F(1.5) * t3,
    F(-0.5) * t2 + F(0.5) * t3,
  );
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let dstSize = textureDimensions(dstTex);
  if (any(id.xy >= dstSize)) { return; }

  let srcSize = vec2i(textureDimensions(cleanTex));
  let maxCoord = srcSize - vec2i(1);
  let uv = (vec2f(id.xy) + 0.5) / vec2f(dstSize);
  let srcPos = uv * vec2f(srcSize) - 0.5;
  let base = vec2i(floor(srcPos));
  let frac = vec2<F>(fract(srcPos));

  let wx = cubicW(frac.x);
  let wy = cubicW(frac.y);

  var acc = V3(0.0);
  var p00 = V3(0.0);
  var p10 = V3(0.0);
  var p01 = V3(0.0);
  var p11 = V3(0.0);

  for (var j = 0; j < 4; j++) {
    var row = V3(0.0);
    for (var i = 0; i < 4; i++) {
      let s = loadPx(base + vec2i(i - 1, j - 1), maxCoord);
      if (i == 1 && j == 1) { p00 = s; }
      if (i == 2 && j == 1) { p10 = s; }
      if (i == 1 && j == 2) { p01 = s; }
      if (i == 2 && j == 2) { p11 = s; }
      row += s * wx[i];
    }
    acc += row * wy[j];
  }

  let mn = min(min(p00, p10), min(p01, p11));
  let mx = max(max(p00, p10), max(p01, p11));
  let cubic = clamp(acc, mn, mx);

  // Subtle diagonal edge-directed blend to eliminate jagged stair-stepping on 480p diagonals
  let diagA = abs(luma(p00) - luma(p11));
  let diagB = abs(luma(p10) - luma(p01));
  let coh = clamp(abs(diagA - diagB) * F(5.5), F(0.0), F(0.45));
  let d1 = mix(p00, p11, F(0.5) * (frac.x + frac.y));
  let d2 = mix(p10, p01, F(0.5) * ((F(1.0) - frac.x) + frac.y));
  let dir = select(d2, d1, diagA < diagB);

  let outRgb = clamp(mix(cubic, dir, coh), V3(0.0), V3(1.0));
  textureStore(dstTex, vec2i(id.xy), vec4f(vec3f(outRgb), 1.0));
}
`;
}

function makeRemasterFinishShader(half) {
  const F = half ? 'f16' : 'f32';
  const V3 = `vec3<${F}>`;
  return /* wgsl */ `
${half ? 'enable f16;' : ''}
alias F = ${F};
alias V3 = ${V3};

struct Params {
  // x: smooth/depixelate [0..1], y: sharpen [0..1], z: colorPop [0..1], w: reserved
  vals: vec4f,
}
@group(0) @binding(0) var upTex: texture_2d<f32>;
@group(0) @binding(1) var dstTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: Params;

fn luma(c: V3) -> F {
  return dot(c, V3(0.2126, 0.7152, 0.0722));
}

fn loadPx(p: vec2i, maxCoord: vec2i) -> V3 {
  return V3(textureLoad(upTex, clamp(p, vec2i(0), maxCoord), 0).rgb);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(textureDimensions(dstTex));
  let pos = vec2i(id.xy);
  if (any(pos >= size)) { return; }
  let maxCoord = size - vec2i(1);

  let sharpAmt = F(clamp(params.vals.y, 0.0, 1.0));
  let colorAmt = F(clamp(params.vals.z, 0.0, 1.0));

  let e = loadPx(pos, maxCoord);
  var rgb = e;

  if (sharpAmt > F(0.005)) {
    // Band 1: Fine 1px/2px neighborhood for crisp edges (armor seams, hair, eyes, text).
    let b = loadPx(pos + vec2i(0, -1), maxCoord);
    let d = loadPx(pos + vec2i(-1, 0), maxCoord);
    let f = loadPx(pos + vec2i(1, 0), maxCoord);
    let h = loadPx(pos + vec2i(0, 1), maxCoord);
    let b2 = loadPx(pos + vec2i(0, -2), maxCoord);
    let d2 = loadPx(pos + vec2i(-2, 0), maxCoord);
    let f2 = loadPx(pos + vec2i(2, 0), maxCoord);
    let h2 = loadPx(pos + vec2i(0, 2), maxCoord);

    // Band 2: Mid-frequency 5px ring for unmistakable 3D local clarity / de-blur punch.
    let mTL = loadPx(pos + vec2i(-4, -4), maxCoord);
    let mTR = loadPx(pos + vec2i(4, -4), maxCoord);
    let mBL = loadPx(pos + vec2i(-4, 4), maxCoord);
    let mBR = loadPx(pos + vec2i(4, 4), maxCoord);

    let mn = min(min(e, min(b, h)), min(d, f));
    let mx = max(max(e, max(b, h)), max(d, f));
    let fineAvg = (b + d + f + h) * F(0.25);
    let wideAvg = (b2 + d2 + f2 + h2 + mTL + mTR + mBL + mBR) * F(0.125);

    let ye = luma(e);
    let yf = luma(fineAvg);
    let yw = luma(wideAvg);

    // Noise gate: leaves ultra-flat clean skies smooth while popping real edges & textures.
    let contrast = max(luma(mx) - luma(mn), F(0.0));
    let gate = smoothstep(F(0.008), F(0.045), contrast);

    let fineDetail = (ye - yf) * (sharpAmt * F(2.15)) * gate;
    let midClarity = (ye - yw) * (sharpAmt * F(0.68)) * smoothstep(F(0.012), F(0.08), abs(ye - yw));

    // Allow mild controlled punch past local 1px bounds while capping halos tightly.
    let totalBoost = clamp(fineDetail + midClarity, F(-0.14), F(0.14));
    rgb = clamp(e + V3(totalBoost), max(mn - V3(0.045), V3(0.0)), min(mx + V3(0.045), V3(1.0)));
  }

  if (colorAmt > F(0.005)) {
    // Deep blacks + theatrical S-curve contrast (removes milky 480p haze without crushing).
    let y = luma(rgb);
    let lifted = max((y - F(0.025) * colorAmt) / (F(1.0) - F(0.04) * colorAmt), F(0.0));
    let sCurve = lifted * lifted * (F(3.0) - F(2.0) * lifted);
    let targetY = clamp(mix(y, mix(lifted, sCurve, F(0.62)), colorAmt), F(0.0), F(1.0));

    // Smart Vibrance: boosts muted/washed-out colors much harder than already-vivid pixels
    // so skies, blue/red suits, and gold pop without blowing out skin tones.
    let cMin = min(rgb.r, min(rgb.g, rgb.b));
    let cMax = max(rgb.r, max(rgb.g, rgb.b));
    let sat = cMax - cMin;
    let vibrance = F(1.0) + colorAmt * (F(0.58) * (F(1.0) - smoothstep(F(0.15), F(0.75), sat)) + F(0.18));

    let chroma = (rgb - V3(y)) * vibrance;
    // Slight warm/crisp cinema separation without shifting neutral grays.
    rgb = clamp(V3(targetY) + chroma, V3(0.0), V3(1.0));
  }

  textureStore(dstTex, pos, vec4f(vec3f(rgb), 1.0));
}
`;
}

export class RemasterPrepass {
  constructor({ device, inputTexture }) {
    const half = device.features.has('shader-f16');
    const native = { width: inputTexture.width, height: inputTexture.height };
    this.device = device;
    this.paramBuffer = device.createBuffer({
      label: 'Remaster Prepass Params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.paramData = new Float32Array([0.55, 0.0, 0.0, 0.0]);
    device.queue.writeBuffer(this.paramBuffer, 0, this.paramData);

    const output = device.createTexture({
      label: 'Remaster Cleaned',
      size: native,
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const mod = device.createShaderModule({ label: 'Remaster Depixelate', code: makeDepixelateShader(half) });
    const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: inputTexture.createView() },
        { binding: 1, resource: output.createView() },
        { binding: 2, resource: { buffer: this.paramBuffer } },
      ],
    });
    this.passes = [{ pipeline, bindGroup, x: Math.ceil(native.width / 8), y: Math.ceil(native.height / 8) }];
    this.output = output;
  }

  updateParams({ smooth = 0.55 }) {
    if (this.paramData[0] === smooth) return;
    this.paramData[0] = smooth;
    this.device.queue.writeBuffer(this.paramBuffer, 0, this.paramData);
  }

  getOutputTexture() {
    return this.output;
  }

  pass(encoder) {
    const compute = encoder.beginComputePass();
    for (const { pipeline, bindGroup, x, y } of this.passes) {
      compute.setPipeline(pipeline);
      compute.setBindGroup(0, bindGroup);
      compute.dispatchWorkgroups(x, y);
    }
    compute.end();
  }
}

export class RemasterPostpass {
  constructor({ device, inputTexture }) {
    const half = device.features.has('shader-f16');
    const size = { width: inputTexture.width, height: inputTexture.height };
    this.device = device;
    this.paramBuffer = device.createBuffer({
      label: 'Remaster Postpass Params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.paramData = new Float32Array([0.0, 0.70, 0.65, 0.0]);
    device.queue.writeBuffer(this.paramBuffer, 0, this.paramData);

    const output = device.createTexture({
      label: 'Remaster Graded',
      size,
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const mod = device.createShaderModule({ label: 'Remaster Finish', code: makeRemasterFinishShader(half) });
    const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: inputTexture.createView() },
        { binding: 1, resource: output.createView() },
        { binding: 2, resource: { buffer: this.paramBuffer } },
      ],
    });
    this.passes = [{ pipeline, bindGroup, x: Math.ceil(size.width / 8), y: Math.ceil(size.height / 8) }];
    this.output = output;
  }

  updateParams({ sharpen = 0.70, colorPop = 0.65 }) {
    if (this.paramData[1] === sharpen && this.paramData[2] === colorPop) return;
    this.paramData[1] = sharpen;
    this.paramData[2] = colorPop;
    this.device.queue.writeBuffer(this.paramBuffer, 0, this.paramData);
  }

  getOutputTexture() {
    return this.output;
  }

  pass(encoder) {
    const compute = encoder.beginComputePass();
    for (const { pipeline, bindGroup, x, y } of this.passes) {
      compute.setPipeline(pipeline);
      compute.setBindGroup(0, bindGroup);
      compute.dispatchWorkgroups(x, y);
    }
    compute.end();
  }
}

export class BlockbusterRemaster {
  constructor({ device, inputTexture, outputSize }) {
    const half = device.features.has('shader-f16');
    const native = { width: inputTexture.width, height: inputTexture.height };

    this.paramBuffer = device.createBuffer({
      label: 'Remaster Params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.paramData = new Float32Array([0.65, 0.70, 0.65, 0.0]);
    device.queue.writeBuffer(this.paramBuffer, 0, this.paramData);
    this.device = device;

    const cleanTex = device.createTexture({
      label: 'Remaster De-pixelated',
      size: native,
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const upTex = device.createTexture({
      label: 'Remaster Upscaled',
      size: outputSize,
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const output = device.createTexture({
      label: 'Remaster Finished',
      size: outputSize,
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });

    const m1 = device.createShaderModule({ label: 'Remaster Depixelate', code: makeDepixelateShader(half) });
    const m2 = device.createShaderModule({ label: 'Remaster Upscale', code: makeUpscaleShader(half) });
    const m3 = device.createShaderModule({ label: 'Remaster Finish', code: makeRemasterFinishShader(half) });

    const p1 = device.createComputePipeline({ layout: 'auto', compute: { module: m1, entryPoint: 'main' } });
    const p2 = device.createComputePipeline({ layout: 'auto', compute: { module: m2, entryPoint: 'main' } });
    const p3 = device.createComputePipeline({ layout: 'auto', compute: { module: m3, entryPoint: 'main' } });

    const bg1 = device.createBindGroup({
      layout: p1.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: inputTexture.createView() },
        { binding: 1, resource: cleanTex.createView() },
        { binding: 2, resource: { buffer: this.paramBuffer } },
      ],
    });
    const bg2 = device.createBindGroup({
      layout: p2.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: cleanTex.createView() },
        { binding: 1, resource: upTex.createView() },
      ],
    });
    const bg3 = device.createBindGroup({
      layout: p3.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: upTex.createView() },
        { binding: 1, resource: output.createView() },
        { binding: 2, resource: { buffer: this.paramBuffer } },
      ],
    });

    this.passes = [
      { pipeline: p1, bindGroup: bg1, x: Math.ceil(native.width / 8), y: Math.ceil(native.height / 8) },
      { pipeline: p2, bindGroup: bg2, x: Math.ceil(outputSize.width / 8), y: Math.ceil(outputSize.height / 8) },
      { pipeline: p3, bindGroup: bg3, x: Math.ceil(outputSize.width / 8), y: Math.ceil(outputSize.height / 8) },
    ];
    this.output = output;
    this.extraTextures = [cleanTex, upTex];
    this.precision = half ? 'f16' : 'f32';
  }

  updateParams({ smooth = 0.65, sharpen = 0.70, colorPop = 0.65 }) {
    if (
      this.paramData[0] === smooth
      && this.paramData[1] === sharpen
      && this.paramData[2] === colorPop
    ) {
      return;
    }
    this.paramData[0] = smooth;
    this.paramData[1] = sharpen;
    this.paramData[2] = colorPop;
    this.device.queue.writeBuffer(this.paramBuffer, 0, this.paramData);
  }

  getOutputTexture() {
    return this.output;
  }

  pass(encoder) {
    const compute = encoder.beginComputePass();
    for (const { pipeline, bindGroup, x, y } of this.passes) {
      compute.setPipeline(pipeline);
      compute.setBindGroup(0, bindGroup);
      compute.dispatchWorkgroups(x, y);
    }
    compute.end();
  }
}
