/**
 * Live-Action Perceptual WebGPU Pipeline
 *
 * Designed specifically for live-action SDR video (unlike Anime4K/ArtCNN which target 2D lines).
 * Pass 1: Edge-preserving bilateral deblocking + Catmull-Rom 16-tap upscaling to target size.
 * Pass 2: Contrast Adaptive Sharpening (CAS) clamped to local neighborhood min/max (zero haloing).
 */

function makeDeblockUpscaleShader(half, deblockStrength) {
  const scalar = half ? 'f16' : 'f32';
  return /* wgsl */ `
${half ? 'enable f16;' : ''}
alias F = ${scalar};
alias V3 = vec3<${scalar}>;

@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var dstTex: texture_storage_2d<rgba16float, write>;

fn luma(c: V3) -> F {
  return dot(c, V3(0.2126, 0.7152, 0.0722));
}

fn loadSrc(p: vec2i, maxCoord: vec2i) -> V3 {
  return V3(textureLoad(srcTex, clamp(p, vec2i(0), maxCoord), 0).rgb);
}

fn deblockedSample(p: vec2i, maxCoord: vec2i) -> V3 {
  let c = loadSrc(p, maxCoord);
  let lc = luma(c);
  var sum = c;
  var wsum: F = F(1.0);
  let sigma: F = F(${deblockStrength.toFixed(4)});
  let offsets = array<vec2i, 4>(vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1));
  for (var i = 0; i < 4; i++) {
    let n = loadSrc(p + offsets[i], maxCoord);
    let diff = abs(luma(n) - lc);
    let w = exp(-(diff * diff) / max(sigma * sigma, F(1e-5))) * F(0.55);
    sum += n * w;
    wsum += w;
  }
  return sum / wsum;
}

fn catmullRomWeight(x: F) -> vec4<F> {
  let ax = abs(x);
  let x2 = ax * ax;
  let x3 = x2 * ax;
  // Catmull-Rom (B=0, C=0.5) cubic weights for offsets -1, 0, +1, +2
  let t = x;
  let t2 = t * t;
  let t3 = t2 * t;
  let w0 = F(-0.5) * t + t2 - F(0.5) * t3;
  let w1 = F(1.0) - F(2.5) * t2 + F(1.5) * t3;
  let w2 = F(0.5) * t + F(2.0) * t2 - F(1.5) * t3;
  let w3 = F(-0.5) * t2 + F(0.5) * t3;
  return vec4<F>(w0, w1, w2, w3);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let dstSize = textureDimensions(dstTex);
  if (any(id.xy >= dstSize)) { return; }

  let srcSize = vec2i(textureDimensions(srcTex));
  let maxCoord = srcSize - vec2i(1);
  let uv = (vec2f(id.xy) + 0.5) / vec2f(dstSize);
  let srcPos = uv * vec2f(srcSize) - 0.5;
  let base = vec2i(floor(srcPos));
  let frac = vec2<F>(fract(srcPos));

  let wx = catmullRomWeight(frac.x);
  let wy = catmullRomWeight(frac.y);

  var acc = V3(0.0);
  var low = V3(1.0);
  var high = V3(0.0);

  for (var j = 0; j < 4; j++) {
    let wyv = wy[j];
    var row = V3(0.0);
    for (var i = 0; i < 4; i++) {
      let p = base + vec2i(i - 1, j - 1);
      let s = deblockedSample(p, maxCoord);
      if (i >= 1 && i <= 2 && j >= 1 && j <= 2) {
        low = min(low, s);
        high = max(high, s);
      }
      row += s * wx[i];
    }
    acc += row * wyv;
  }

  // Clamp Catmull-Rom overshoot strictly to 2x2 neighborhood bounds (zero ringing).
  let outRgb = clamp(acc, low, high);
  textureStore(dstTex, vec2i(id.xy), vec4f(vec3f(outRgb), 1.0));
}
`;
}

function makeCasPerceptualShader(half, sharpness, microTexture) {
  const scalar = half ? 'f16' : 'f32';
  return /* wgsl */ `
${half ? 'enable f16;' : ''}
alias F = ${scalar};
alias V3 = vec3<${scalar}>;

@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var dstTex: texture_storage_2d<rgba16float, write>;

fn luma(c: V3) -> F {
  return dot(c, V3(0.2126, 0.7152, 0.0722));
}

fn loadPx(p: vec2i, maxCoord: vec2i) -> V3 {
  return V3(textureLoad(srcTex, clamp(p, vec2i(0), maxCoord), 0).rgb);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(dstTex);
  if (any(id.xy >= size)) { return; }

  let pos = vec2i(id.xy);
  let maxCoord = vec2i(size) - vec2i(1);

  let e = loadPx(pos, maxCoord);
  let b = loadPx(pos + vec2i(0, -1), maxCoord);
  let d = loadPx(pos + vec2i(-1, 0), maxCoord);
  let f = loadPx(pos + vec2i(1, 0), maxCoord);
  let h = loadPx(pos + vec2i(0, 1), maxCoord);

  let a = loadPx(pos + vec2i(-1, -1), maxCoord);
  let c = loadPx(pos + vec2i(1, -1), maxCoord);
  let g = loadPx(pos + vec2i(-1, 1), maxCoord);
  let i = loadPx(pos + vec2i(1, 1), maxCoord);

  // Soft-min / soft-max CAS neighborhood bounds
  let mn1 = min(min(d, e), min(f, min(b, h)));
  let mn2 = min(mn1, min(min(a, c), min(g, i)));
  let mn = (mn1 + mn2) * F(0.5);

  let mx1 = max(max(d, e), max(f, max(b, h)));
  let mx2 = max(mx1, max(max(a, c), max(g, i)));
  let mx = (mx1 + mx2) * F(0.5);

  // Contrast adaptive weight (strongest in low-to-mid contrast texture, gently attenuated on hard edges)
  let amp = clamp(min(mn, V3(1.0) - mx) / max(mx, V3(1e-4)), V3(0.0), V3(1.0));
  let peak = F(-1.0) / mix(F(8.0), F(5.0), F(${sharpness.toFixed(3)}));
  let w = sqrt(amp) * peak;

  let sharpened = clamp((e + (b + d + f + h) * w) / (V3(1.0) + V3(4.0) * w), mn2, mx2);

  // Subtle unsharp micro-texture on luma only (preserves skin & dark shadows)
  let avgLuma = (luma(b) + luma(d) + luma(f) + luma(h)) * F(0.25);
  let curLuma = luma(sharpened);
  let micro = clamp((curLuma - avgLuma) * F(${microTexture.toFixed(3)}), F(-0.04), F(0.04));
  let finalRgb = clamp(sharpened + V3(micro), V3(0.0), V3(1.0));

  textureStore(dstTex, pos, vec4f(vec3f(finalRgb), 1.0));
}
`;
}

export class LiveActionPerceptual {
  constructor({ device, inputTexture, outputSize, ultra = false }) {
    const half = device.features.has('shader-f16');
    const deblockStrength = ultra ? 0.055 : 0.042;
    const sharpness = ultra ? 0.96 : 0.78;
    const microTexture = ultra ? 0.38 : 0.22;

    const upscaled = device.createTexture({
      label: 'LiveAction Deblock + Catmull-Rom',
      size: outputSize,
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const output = device.createTexture({
      label: 'LiveAction CAS Perceptual',
      size: outputSize,
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });

    const mod1 = device.createShaderModule({
      label: 'LiveAction Deblock Upscale',
      code: makeDeblockUpscaleShader(half, deblockStrength),
    });
    const mod2 = device.createShaderModule({
      label: 'LiveAction CAS',
      code: makeCasPerceptualShader(half, sharpness, microTexture),
    });

    const pipe1 = device.createComputePipeline({
      layout: 'auto',
      compute: { module: mod1, entryPoint: 'main' },
    });
    const pipe2 = device.createComputePipeline({
      layout: 'auto',
      compute: { module: mod2, entryPoint: 'main' },
    });

    const bg1 = device.createBindGroup({
      layout: pipe1.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: inputTexture.createView() },
        { binding: 1, resource: upscaled.createView() },
      ],
    });
    const bg2 = device.createBindGroup({
      layout: pipe2.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: upscaled.createView() },
        { binding: 1, resource: output.createView() },
      ],
    });

    const x = Math.ceil(outputSize.width / 8);
    const y = Math.ceil(outputSize.height / 8);
    this.passes = [
      { pipeline: pipe1, bindGroup: bg1, x, y },
      { pipeline: pipe2, bindGroup: bg2, x, y },
    ];
    this.output = output;
    this.precision = half ? 'f16' : 'f32';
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
