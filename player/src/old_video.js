/**
 * Old / Compressed Video · Deblock + RAVU-style Edge-Directed Upscale + KrigBilateral Chroma
 *
 * Optimized specifically for heavily compressed 360p/480p web rips, VCD/DVD transfers,
 * and legacy movies with macroblocking, mosquito noise, and 4:2:0 color bleed.
 */

function makeDeblockRavuShader(half) {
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

// Adaptive edge-preserving luma + stronger chroma deblocking (kills 8x8 MPEG/H.264 blocks).
fn deblockPixel(p: vec2i, maxCoord: vec2i) -> V3 {
  let c = loadSrc(p, maxCoord);
  let lc = luma(c);
  var lumaSum: F = lc;
  var lumaW: F = F(1.0);
  var chromaSum: V3 = c - V3(lc);
  var chromaW: F = F(1.0);

  let offs = array<vec2i, 8>(
    vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1),
    vec2i(-1, -1), vec2i(1, -1), vec2i(-1, 1), vec2i(1, 1),
  );
  for (var i = 0; i < 8; i++) {
    let sp = p + offs[i];
    let n = loadSrc(sp, maxCoord);
    let ln = luma(n);
    let d = abs(ln - lc);
    let spatial: F = select(F(0.65), F(0.35), i >= 4);
    // Tight luma sigma preserves real edges; wider chroma sigma kills color blotches/bleed.
    let wl = exp(-(d * d) / F(0.0042)) * spatial;
    let wc = exp(-(d * d) / F(0.014)) * spatial;
    lumaSum += ln * wl;
    lumaW += wl;
    chromaSum += (n - V3(ln)) * wc;
    chromaW += wc;
  }
  return clamp(V3(lumaSum / lumaW) + (chromaSum / chromaW), V3(0.0), V3(1.0));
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
  let f = vec2<F>(fract(srcPos));

  // Sample 2x2 core + cross ring for gradient-directed RAVU-style interpolation & anti-ringing.
  let p00 = deblockPixel(base + vec2i(0, 0), maxCoord);
  let p10 = deblockPixel(base + vec2i(1, 0), maxCoord);
  let p01 = deblockPixel(base + vec2i(0, 1), maxCoord);
  let p11 = deblockPixel(base + vec2i(1, 1), maxCoord);

  let y00 = luma(p00);
  let y10 = luma(p10);
  let y01 = luma(p01);
  let y11 = luma(p11);

  // Diagonal edge coherence (RAVU-inspired directional weight prevents stair-stepping on curves).
  let diagA = abs(y00 - y11);
  let diagB = abs(y10 - y01);
  let bilinear = mix(mix(p00, p10, f.x), mix(p01, p11, f.x), f.y);

  // Directional sharp diagonal blend when one diagonal is clearly flatter than the other.
  let edgeStrength = clamp(abs(diagA - diagB) * F(6.0), F(0.0), F(0.65));
  let d1 = mix(p00, p11, F(0.5) * (f.x + f.y));
  let d2 = mix(p10, p01, F(0.5) * ((F(1.0) - f.x) + f.y));
  let dirEst = select(d2, d1, diagA < diagB);

  let lumaBase = luma(mix(bilinear, dirEst, edgeStrength));

  // Subtle anti-ringing directional sharpen using outer ring.
  let nL = luma(deblockPixel(base + vec2i(-1, 0), maxCoord));
  let nR = luma(deblockPixel(base + vec2i(2, 0), maxCoord));
  let nT = luma(deblockPixel(base + vec2i(0, -1), maxCoord));
  let nB = luma(deblockPixel(base + vec2i(0, 2), maxCoord));
  let outerAvg = (nL + nR + nT + nB) * F(0.25);

  let mn = min(min(p00, p10), min(p01, p11));
  let mx = max(max(p00, p10), max(p01, p11));
  let yMin = luma(mn);
  let yMax = luma(mx);
  let predY = clamp(lumaBase + (lumaBase - outerAvg) * F(0.28), yMin, yMax);

  // KrigBilateral-style luma-guided chroma reconstruction.
  var chromaSum = V3(0.0);
  var wSum: F = F(0.0);
  let corners = array<vec2<F>, 4>(
    vec2<F>(0.0, 0.0), vec2<F>(1.0, 0.0), vec2<F>(0.0, 1.0), vec2<F>(1.0, 1.0),
  );
  let colors = array<V3, 4>(p00, p10, p01, p11);
  let lumas = array<F, 4>(y00, y10, y01, y11);
  for (var i = 0; i < 4; i++) {
    let df = f - corners[i];
    let spatial = exp(-dot(df, df) * F(2.4));
    let dl = lumas[i] - predY;
    let range = exp(-(dl * dl) / F(0.005));
    let w = spatial * range + F(0.01);
    chromaSum += (colors[i] - V3(lumas[i])) * w;
    wSum += w;
  }

  let outRgb = clamp(V3(predY) + chromaSum / wSum, mn, mx);
  textureStore(dstTex, vec2i(id.xy), vec4f(vec3f(outRgb), 1.0));
}
`;
}

export class OldCompressedRavu {
  constructor({ device, inputTexture, outputSize }) {
    const half = device.features.has('shader-f16');
    const output = device.createTexture({
      label: 'Old Compressed Deblock + RAVU',
      size: outputSize,
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const module = device.createShaderModule({
      label: 'Deblock RAVU KrigBilateral',
      code: makeDeblockRavuShader(half),
    });
    const pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: inputTexture.createView() },
        { binding: 1, resource: output.createView() },
      ],
    });
    this.passes = [{
      pipeline,
      bindGroup,
      x: Math.ceil(outputSize.width / 8),
      y: Math.ceil(outputSize.height / 8),
    }];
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
