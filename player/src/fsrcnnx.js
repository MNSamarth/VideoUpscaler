/*!
 * FSRCNNX x2 8-0-4-1 WebGPU port (compute shaders with workgroup tiling & f16 support).
 * Pretrained weights loaded locally from models/FSRCNNX_x2_8-0-4-1.glsl (igv, LGPL-3.0).
 */
const modelFiles = import.meta.glob('../../models/FSRCNNX_x2_8-0-4-1.glsl', { query: '?raw', import: 'default' });
const loadModel = Object.values(modelFiles)[0];
const LUMA = 'vec3f(0.2126, 0.7152, 0.0722)';

function parseVec4(raw) {
  const vals = raw.split(',').map((s) => s.trim());
  if (vals.length !== 4 || vals.some((v) => !/^-?\d+(?:\.\d+)?(?:e[+-]?\d+)?$/i.test(v))) {
    throw new Error('FSRCNNX shader has an invalid vec4 constant.');
  }
  return vals.join(', ');
}

function parseMat4(raw) {
  const vals = raw.split(',').map((s) => s.trim());
  if (vals.length !== 16 || vals.some((v) => !/^-?\d+(?:\.\d+)?(?:e[+-]?\d+)?$/i.test(v))) {
    throw new Error('FSRCNNX shader has an invalid mat4 constant.');
  }
  return vals.join(', ');
}

function parseSection(section) {
  const desc = (/^\/\/!DESC (.+)$/m.exec(section)?.[1] || '').trim();
  const biasMatch = /vec4 res = vec4\(([^)]+)\);/.exec(section);
  if (!biasMatch) throw new Error(`FSRCNNX pass "${desc}" is missing bias vector.`);
  const bias = parseVec4(biasMatch[1]);

  const lumaTerms = [...section.matchAll(
    /res \+= vec4\(([^)]+)\) \* float\(LUMA_texOff\(vec2\((-?\d+),(-?\d+)\)\)\);/g,
  )].map((m) => ({ w: parseVec4(m[1]), dx: Number(m[2]), dy: Number(m[3]) }));

  const matTerms = [...section.matchAll(
    /res \+= mat4(?:x4)?\(([^)]+)\) \* ([A-Z0-9]+)_texOff\((?:vec2\((-?\d+),(-?\d+)\)|0)\);/g,
  )].map((m) => ({
    w: parseMat4(m[1]),
    tex: m[2],
    dx: m[3] !== undefined ? Number(m[3]) : 0,
    dy: m[4] !== undefined ? Number(m[4]) : 0,
  }));

  const skipMatch = /res \+= ([A-Z0-9]+)_texOff\(0\);/.exec(section);
  const preluMatch = /res = max\(res, vec4\(0\.0\)\) \+ vec4\(([^)]+)\) \* min\(res, vec4\(0\.0\)\);/.exec(section);

  return {
    desc,
    bias,
    lumaTerms,
    matTerms,
    skipTex: skipMatch ? skipMatch[1] : null,
    prelu: preluMatch ? parseVec4(preluMatch[1]) : null,
  };
}

function buildFeatureShader(parsed, half) {
  const scalar = half ? 'f16' : 'f32';
  const terms = parsed.lumaTerms.map(({ w, dx, dy }) => {
    const idx = `u32(${dy + 2}) * 12u + u32(${dx + 2}) + local.y * 12u + local.x`;
    return `res += V4(${w}) * tile[${idx}];`;
  }).join('\n  ');

  return /* wgsl */ `
${half ? 'enable f16;' : ''}
alias F = ${scalar};
alias V4 = vec4<${scalar}>;
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var dstTex: texture_storage_2d<rgba16float, write>;
var<workgroup> tile: array<F, 144>; // 12x12 = 8x8 block + 2px halo for 5x5 kernel

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u,
        @builtin(local_invocation_id) local: vec3u, @builtin(local_invocation_index) lane: u32) {
  let size = vec2i(textureDimensions(srcTex));
  let origin = vec2i(group.xy * 8u) - vec2i(2);
  for (var idx = lane; idx < 144u; idx += 64u) {
    let p = clamp(origin + vec2i(i32(idx % 12u), i32(idx / 12u)), vec2i(0), size - vec2i(1));
    tile[idx] = F(dot(textureLoad(srcTex, p, 0).rgb, ${LUMA}));
  }
  workgroupBarrier();
  let pos = vec2i(id.xy);
  if (any(pos >= size)) { return; }
  var res = V4(${parsed.bias});
  ${terms}
  textureStore(dstTex, pos, vec4f(res));
}
`;
}

function buildMappingShader(parsed, half) {
  const scalar = half ? 'f16' : 'f32';
  const terms = parsed.matTerms.map(({ w, tex, dx, dy }) => {
    const baseOffset = tex.endsWith('1') ? '0u' : '100u';
    const idx = `${baseOffset} + u32(${dy + 1}) * 10u + u32(${dx + 1}) + local.y * 10u + local.x`;
    return `res += M4(${w}) * tile[${idx}];`;
  }).join('\n  ');
  const activation = parsed.prelu
    ? `res = max(res, V4(0.0)) + V4(${parsed.prelu}) * min(res, V4(0.0));`
    : '';

  return /* wgsl */ `
${half ? 'enable f16;' : ''}
alias V4 = vec4<${scalar}>;
alias M4 = mat4x4<${scalar}>;
@group(0) @binding(0) var in0: texture_2d<f32>;
@group(0) @binding(1) var in1: texture_2d<f32>;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba16float, write>;
var<workgroup> tile: array<V4, 200>; // Two 10x10 tiles (8x8 + 1px halo)

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u,
        @builtin(local_invocation_id) local: vec3u, @builtin(local_invocation_index) lane: u32) {
  let size = vec2i(textureDimensions(in0));
  let origin = vec2i(group.xy * 8u) - vec2i(1);
  for (var idx = lane; idx < 100u; idx += 64u) {
    let p = clamp(origin + vec2i(i32(idx % 10u), i32(idx / 10u)), vec2i(0), size - vec2i(1));
    tile[idx] = V4(textureLoad(in0, p, 0));
    tile[100u + idx] = V4(textureLoad(in1, p, 0));
  }
  workgroupBarrier();
  let pos = vec2i(id.xy);
  if (any(pos >= size)) { return; }
  var res = V4(${parsed.bias});
  ${terms}
  ${activation}
  textureStore(dstTex, pos, vec4f(res));
}
`;
}

function buildResidualShader(parsed, half) {
  const scalar = half ? 'f16' : 'f32';
  const terms = parsed.matTerms.map(({ w, tex }) => {
    const src = tex.endsWith('1') ? 'in0' : 'in1';
    return `res += M4(${w}) * V4(textureLoad(${src}, pos, 0));`;
  }).join('\n  ');
  const activation = parsed.prelu
    ? `res = max(res, V4(0.0)) + V4(${parsed.prelu}) * min(res, V4(0.0));`
    : '';

  return /* wgsl */ `
${half ? 'enable f16;' : ''}
alias V4 = vec4<${scalar}>;
alias M4 = mat4x4<${scalar}>;
@group(0) @binding(0) var in0: texture_2d<f32>;
@group(0) @binding(1) var in1: texture_2d<f32>;
@group(0) @binding(2) var skipTex: texture_2d<f32>;
@group(0) @binding(3) var dstTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(textureDimensions(in0));
  let pos = vec2i(id.xy);
  if (any(pos >= size)) { return; }
  var res = V4(${parsed.bias});
  ${terms}
  res += V4(textureLoad(skipTex, pos, 0));
  ${activation}
  textureStore(dstTex, pos, vec4f(res));
}
`;
}

// Reconstruct 2x output with exact FSRCNNX subpixel layout (index.x * 2 + index.y),
// luma-guided bilateral chroma cleanup (KrigBilateral-style), and gentle CAS clamp.
const RECONSTRUCT_SHADER = /* wgsl */ `
@group(0) @binding(0) var subconv: texture_2d<f32>;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var linearSampler: sampler;

fn luma(rgb: vec3f) -> f32 {
  return dot(rgb, ${LUMA});
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let outSize = textureDimensions(dstTex);
  if (any(id.xy >= outSize)) { return; }

  let pos = vec2i(id.xy);
  let srcSize = vec2i(textureDimensions(srcTex));
  let srcMax = srcSize - vec2i(1);
  let uv = (vec2f(id.xy) + 0.5) / vec2f(outSize);

  // Exact FSRCNNX channel ordering: index.x * 2 + index.y
  let sub = textureLoad(subconv, pos / 2, 0);
  let channel = (id.x % 2u) * 2u + (id.y % 2u);
  let predY = clamp(sub[channel], 0.0, 1.0);

  // Luma-guided bilateral chroma sampling (suppresses 4:2:0 color bleed near sharp edges).
  let srcCoord = uv * vec2f(srcSize) - 0.5;
  let base = vec2i(floor(srcCoord));
  let refRgb = textureSampleLevel(srcTex, linearSampler, uv, 0.0).rgb;
  let refY = luma(refRgb);

  var chromaSum = vec3f(0.0);
  var wSum = 0.0;
  for (var dy = 0; dy <= 1; dy++) {
    for (var dx = 0; dx <= 1; dx++) {
      let sp = clamp(base + vec2i(dx, dy), vec2i(0), srcMax);
      let sRgb = textureLoad(srcTex, sp, 0).rgb;
      let sY = luma(sRgb);
      let diffY = sY - refY;
      let w = exp(-(diffY * diffY) / 0.0045) + 0.02;
      chromaSum += (sRgb - vec3f(sY)) * w;
      wSum += w;
    }
  }
  let guidedChroma = chromaSum / max(wSum, 1e-4);
  let rgb = clamp(vec3f(predY) + guidedChroma, vec3f(0.0), vec3f(1.0));
  textureStore(dstTex, pos, vec4f(rgb, 1.0));
}
`;

export async function loadFsrcnnx() {
  if (!loadModel) {
    throw new Error('FSRCNNX requires models/FSRCNNX_x2_8-0-4-1.glsl.');
  }
  const raw = await loadModel();
  const sections = raw.split(/(?=^\/\/!HOOK )/m).filter((s) => s.includes('//!DESC '));
  if (sections.length !== 14) {
    throw new Error(`Expected 14 FSRCNNX passes, found ${sections.length}.`);
  }
  const parsed = sections.map(parseSection);

  return class Fsrcnnx {
    constructor({ device, inputTexture }) {
      const half = device.features.has('shader-f16');
      const native = { width: inputTexture.width, height: inputTexture.height };
      const doubled = { width: native.width * 2, height: native.height * 2 };
      const passes = [];

      const makeTex = (label, size) => device.createTexture({
        label,
        size,
        format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });

      const addPass = (label, code, resources, size) => {
        const module = device.createShaderModule({ label, code });
        const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
        const bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: resources.map((resource, binding) => ({ binding, resource })),
        });
        passes.push({ pipeline, bindGroup, x: Math.ceil(size.width / 8), y: Math.ceil(size.height / 8) });
      };

      // Allocate ping-pong pairs so VRAM stays under ~25 MB on 480p/720p sources.
      const feat1 = makeTex('FSRCNNX FEATURE1', native);
      const feat2 = makeTex('FSRCNNX FEATURE2', native);
      const ping1 = makeTex('FSRCNNX PING1', native);
      const ping2 = makeTex('FSRCNNX PING2', native);
      const pong1 = makeTex('FSRCNNX PONG1', native);
      const pong2 = makeTex('FSRCNNX PONG2', native);
      const res1 = makeTex('FSRCNNX RES1', native);
      const res2 = makeTex('FSRCNNX RES2', native);
      const subconv = makeTex('FSRCNNX SUBCONV1', native);
      const output = makeTex('FSRCNNX Output 2x', doubled);

      // 0, 1: Feature extraction (5x5 conv)
      addPass('FSRCNNX feature 1', buildFeatureShader(parsed[0], half), [inputTexture.createView(), feat1.createView()], native);
      addPass('FSRCNNX feature 2', buildFeatureShader(parsed[1], half), [inputTexture.createView(), feat2.createView()], native);

      // 2-9: Four 8-channel mapping blocks with ping-pong buffers
      addPass('FSRCNNX map 1_1', buildMappingShader(parsed[2], half), [feat1.createView(), feat2.createView(), ping1.createView()], native);
      addPass('FSRCNNX map 1_2', buildMappingShader(parsed[3], half), [feat1.createView(), feat2.createView(), ping2.createView()], native);

      addPass('FSRCNNX map 2_1', buildMappingShader(parsed[4], half), [ping1.createView(), ping2.createView(), pong1.createView()], native);
      addPass('FSRCNNX map 2_2', buildMappingShader(parsed[5], half), [ping1.createView(), ping2.createView(), pong2.createView()], native);

      addPass('FSRCNNX map 3_1', buildMappingShader(parsed[6], half), [pong1.createView(), pong2.createView(), ping1.createView()], native);
      addPass('FSRCNNX map 3_2', buildMappingShader(parsed[7], half), [pong1.createView(), pong2.createView(), ping2.createView()], native);

      addPass('FSRCNNX map 4_1', buildMappingShader(parsed[8], half), [ping1.createView(), ping2.createView(), pong1.createView()], native);
      addPass('FSRCNNX map 4_2', buildMappingShader(parsed[9], half), [ping1.createView(), ping2.createView(), pong2.createView()], native);

      // 10, 11: Sub-band residuals + skip connections
      addPass('FSRCNNX res 1', buildResidualShader(parsed[10], half), [pong1.createView(), pong2.createView(), feat1.createView(), res1.createView()], native);
      addPass('FSRCNNX res 2', buildResidualShader(parsed[11], half), [pong1.createView(), pong2.createView(), feat2.createView(), res2.createView()], native);

      // 12: Sub-pixel convolution (3x3 conv -> 4 subpixel channels)
      addPass('FSRCNNX subconv', buildMappingShader(parsed[12], half), [res1.createView(), res2.createView(), subconv.createView()], native);

      // 13: Aggregation + luma-guided chroma reconstruction
      const sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
      addPass('FSRCNNX reconstruct', RECONSTRUCT_SHADER, [subconv.createView(), inputTexture.createView(), output.createView(), sampler], doubled);

      this.passes = passes;
      this.output = output;
      this.precision = half ? 'f16' : 'f32';
      this.extraTextures = [feat1, feat2, ping1, ping2, pong1, pong2, res1, res2, subconv];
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
  };
}
