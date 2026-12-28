import { BilateralMean, ClampHighlights, CNNM, CNNUL, CNNx2M, CNNx2UL, Downscale } from 'anime4k-webgpu';
import { LiveActionPerceptual } from './live_action.js';
import { BlockbusterRemaster, RemasterPostpass, RemasterPrepass } from './remaster.js';

const presentShader = /* wgsl */ `
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var frameSampler: sampler;
@group(0) @binding(2) var originalFrame: texture_2d<f32>;
struct Controls {
  compare: vec4f,
  finish: vec4f,
}
@group(0) @binding(3) var<uniform> controls: Controls;

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
}

@vertex fn vertex(@builtin(vertex_index) index: u32) -> VertexOutput {
  let positions = array(vec2f(-1.0, 1.0), vec2f(-1.0, -3.0), vec2f(3.0, 1.0));
  let coords = array(vec2f(0.0, 0.0), vec2f(0.0, 2.0), vec2f(2.0, 0.0));
  return VertexOutput(vec4f(positions[index], 0.0, 1.0), coords[index]);
}

@fragment fn preview(@location(0) uv: vec2f) -> @location(0) vec4f {
  return textureSampleLevel(frame, frameSampler, uv, 0.0);
}

fn luma(color: vec3f) -> f32 {
  return dot(color, vec3f(0.2126, 0.7152, 0.0722));
}

fn edges(rgb: vec3f, uv: vec2f) -> vec3f {
  let texel = 1.0 / vec2f(textureDimensions(frame));
  let dx = vec2f(texel.x, 0.0);
  let dy = vec2f(0.0, texel.y);
  let a = luma(textureSampleLevel(frame, frameSampler, uv - dx, 0.0).rgb);
  let b = luma(textureSampleLevel(frame, frameSampler, uv + dx, 0.0).rgb);
  let c = luma(textureSampleLevel(frame, frameSampler, uv - dy, 0.0).rgb);
  let d = luma(textureSampleLevel(frame, frameSampler, uv + dy, 0.0).rgb);
  let center = luma(rgb);
  let low = min(min(a, b), min(c, d));
  let high = max(max(a, b), max(c, d));
  let average = 0.25 * (a + b + c + d);
  let edge = smoothstep(0.045, 0.18, high - low);
  let darken = min(0.035, max(0.0, average - center) * 0.27) * edge;
  let thin = min(0.055, max(0.0, high - center) * 0.22) * edge
    * smoothstep(0.015, 0.085, center - low) * (1.0 - smoothstep(0.25, 0.65, center));
  let band = center - average;
  let detail = sign(band) * clamp((abs(band) - 0.005) * 1.5, 0.0, 0.04);
  let gate = smoothstep(0.018, 0.065, max(high, center) - min(low, center));
  let clarity = clamp(detail * gate, min(low - center, 0.0), max(high - center, 0.0));
  return clamp(rgb + vec3f(controls.finish.x * clarity + controls.compare.w * thin - controls.compare.z * darken),
    vec3f(0.0), vec3f(1.0));
}

fn vivid(rgb: vec3f) -> vec3f {
  let center = luma(rgb);
  let black = min(rgb.r, min(rgb.g, rgb.b));
  let white = max(rgb.r, max(rgb.g, rgb.b));
  let points = array(vec2f(0, 0), vec2f(0.045, 0.037), vec2f(0.15, 0.132), vec2f(0.3, 0.295),
    vec2f(0.5, 0.562), vec2f(0.7, 0.782), vec2f(0.86, 0.914), vec2f(0.96, 0.975), vec2f(1, 1));
  var graded = 1.0;
  for (var i = 1; i < 9; i++) {
    let low = points[i - 1];
    let high = points[i];
    if (center <= high.x) {
      graded = mix(low.y, high.y, (center - low.x) / (high.x - low.x));
      break;
    }
  }
  let span = white - black;
  let midtones = clamp((center - 0.06) / 0.20, 0.0, 1.0) * clamp((0.94 - center) / 0.22, 0.0, 1.0);
  let color = clamp((span - 0.015) / 0.06, 0.0, 1.0) * clamp((0.75 - span) / 0.56, 0.0, 1.0);
  let gain = min(1.0 + 0.32 * midtones * color,
    min(graded / max(center - black, 1e-6), (1.0 - graded) / max(white - center, 1e-6)));
  return clamp(graded + gain * (rgb - center), vec3f(0.0), vec3f(1.0));
}

fn filmGrain(pos: vec2f, seed: f32) -> f32 {
  let p = fract(pos * 0.1031 + vec2f(seed * 0.1731, seed * 0.2917));
  let h = dot(p, p.yx + 33.33);
  let r1 = fract((p.x + p.y) * h);
  let p2 = fract(pos * 0.1373 + vec2f(seed * 0.3119, seed * 0.1273));
  let h2 = dot(p2, p2.yx + 19.19);
  let r2 = fract((p2.x + p2.y) * h2);
  return (r1 + r2) - 1.0;
}

@fragment fn fragment(@location(0) uv: vec2f, @builtin(position) pos: vec4f) -> @location(0) vec4f {
  let compare = controls.compare;
  if (uv.x < compare.x) {
    return vec4f(textureSampleLevel(originalFrame, frameSampler, uv, 0.0).rgb, 1.0);
  }
  var filtered = textureSampleLevel(frame, frameSampler, uv, 0.0).rgb;
  if (compare.z + compare.w + controls.finish.x > 0.0) { filtered = edges(filtered, uv); }
  if (controls.finish.y > 0.0) { filtered = vivid(clamp(filtered, vec3f(0), vec3f(1))); }
  if (controls.finish.z > 0.0) {
    filtered = clamp(filtered + vec3f(filmGrain(pos.xy, controls.finish.w) * controls.finish.z), vec3f(0.0), vec3f(1.0));
  }
  if (compare.y >= 1.0) { return vec4f(filtered, 1.0); }
  let original = textureSampleLevel(originalFrame, frameSampler, uv, 0.0).rgb;
  return vec4f(mix(original, filtered, compare.y), 1.0);
}
`;

function makeStages(device, inputTexture, output, mode, denoise, NeuralClass) {
  const stages = [];
  let texture = inputTexture;
  const add = (Stage, options = {}) => {
    const stage = new Stage({ device, inputTexture: texture, ...options });
    stages.push(stage);
    texture = stage.getOutputTexture();
    return stage;
  };
  const fit = (width, height) => {
    if (texture.width > width || texture.height > height) {
      add(Downscale, { targetDimensions: { width, height }, name: 'Fit filter output' });
    }
  };

  if (mode === 'movie-fsrcnnx') {
    add(RemasterPrepass);
    if (NeuralClass) {
      add(NeuralClass);
      fit(output.width, output.height);
    } else {
      add(LiveActionPerceptual, { outputSize: output, ultra: false });
    }
    if (denoise) {
      const bilateral = add(BilateralMean);
      bilateral.updateParam('strength', 0.14);
      bilateral.updateParam('strength2', 0.45);
    }
    add(RemasterPostpass);
    return { stages, texture };
  }

  if (mode === 'old-compressed') {
    add(BlockbusterRemaster, { outputSize: output });
    if (denoise) {
      const bilateral = add(BilateralMean);
      bilateral.updateParam('strength', 0.16);
      bilateral.updateParam('strength2', 0.45);
    }
    return { stages, texture };
  }

  if (mode === 'hd-detail') {
    add(RemasterPrepass);
    add(LiveActionPerceptual, { outputSize: output, ultra: false });
    if (denoise) {
      const bilateral = add(BilateralMean);
      bilateral.updateParam('strength', 0.12);
      bilateral.updateParam('strength2', 0.4);
    }
    add(RemasterPostpass);
    return { stages, texture };
  }

  if (mode === 'animation') {
    if (NeuralClass) {
      add(NeuralClass);
    } else {
      add(ClampHighlights);
      add(CNNUL);
      if (output.height > texture.height * 1.2) add(CNNx2UL);
      add(CNNUL);
      if (output.height > texture.height * 1.2) {
        fit(Math.ceil(output.width / 2), Math.ceil(output.height / 2));
        add(CNNx2UL);
      }
    }
    fit(output.width, output.height);
    if (denoise) {
      const bilateral = add(BilateralMean);
      bilateral.updateParam('strength', 0.18);
      bilateral.updateParam('strength2', 0.5);
    }
    return { stages, texture };
  }

  // Fallback for any legacy preset id
  add(LiveActionPerceptual, { outputSize: output, ultra: false });
  return { stages, texture };
}

async function checked(device, operation) {
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  let result;
  try {
    result = operation();
  } finally {
    const [invalid, memory] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
    if (invalid || memory) throw new Error((invalid || memory).message);
  }
  return result;
}

const previewSize = { width: 32, height: 24 };
const previewRow = 256;

function containsPicture(pixels, row) {
  for (let y = 0; y < previewSize.height; y += 1) {
    for (let x = 0; x < previewSize.width; x += 1) {
      const i = y * row + x * 4;
      if (Math.max(pixels[i], pixels[i + 1], pixels[i + 2]) > 6) return true;
    }
  }
  return false;
}

function frameReader({ width, height }) {
  const scratch = document.createElement('canvas');
  scratch.width = width;
  scratch.height = height;
  const context = scratch.getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('Could not open a decoded frame reader.');
  return (source) => {
    context.drawImage(source, 0, 0, width, height);
    return context.getImageData(0, 0, width, height);
  };
}

export async function createGpuRenderer(canvas, video, { mode, maxHeight, denoise, onError }) {
  let NeuralClass;
  if (mode === 'movie-fsrcnnx') {
    try {
      NeuralClass = await (await import('./fsrcnnx.js')).loadFsrcnnx();
    } catch {
      NeuralClass = undefined;
    }
  } else if (mode === 'animation') {
    try {
      NeuralClass = await (await import('./artcnn.js')).loadArtCnn();
    } catch {
      NeuralClass = undefined;
    }
  }
  const gpu = navigator.gpu;
  if (!gpu) throw new Error('WebGPU is unavailable in this browser.');
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('The browser could not find a WebGPU adapter.');
  const useHalf = adapter.features.has('shader-f16');
  const requiredFeatures = useHalf ? ['shader-f16'] : [];
  const device = await adapter.requestDevice({ requiredFeatures });
  device.addEventListener('uncapturederror', ({ error }) => onError(error));
  const inputSize = { width: video.videoWidth, height: video.videoHeight };
  const scale = mode === 'old-compressed' || mode === 'hd-detail' || (mode === 'animation' && !NeuralClass) ? 4 : 2;
  const height = Math.max(inputSize.height, Math.min(maxHeight, inputSize.height * scale));
  const output = { width: Math.round(height * inputSize.width / inputSize.height), height };
  const limit = device.limits.maxTextureDimension2D;
  const firstScale = NeuralClass || output.height > inputSize.height * 1.2 ? 2 : 1;
  const widthCeiling = Math.max(output.width + 1, inputSize.width * firstScale);
  const heightCeiling = Math.max(output.height + 1, inputSize.height * firstScale);

  try {
    if (Math.max(widthCeiling, heightCeiling) > limit || output.width * output.height > 9_000_000) {
      throw new Error('The filter exceeds the available texture size. Choose a smaller video or the original mode.');
    }

    return await checked(device, () => {
      const input = device.createTexture({
        label: 'Decoded video frame',
        size: inputSize,
        format: 'rgba8unorm',
        usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      const { stages, texture } = makeStages(device, input, output, mode, denoise, NeuralClass);
      const estimatedTextureBytes =
        inputSize.width * inputSize.height * 4 +
        stages.reduce((total, stage) => {
          const outTex = stage.getOutputTexture?.();
          const w = outTex?.width || output.width;
          const h = outTex?.height || output.height;
          let extra = 0;
          if (Array.isArray(stage.extraTextures)) {
            for (const tex of stage.extraTextures) extra += tex.width * tex.height * 8;
          }
          return total + w * h * 8 + extra;
        }, 0) +
        output.width * output.height * 4;
      const estimatedVramMb = Math.round((estimatedTextureBytes / (1024 * 1024)) * 10) / 10;
      const presentModule = device.createShaderModule({ code: presentShader });
      const format = gpu.getPreferredCanvasFormat();
      const present = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: presentModule, entryPoint: 'vertex' },
        fragment: { module: presentModule, entryPoint: 'fragment', targets: [{ format }] },
      });
      const preview = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: presentModule, entryPoint: 'vertex' },
        fragment: { module: presentModule, entryPoint: 'preview', targets: [{ format: 'rgba8unorm' }] },
      });
      const controls = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const controlValues = new Float32Array(8);
      const filteredView = texture.createView();
      const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
      const bindings = device.createBindGroup({
        layout: present.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: filteredView },
          { binding: 1, resource: sampler },
          { binding: 2, resource: input.createView() },
          { binding: 3, resource: { buffer: controls } },
        ],
      });
      const previewBindings = device.createBindGroup({
        layout: preview.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: filteredView }, { binding: 1, resource: sampler }],
      });
      const previewTexture = device.createTexture({
        size: previewSize, format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      const previewView = previewTexture.createView();
      const previewBuffer = device.createBuffer({
        size: previewRow * previewSize.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      let context;
      let destroyed = false;
      let readDecoded;
      let readPreview;

      function upload(source) {
        if (!readDecoded) {
          device.queue.copyExternalImageToTexture({ source }, { texture: input }, inputSize);
          return;
        }
        const { data } = readDecoded(source);
        device.queue.writeTexture({ texture: input }, data, { bytesPerRow: inputSize.width * 4 }, inputSize);
      }

      function filter() {
        const encoder = device.createCommandEncoder();
        for (const stage of stages) stage.pass(encoder);
        return encoder;
      }

      function render(encoder, view, pipeline, bindGroup) {
        const pass = encoder.beginRenderPass({ colorAttachments: [{
          view, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store',
        }] });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.draw(3);
        pass.end();
      }

      async function inspectFrame(frame) {
        await checked(device, () => upload(frame));
        if (destroyed) return false;
        const encoder = filter();
        render(encoder, previewView, preview, previewBindings);
        encoder.copyTextureToBuffer({ texture: previewTexture }, { buffer: previewBuffer, bytesPerRow: previewRow }, previewSize);
        device.queue.submit([encoder.finish()]);
        await previewBuffer.mapAsync(GPUMapMode.READ);
        try {
          return containsPicture(new Uint8Array(previewBuffer.getMappedRange()), previewRow);
        } finally {
          previewBuffer.unmap();
        }
      }

      async function verifyFrame() {
        // GPU readback can finish after the video has advanced to another scene.
        const frame = typeof VideoFrame === 'function'
          ? new VideoFrame(video, { timestamp: Math.round(video.currentTime * 1_000_000) })
          : await createImageBitmap(video);
        try {
          let hasPicture;
          try {
            hasPicture = await inspectFrame(frame);
          } catch (error) {
            if (destroyed || readDecoded) throw error;
          }
          if (hasPicture || destroyed) return hasPicture;
          readPreview ??= frameReader(previewSize);
          if (!containsPicture(readPreview(frame).data, previewSize.width * 4)) return false;
          if (readDecoded) throw new Error('The GPU returned a blank frame. The original video is playing.');
          readDecoded = frameReader(inputSize);
          hasPicture = await inspectFrame(frame);
          if (hasPicture || destroyed) return hasPicture;
          throw new Error('The GPU returned a blank frame. The original video is playing.');
        } finally {
          frame.close();
        }
      }

      async function draw(options, { verify, starting }) {
        for (const stage of stages) {
          stage.updateParams?.(options);
        }
        let encoder;
        if (verify) {
          const hasPicture = await verifyFrame();
          if (destroyed || (starting && !hasPicture)) return null;
          encoder = device.createCommandEncoder();
        } else {
          upload(video);
          encoder = filter();
        }
        controlValues[0] = options.split;
        controlValues[1] = options.strength;
        controlValues[2] = Number(options.darken);
        controlValues[3] = Number(options.thin);
        controlValues[4] = Number(options.clarity);
        controlValues[5] = Number(options.vivid);
        controlValues[6] = options.grain || 0;
        controlValues[7] = (video.currentTime * 60) % 997.0;
        device.queue.writeBuffer(controls, 0, controlValues);
        render(encoder, context.getCurrentTexture().createView(), present, bindings);
        device.queue.submit([encoder.finish()]);
        return { done: device.queue.onSubmittedWorkDone() };
      }

      return {
        inputSize,
        output,
        lost: device.lost,
        estimatedVramMb,
        precision: useHalf ? 'f16' : 'f32',
        stageCount: stages.length + 1,
        get uploadMode() {
          return readDecoded ? 'canvas-readback' : 'gpu-direct';
        },
        adapter: adapter.info?.description || adapter.info?.vendor || 'WebGPU adapter',
        attach() {
          context = canvas.getContext('webgpu');
          if (!context) throw new Error('Could not open a WebGPU canvas.');
          canvas.width = output.width;
          canvas.height = output.height;
          context.configure({ device, format, alphaMode: 'opaque' });
        },
        draw,
        destroy() {
          destroyed = true;
          context?.unconfigure();
          device.destroy();
        },
      };
    });
  } catch (error) {
    device.destroy();
    throw error;
  }
}
