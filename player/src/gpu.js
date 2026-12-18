import { BilateralMean, ClampHighlights, CNNM, CNNUL, CNNx2M, CNNx2UL, Downscale } from 'anime4k-webgpu';

const presentShader = /* wgsl */ `
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var frameSampler: sampler;
@group(0) @binding(2) var originalFrame: texture_2d<f32>;
@group(0) @binding(3) var<uniform> compare: vec4f;

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
}

@vertex fn vertex(@builtin(vertex_index) index: u32) -> VertexOutput {
  let positions = array(vec2f(-1.0, 1.0), vec2f(-1.0, -3.0), vec2f(3.0, 1.0));
  let coords = array(vec2f(0.0, 0.0), vec2f(0.0, 2.0), vec2f(2.0, 0.0));
  return VertexOutput(vec4f(positions[index], 0.0, 1.0), coords[index]);
}

fn luma(color: vec3f) -> f32 {
  return dot(color, vec3f(0.2126, 0.7152, 0.0722));
}

fn ink(rgb: vec3f, uv: vec2f) -> vec3f {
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
  return clamp(rgb + vec3f(compare.w * thin - compare.z * darken), vec3f(0.0), vec3f(1.0));
}

@fragment fn fragment(@location(0) uv: vec2f) -> @location(0) vec4f {
  if (uv.x < compare.x) {
    return vec4f(textureSampleLevel(originalFrame, frameSampler, uv, 0.0).rgb, 1.0);
  }
  var filtered = textureSampleLevel(frame, frameSampler, uv, 0.0).rgb;
  if (compare.z + compare.w > 0.0) { filtered = ink(filtered, uv); }
  if (compare.y >= 1.0) { return vec4f(filtered, 1.0); }
  let original = textureSampleLevel(originalFrame, frameSampler, uv, 0.0).rgb;
  return vec4f(mix(original, filtered, compare.y), 1.0);
}
`;

function makeStages(device, inputTexture, output, mode, denoise) {
  const stages = [];
  let texture = inputTexture;
  const add = (Stage, options = {}) => {
    const stage = new Stage({ device, inputTexture: texture, ...options });
    stages.push(stage);
    texture = stage.getOutputTexture();
  };
  const fit = (width, height) => {
    if (texture.width > width || texture.height > height) {
      add(Downscale, { targetDimensions: { width, height }, name: 'Fit filter output' });
    }
  };

  add(ClampHighlights);
  if (mode === 'quality') {
    add(CNNUL);
    if (output.height > texture.height * 1.2) add(CNNx2UL);
    add(CNNUL);
    if (output.height > texture.height * 1.2) {
      fit(Math.ceil(output.width / 2), Math.ceil(output.height / 2));
      add(CNNx2UL);
    }
  } else if (mode === 'tuned') {
    add(CNNUL);
    add(CNNM);
    if (output.height > texture.height * 1.2) add(CNNx2M);
  } else {
    add(CNNM);
    if (output.height > texture.height * 1.2) add(CNNx2M);
  }
  fit(output.width, output.height);
  if (denoise) add(BilateralMean);
  return { stages, texture };
}

async function checked(device, operation) {
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  let result;
  try {
    result = await operation();
  } finally {
    const invalid = await device.popErrorScope();
    const memory = await device.popErrorScope();
    if (invalid || memory) throw new Error((invalid || memory).message);
  }
  return result;
}

export async function createGpuRenderer(canvas, video, { mode, maxHeight, denoise }) {
  const gpu = navigator.gpu;
  if (!gpu) throw new Error('WebGPU is unavailable in this browser.');
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('The browser could not find a WebGPU adapter.');
  const device = await adapter.requestDevice();
  const inputSize = { width: video.videoWidth, height: video.videoHeight };
  const scale = mode === 'quality' ? 4 : 2;
  const height = Math.max(inputSize.height, Math.min(maxHeight, inputSize.height * scale));
  const output = { width: Math.round(height * inputSize.width / inputSize.height), height };
  const limit = device.limits.maxTextureDimension2D;
  const firstScale = output.height > inputSize.height * 1.2 ? 2 : 1;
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
      const { stages, texture } = makeStages(device, input, output, mode, denoise);
      const presentModule = device.createShaderModule({ code: presentShader });
      const format = gpu.getPreferredCanvasFormat();
      const present = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: presentModule, entryPoint: 'vertex' },
        fragment: { module: presentModule, entryPoint: 'fragment', targets: [{ format }] },
      });
      const compare = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const compareValue = new Float32Array(4);
      const bindings = device.createBindGroup({
        layout: present.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: texture.createView() },
          { binding: 1, resource: device.createSampler({ magFilter: 'linear', minFilter: 'linear' }) },
          { binding: 2, resource: input.createView() },
          { binding: 3, resource: { buffer: compare } },
        ],
      });
      let context;
      let destroyed = false;

      function draw(options) {
        compareValue[0] = options.split;
        compareValue[1] = options.strength;
        compareValue[2] = Number(options.darken);
        compareValue[3] = Number(options.thin);
        device.queue.writeBuffer(compare, 0, compareValue);
        device.queue.copyExternalImageToTexture({ source: video }, { texture: input }, inputSize);
        const encoder = device.createCommandEncoder();
        for (const stage of stages) stage.pass(encoder);
        const pass = encoder.beginRenderPass({ colorAttachments: [{
          view: context.getCurrentTexture().createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }] });
        pass.setPipeline(present);
        pass.setBindGroup(0, bindings);
        pass.draw(3);
        pass.end();
        device.queue.submit([encoder.finish()]);
        return device.queue.onSubmittedWorkDone();
      }

      return {
        inputSize, output, lost: device.lost,
        adapter: adapter.info?.description || adapter.info?.vendor || 'WebGPU adapter',
        async attach(options) {
          if (destroyed) return;
          await checked(device, () => {
            context = canvas.getContext('webgpu');
            if (!context) throw new Error('Could not open a WebGPU canvas.');
            canvas.width = output.width;
            canvas.height = output.height;
            context.configure({ device, format, alphaMode: 'opaque' });
            return draw(options);
          });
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
