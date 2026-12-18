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

@fragment fn preview(@location(0) uv: vec2f) -> @location(0) vec4f {
  return textureSampleLevel(frame, frameSampler, uv, 0.0);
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
    return stage;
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
  if (denoise) {
    const bilateral = add(BilateralMean);
    // Both sigmas must be positive. A half-pixel spatial sigma uses a 3×3 kernel.
    bilateral.updateParam('strength', 0.18);
    bilateral.updateParam('strength2', 0.5);
  }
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
  const gpu = navigator.gpu;
  if (!gpu) throw new Error('WebGPU is unavailable in this browser.');
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('The browser could not find a WebGPU adapter.');
  const device = await adapter.requestDevice();
  device.addEventListener('uncapturederror', ({ error }) => onError(error));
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
      const preview = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: presentModule, entryPoint: 'vertex' },
        fragment: { module: presentModule, entryPoint: 'preview', targets: [{ format: 'rgba8unorm' }] },
      });
      const compare = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const compareValue = new Float32Array(4);
      const filteredView = texture.createView();
      const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
      const bindings = device.createBindGroup({
        layout: present.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: filteredView },
          { binding: 1, resource: sampler },
          { binding: 2, resource: input.createView() },
          { binding: 3, resource: { buffer: compare } },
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
        let encoder;
        if (verify) {
          const hasPicture = await verifyFrame();
          if (destroyed || (starting && !hasPicture)) return null;
          encoder = device.createCommandEncoder();
        } else {
          upload(video);
          encoder = filter();
        }
        compareValue[0] = options.split;
        compareValue[1] = options.strength;
        compareValue[2] = Number(options.darken);
        compareValue[3] = Number(options.thin);
        device.queue.writeBuffer(compare, 0, compareValue);
        render(encoder, context.getCurrentTexture().createView(), present, bindings);
        device.queue.submit([encoder.finish()]);
        return { done: device.queue.onSubmittedWorkDone() };
      }

      return {
        inputSize, output, lost: device.lost,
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
