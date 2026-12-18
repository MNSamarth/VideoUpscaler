/*!
 * Layer layout adapted from ArtCNN C4F16 DS v1.6.2.
 * Copyright (c) 2024 Joao Chrisostomo, Kacper Michajłow
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
const modelFiles = import.meta.glob('../../models/ArtCNN_C4F16_DS.glsl', { query: '?raw', import: 'default' });
const loadModel = Object.values(modelFiles)[0];
const luma = 'vec3f(0.2126, 0.7152, 0.0722)';

function weights(text, size) {
  const values = text.split(',').map((value) => value.trim());
  if (values.length !== size || values.some((value) => !/^-?\d+(?:\.\d+)?(?:e[+-]?\d+)?$/i.test(value))) {
    throw new Error('The ArtCNN model has an unexpected weight format.');
  }
  return values.join(', ');
}

function makeLayer(section, layer, half) {
  const first = layer === 0;
  const last = layer === 6;
  const scalar = half ? 'f16' : 'f32';
  const biases = [...section.matchAll(/V4 result(\d) = V4\(([^)]+)\);/g)];
  const terms = [...section.matchAll(/result(\d) \+= (V4|M4)\(([^)]+)\) \* inp_(\d)_(\d)_(\d);/g)];
  const outputs = last ? 1 : 4;
  if (biases.length !== outputs || terms.length !== (first ? 36 : 36 * outputs)) {
    throw new Error('The ArtCNN model has an unexpected layer layout.');
  }
  const accumulators = biases.map(([, n, bias]) => `var result${n} = V4(${weights(bias, 4)});`).join('\n');
  const convolution = terms.map(([, n, type, kernel, plane, x, y]) => {
    const sample = `tile[${Number(plane) * 100 + Number(y) * 10 + Number(x)}u + cell]`;
    return type === 'V4'
      ? `result${n} += V4(${weights(kernel, 4)}) * ${sample}.x;`
      : `result${n} += M4(${weights(kernel, 16)}) * ${sample};`;
  }).join('\n');
  const result = (i) => `vec4f(${layer >= 1 && layer <= 4 ? `max(result${i}, V4(0))` : `result${i}`})`;
  const store = last ? `textureStore(output, pos, ${result(0)});` : biases.map(([, i]) =>
    `textureStore(output, pos * 2 + vec2i(${Number(i) % 2}, ${Math.floor(Number(i) / 2)}), ${result(i)});`).join('\n');
  const fill = first
    ? `tile[index] = V4(${scalar}(dot(textureLoad(input, p, 0).rgb, ${luma})));`
    : `for (var plane = 0u; plane < 4u; plane++) {
        let packed = p * 2 + vec2i(i32(plane % 2u), i32(plane / 2u));
        tile[plane * 100u + index] = V4(textureLoad(input, packed, 0)${last ? ' + textureLoad(residual, packed, 0)' : ''});
      }`;

  return /* wgsl */ `
  ${half ? 'enable f16;' : ''}
  alias V4 = vec4<${scalar}>;
  alias M4 = mat4x4<${scalar}>;
  @group(0) @binding(0) var input: texture_2d<f32>;
  @group(0) @binding(1) var output: texture_storage_2d<rgba16float, write>;
  ${last ? '@group(0) @binding(2) var residual: texture_2d<f32>;' : ''}
  var<workgroup> tile: array<V4, ${first ? 100 : 400}>;

  @compute @workgroup_size(8, 8)
  fn main(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u,
          @builtin(local_invocation_id) local: vec3u, @builtin(local_invocation_index) lane: u32) {
    let size = vec2i(textureDimensions(input)) / ${first ? 1 : 2};
    let origin = vec2i(group.xy * 8u) - vec2i(1);
    for (var index = lane; index < 100u; index += 64u) {
      let p = clamp(origin + vec2i(i32(index % 10u), i32(index / 10u)), vec2i(0), size - 1);
      ${fill}
    }
    workgroupBarrier();
    let pos = vec2i(id.xy);
    if (any(pos >= size)) { return; }
    let cell = local.y * 10u + local.x;
    ${accumulators}
    ${convolution}
    ${store}
  }
  `;
}

const reconstruct = /* wgsl */ `
@group(0) @binding(0) var input: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var source: texture_2d<f32>;
@group(0) @binding(3) var linear: sampler;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(output);
  if (any(id.xy >= size)) { return; }
  let sourceRgb = textureSampleLevel(source, linear, (vec2f(id.xy) + 0.5) / vec2f(size), 0).rgb;
  let channel = (id.y % 2u) * 2u + id.x % 2u;
  let prediction = clamp(textureLoad(input, vec2i(id.xy / 2u), 0)[channel], 0.0, 1.0);
  let correction = prediction - dot(sourceRgb, ${luma});
  let rgb = clamp(sourceRgb + vec3f(correction), vec3f(0), vec3f(1));
  textureStore(output, vec2i(id.xy), vec4f(rgb, 1.0));
}
`;

export async function loadArtCnn() {
  if (!loadModel) throw new Error('ArtCNN requires models/ArtCNN_C4F16_DS.glsl. See the project setup instructions.');
  const sections = (await loadModel()).split('//!DESC ').slice(1, 8);
  if (sections.length !== 7) throw new Error('The ArtCNN model is missing convolution layers.');

  return class ArtCnn {
    constructor({ device, inputTexture }) {
      const source = inputTexture;
      const native = { width: source.width, height: source.height };
      const doubled = { width: native.width * 2, height: native.height * 2 };
      const half = device.features.has('shader-f16');
      const passes = [];
      const add = (label, code, input, size, work, extra = []) => {
        const texture = device.createTexture({
          label, size, format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
        });
        const module = device.createShaderModule({ label, code });
        const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
        const bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [input.createView(), texture.createView(), ...extra].map((resource, binding) => ({ resource, binding })),
        });
        passes.push({ pipeline, bindGroup, x: Math.ceil(work.width / 8), y: Math.ceil(work.height / 8) });
        return texture;
      };
      let input = source;
      let residual;
      for (const [layer, section] of sections.entries()) {
        const final = layer === 6;
        input = add(`ArtCNN convolution ${layer + 1}`, makeLayer(section, layer, half), input,
          final ? native : doubled, native, final ? [residual] : []);
        if (layer === 0) residual = input.createView();
      }
      const sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
      this.output = add('ArtCNN luma reconstruction', reconstruct, input, doubled, doubled, [source.createView(), sampler]);
      this.passes = passes;
    }

    getOutputTexture() {
      return this.output;
    }

    pass(encoder) {
      const pass = encoder.beginComputePass();
      for (const { pipeline, bindGroup, x, y } of this.passes) {
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(x, y);
      }
      pass.end();
    }
  };
}
