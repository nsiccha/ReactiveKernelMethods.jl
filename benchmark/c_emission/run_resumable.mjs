// Run the synthetic resumable entry of `segment_wasm.jl` through the browser driver
// (js/resumable_driver.mjs, written by ReactiveKernelMethods.wasm_sources) in Node, and
// print each call as lines of exact values: doubles as their IEEE bits in hex.
// Usage: node run_resumable.mjs BUNDLE_DIR MODULE.wasm RUN.json
// RUN.json optionally holds `stopAfter`, the number of calls after which `stopRequested`
// turns true, and `thenResume`: run on from the stopped run's outputs to the end.
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [dir, wasm, spec] = process.argv.slice(2);
const { runResumable } = await import(pathToFileURL(resolve(dir, 'resumable_driver.mjs')).href);
const { inputs } = await import(pathToFileURL(resolve(dir, 'inputs.mjs')).href);
const { stopAfter, thenResume } = JSON.parse(await readFile(spec, 'utf8'));

const view = new DataView(new ArrayBuffer(8));
const bits = (x) => (view.setFloat64(0, x), view.getBigUint64(0).toString(16).padStart(16, '0'));
const line = (label, values) => console.log([label, ...values].join(' '));
const module = await readFile(wasm);

let calls = 0, before = 0;
const onCall = (outputs, n) => {
  calls = before + n;
  if (!(outputs.taken instanceof Float64Array)) throw new Error('taken must be a Float64Array');
  line('call', [calls, 'next', String(outputs.next), 'finished', outputs.finished]);
  line('taken', Array.from(outputs.taken, bits));
  line('total', [bits(outputs.total)]);
};
const end = (r) => line('end', ['finished', r.finished, 'stopped', r.stopped, 'calls', before + r.calls,
                                'next', String(r.outputs.next), 'total', bits(r.outputs.total)]);

let result = await runResumable({
  module, entry: 'chunk_sum', start: 'chunk_start', inputs, startInputs: { offset: 1 },
  stopRequested: () => stopAfter !== undefined && calls >= stopAfter, onCall,
});
end(result);
if (thenResume && result.stopped) {
  before = result.calls;
  result = await runResumable({ module, entry: 'chunk_sum', inputs, resume: result.outputs, onCall });
  end(result);
}
