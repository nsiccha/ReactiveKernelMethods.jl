// Runs a resumable entry of a wasm32 module that ReactiveKernelMethods' `wasm_sources` wrote: one entry, called
// over and over, takes back what its last call returned and says itself when it has finished. The driver decides
// nothing: no count, no phase, no number. It loads the module, calls the entry, hands each call's outputs to the
// caller, yields so a Web Worker's messages can arrive, and stops between calls when asked. It runs in a Web Worker
// or in Node; it needs no DOM.
import { bind } from './bindings.mjs';

const nextMacrotask = () => new Promise((resolve) => setTimeout(resolve, 0));

async function instantiate(module, imports) {
  if (module instanceof WebAssembly.Instance) return module;
  const compiled = module instanceof WebAssembly.Module ? module : await WebAssembly.compile(module);
  return WebAssembly.instantiate(compiled, imports);
}

/**
 * Run a resumable entry to its end.
 *
 * Each call is `entry({ ...inputs, ...last })`, where `last` is everything the previous call returned: an output
 * the entry also takes (its state, laid out as one record or as separate fields) goes back in under its name, and
 * overrides an input of that name; the binding ignores the outputs it does not take. A Bool output `finished` ends
 * the run. The first `last` is `resume`, or, with `start`, the outputs of one call `start({ ...inputs, ...startInputs })`.
 * `onCall` receives every call's outputs as the entry returned them; they are also the next call's inputs, so it must
 * not modify them.
 *
 * @param {object} options
 * @param {WebAssembly.Module|WebAssembly.Instance|BufferSource} options.module the wasm32 module
 * @param {string} options.entry the resumable entry's name
 * @param {object} [options.inputs] the inputs every call takes, as the binding takes them
 * @param {object} [options.resume] the outputs of an earlier call to continue from, without `start`
 * @param {string} [options.start] the name of an entry whose outputs are the first call's
 * @param {object} [options.startInputs] that entry's further inputs
 * @param {() => boolean} [options.stopRequested] checked before every call
 * @param {(outputs: object, calls: number) => void} [options.onCall] receives every call's outputs
 * @param {object} [options.imports] the module's imports, if it has any
 * @returns {Promise<{ finished: boolean, stopped: boolean, calls: number, outputs: object }>} `outputs` are the last
 *   call's (the start's or `resume` if no call ran); pass them as `resume` to continue a stopped run
 */
export async function runResumable({ module, entry, inputs = {}, resume, start, startInputs = {},
                                     stopRequested = () => false, onCall = () => {}, imports = {} }) {
  const rk = bind((await instantiate(module, imports)).exports);
  if (!(entry in rk)) throw new TypeError(`the module has no entry '${entry}'`);
  let last = resume;
  if (start !== undefined) {
    if (last !== undefined) throw new TypeError('give either `resume` or `start`, not both');
    if (!(start in rk)) throw new TypeError(`the module has no entry '${start}'`);
    last = rk[start]({ ...inputs, ...startInputs });
  }
  if (last === null || typeof last !== 'object')
    throw new TypeError('give the outputs to resume from, or an entry that computes the first ones');
  let calls = 0;
  for (;;) {
    if (stopRequested()) return { finished: false, stopped: true, calls, outputs: last };
    const outputs = rk[entry]({ ...inputs, ...last });
    if (typeof outputs.finished !== 'boolean') throw new TypeError(`entry '${entry}' returned no Bool 'finished'`);
    calls += 1;
    last = outputs;
    onCall(outputs, calls);
    if (outputs.finished) return { finished: true, stopped: false, calls, outputs };
    await nextMacrotask();
  }
}
