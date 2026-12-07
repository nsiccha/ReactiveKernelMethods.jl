// Reads a vector of numbers packed one after another, by a layout that ReactiveKernelMethods' `packed_layout` wrote
// into a module's `meta.mjs` (`wasm_sources(dir, entries; meta)`): `{ length, fields: [[name, { offset, shape }], ...] }`
// in packing order. The layout comes from the code that packs the vector, so a page that reads the vector by it never
// repeats where each part lies. Julia's `unpack_layout(layout, values)` reads the same.

/**
 * The parts of `values` by name: a number for shape `[]`, a slice of `values` (a fresh copy, of the same array type)
 * for `[n]`, and `{ data, rows, cols }` with `data` in column order for `[rows, cols]`.
 *
 * @param {{ length: number, fields: Array<[string, { offset: number, shape: number[] }]> }} layout
 * @param {ArrayLike<number>} values exactly `layout.length` numbers, such as an entry's packed output
 * @returns {object}
 */
export function unpackLayout(layout, values) {
  if (values.length !== layout.length)
    throw new RangeError(`the layout holds ${layout.length} numbers, the vector ${values.length}`);
  const parts = {};
  for (const [name, { offset, shape }] of layout.fields) {
    if (shape.length === 0) { parts[name] = values[offset]; continue; }
    const data = values.slice(offset, offset + shape.reduce((a, b) => a * b, 1));
    parts[name] = shape.length === 1 ? data : { data, rows: shape[0], cols: shape[1] };
  }
  return parts;
}
