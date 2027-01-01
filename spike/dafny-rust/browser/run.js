// Parity with spec/vectors/turn_decision.jsonl and time per decision, for both builds. The same file runs in node
// and in a browser page: it needs only WebAssembly, TextEncoder, atob, performance and the bundle's SaysoDecide.
async function run(cases, wasmBytes) {
  const DROPPED = ["dispatch", "dispatch_after_withdrawal", "permissions"]; // projections of the vector generator
  const canon = (o) => JSON.stringify(Object.keys(o).sort().map((k) => [k, o[k]]));
  const inputs = cases.map((c) => JSON.stringify(c.input));
  const want = cases.map((c) => canon(Object.fromEntries(Object.entries(c.expected).filter(([k]) => !DROPPED.includes(k)))));
  const t0 = performance.now();
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const wasmLoadMs = performance.now() - t0;
  const x = instance.exports, enc = new TextEncoder(), dec = new TextDecoder();
  const wasm = (text) => {
    const bytes = enc.encode(text), ptr = x.spike_alloc(bytes.length);
    new Uint8Array(x.memory.buffer, ptr, bytes.length).set(bytes);
    const packed = x.spike_decide(ptr, bytes.length);
    if (packed === 0n) throw new Error("refused");
    const at = Number(packed >> 32n), len = Number(packed & 0xffffffffn);
    const out = dec.decode(new Uint8Array(x.memory.buffer, at, len));
    x.spike_free(at, len);
    return out;
  };
  const report = { cases: cases.length, wasm_instantiate_ms: +wasmLoadMs.toFixed(1) };
  for (const [name, decide] of [["js", SaysoDecide.decide], ["wasm", wasm]]) {
    const failed = inputs.filter((i, n) => canon(JSON.parse(decide(i))) !== want[n]).length;
    let refused = 0;
    try { decide('{"mode":"loud"}'); } catch { refused = 1; }
    for (let r = 0; r < 20; r++) inputs.forEach(decide); // warm-up
    const rounds = [];
    for (let r = 0; r < 7; r++) {
      const start = performance.now();
      for (let k = 0; k < 20; k++) inputs.forEach(decide);
      rounds.push(((performance.now() - start) * 1000) / (20 * inputs.length));
    }
    rounds.sort((a, b) => a - b);
    report[name] = { failed, refused_bad_input: refused === 1, median_us_per_decision: +rounds[3].toFixed(1) };
  }
  return report;
}
