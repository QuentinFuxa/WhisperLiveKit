// TinyASR's own WebAssembly build, behind the few functions that whisperlivekit/asr_tinyasr.py calls.
// Python has its own memory: what it points to is copied from there.

const text = new TextEncoder();
const utf8 = new TextDecoder();

export async function loadTinyASR(bytes, python) {
  const { instance } = await WebAssembly.instantiate(bytes, { env: { now: () => performance.now() / 1000 } });
  const wasm = instance.exports;

  // The memory can grow at every call: no view of it outlives one.
  const heap = () => new Uint8Array(wasm.memory.buffer);
  const put = data => {
    const at = wasm.tinyasr_alloc(data.length);
    heap().set(data, at);
    return at;
  };
  const read = at => {
    if (!at) return "";
    const memory = heap();
    return utf8.decode(memory.subarray(at, memory.indexOf(0, at)));
  };
  const withBuffers = (buffers, call) => {
    const held = buffers.map(data => data && [put(data), data.length]);
    try {
      return call(...held.map(buffer => (buffer ? buffer[0] : 0)));
    } finally {
      for (const buffer of held) if (buffer) wasm.tinyasr_dealloc(...buffer);
    }
  };
  const zeroEnded = string => string && text.encode(string + "\0");

  const ERROR = 512;
  const checked = (buffers, call) => withBuffers([...buffers, new Uint8Array(ERROR)], (...at) => {
    const error = at[at.length - 1];
    const result = call(...at.slice(0, -1), error, ERROR);
    if (!result) throw new Error(read(error) || "unknown error");
    return result;
  });

  const load = (model, voice) => checked([model, voice], (modelAt, voiceAt, ...error) =>
    wasm.tinyasr_load(modelAt, model.length, voiceAt, voice.length, ...error));

  const decoded = { samples: 0, seconds: 0 };  // Audio decoded so far, and the time it took.
  return {
    decoded,
    load: (modelPath, voicePath) => load(python.FS.readFile(modelPath), python.FS.readFile(voicePath)),
    newSession: (models, language) => checked([zeroEnded(language)], (languageAt, ...error) =>
      wasm.tinyasr_session_new(models, languageAt, 0, 0, 0, ...error)),
    push: (session, address, samples) => {
      const started = performance.now();
      const audio = python._module.HEAPU8.subarray(address, address + 4 * samples);
      const events = withBuffers([audio], at => read(wasm.tinyasr_session_push(session, at, samples)));
      decoded.seconds += (performance.now() - started) / 1000;
      decoded.samples += samples;
      return events;
    },
    finish: session => read(wasm.tinyasr_session_finish(session)),
    setContext: (session, title, description, caption, score) =>
      withBuffers([title, description, caption].map(zeroEnded), (...at) =>
        wasm.tinyasr_session_set_context(session, ...at, score)),
    free: session => wasm.tinyasr_session_free(session),
  };
}
