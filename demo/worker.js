// One stream of the page. Python, WhisperLiveKit and TinyASR all live in this worker.
import { loadTinyASR } from "./tinyasr.js";

let python, engine, tinyasr, session;

async function init({ config, wasm, code }) {
  const { loadPyodide } = await import(config.pyodide + "pyodide.mjs");
  python = await loadPyodide({ indexURL: config.pyodide });
  await python.loadPackage("numpy", { messageCallback() {} });
  tinyasr = await loadTinyASR(wasm, python);
  python.FS.mkdirTree("/models");
  python.unpackArchive(code.package, "zip", { extractDir: "/code" });
  python.FS.writeFile("/code/engine.py", code.engine, { encoding: "utf8" });
  python.runPython("import sys; sys.path.insert(0, '/code')");
  engine = python.pyimport("engine");
  engine.install(tinyasr);
  postMessage({ type: "ready" });
}

const send = state => postMessage({ type: "state", state: JSON.parse(state) });

const handlers = {
  init,
  file({ name, data }) {
    python.FS.writeFile(`/models/${name}`, new Uint8Array(data));
  },
  async start({ language, guided, phrases }) {
    await session?.cancel();
    Object.assign(tinyasr.decoded, { samples: 0, seconds: 0 });
    session = engine.Session(language, guided, tinyasr.decoded, send);
    session.set_vocabulary(JSON.stringify(phrases));
    await session.start();
    postMessage({ type: "started" });
  },
  vocabulary({ phrases }) {
    session?.set_vocabulary(JSON.stringify(phrases));
  },
  async audio({ pcm }) {
    await session?.push(new Uint8Array(pcm));
    postMessage({ type: "decoded", ...tinyasr.decoded });
  },
  async stop() {
    await session?.finish();
    session = null;
    postMessage({ type: "stopped" });
  },
};

let queue = Promise.resolve();
onmessage = ({ data }) => {
  queue = queue.then(() => handlers[data.type](data)).catch(error => {
    console.error(error);
    postMessage({ type: "error", during: data.type, message: String(error.message || error).trim().split("\n").pop() });
  });
};
