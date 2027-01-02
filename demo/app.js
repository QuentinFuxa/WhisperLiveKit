// The page: it downloads the files once, plays or records the audio, and shows what both streams write.
const RATE = 16000;
const STEP = 5120;  // Samples per message: 0.32 s, how often TinyASR decodes.
const LATE = 4;     // Seconds behind the speech before the page says so.

const $ = id => document.getElementById(id);
const json = async url => (await fetch(url)).json();
const [config, examples] = await Promise.all([json("config.json"), json("examples.json")]);


// Downloads

const transfers = new Map();

// Without a message, it counts what is being downloaded. With null, it goes away.
function showProgress(message) {
  const all = [...transfers.values()];
  const sum = key => all.reduce((total, transfer) => total + transfer[key], 0);
  $("progress").hidden = message === null;
  $("progress").querySelector("i").style.width = `${100 * sum("loaded") / (sum("total") || 1)}%`;
  $("progress").querySelector("span").textContent = message
    || `Downloading: ${Math.round(sum("loaded") / 1e6)} of ${Math.round(sum("total") / 1e6)} MB`;
}

// Where the browser allows it, what comes from elsewhere is kept for the next visit.
const openCache = () => caches.open("whisperlivekit-demo").catch(() => null);

async function download(url, options) {
  const cache = url.startsWith("https:") && "caches" in window ? await openCache() : null;
  const kept = await cache?.match(url);
  if (kept) return kept.arrayBuffer();
  let response = await fetch(url, options);
  for (const seconds of [2, 5]) {  // A host can be busy for a moment.
    if (response.status !== 429 && response.status < 500) break;
    await new Promise(resolve => setTimeout(resolve, seconds * 1000));
    response = await fetch(url, options);
  }
  if (!response.ok) throw new Error(`${url} answered ${response.status}`);
  const transfer = { loaded: 0, total: Number(response.headers.get("content-length")) };
  transfers.set(url, transfer);
  const counted = response.body.pipeThrough(new TransformStream({
    transform(chunk, controller) {
      transfer.loaded += chunk.length;
      transfer.total = Math.max(transfer.total, transfer.loaded);
      if (transfers.size) showProgress();
      controller.enqueue(chunk);
    },
  }));
  const data = await new Response(counted).arrayBuffer();
  await cache?.put(url, new Response(data)).catch(() => {});  // No room left: download it again next time.
  return data;
}

const unpacked = data =>
  new Response(new Blob([data]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();

async function decoder() {
  for (const { url, integrity } of config.wasm) {
    const wasm = await download(url, { integrity });
    if (WebAssembly.validate(wasm)) return wasm;
  }
  throw new Error("this browser is too old for the speech decoder (it needs WebAssembly SIMD).");
}


// The two streams

class Side {
  constructor(name) {
    this.box = $(name);
    this.guided = name === "guided";
    this.files = new Set();
  }

  open(onError) {
    this.onError = onError;
    if (this.worker) return;
    this.files.clear();
    this.worker = new Worker("worker.js", { type: "module" });
    this.worker.onerror = event => this.onError(new Error(event.message || "a part of the page did not load."));
    this.worker.onmessage = ({ data }) => {
      if (data.type === "error") return this.onError(new Error(data.message));
      if (data.type === "state") this.state = data.state;
      if (data.type === "decoded") this.decoded = data;
      if (data.type === this.awaited) this.answered();
      else render();
    };
  }

  close() {
    this.worker?.terminate();
    this.worker = null;
  }

  send(type, data = {}) {
    this.worker.postMessage({ type, ...data });
  }

  ask(type, data, answer) {
    this.send(type, data);
    return new Promise(resolve => Object.assign(this, { awaited: answer, answered: resolve }));
  }
}

const plain = new Side("plain"), guided = new Side("guided"), sides = [plain, guided];
const both = (...message) => Promise.all(sides.map(side => side.ask(...message)));

async function prepare(language) {
  const fresh = sides.filter(side => !side.ready);
  const names = [`${config.packs[language]}.tzf`, "silero_vad.onnx"].filter(name => !guided.files.has(name));
  if (!fresh.length && !names.length) return;
  transfers.clear();
  showProgress("Downloading");
  const files = Promise.all(names.map(async name => [name, await unpacked(await download(`${config.models}${name}.gz`))]));
  files.catch(() => {});  // Awaited below, maybe after it failed.
  if (fresh.length) {
    const [wasm, code, engine] = await Promise.all([
      decoder(), download("whisperlivekit.zip"), fetch("engine.py").then(response => response.text())]);
    const started = both("init", { config, wasm, code: { package: code, engine } }, "ready");
    await files;
    showProgress("Starting Python");
    await started;
    for (const side of sides) side.ready = true;
  }
  for (const [name, data] of await files) {
    for (const side of sides) {
      side.send("file", { name, data });
      side.files.add(name);
    }
  }
  showProgress("Loading the speech model");
}


// The list

const listed = () => [...new Set($("phrases").value.split("\n").map(line => line.trim()).filter(Boolean))]
  .map(text => ({ text, id: text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "") }));

const HOW = $("applied").textContent;
let edited = false, pause;

$("phrases").addEventListener("input", () => {
  edited = true;
  clearTimeout(pause);
  pause = setTimeout(() => {
    if (!running) return;
    const phrases = listed();
    for (const side of sides) side.send("vocabulary", { phrases });
    $("applied").textContent = `${phrases.length} names, in use from now on. What is already written stays.`;
  }, 400);
});

function offer(example) {
  $("about").textContent = example.about;
  if (edited && example === offered) return;  // Keep the changes of the visitor.
  $("phrases").value = example.phrases.join("\n");
  [edited, offered] = [false, example];
}


// What was written

const overlap = (a, b) => Math.min(a.end, b.end) - Math.max(a.start, b.start);
const mentionsOf = side => (side.state?.lines || []).flatMap(line => line.mentions || []);

function write(line, marks) {
  const paragraph = document.createElement("p");
  let at = 0, last = null;
  for (const word of line.words || []) {
    const from = line.text.indexOf(word.word, at);
    if (from < 0) continue;
    const mark = marks.find(({ over }) => overlap(over, word) > (word.end - word.start) / 2);
    const between = line.text.slice(at, from);
    if (mark && mark === last?.mark) {
      last.element.append(between + word.word);
    } else {
      paragraph.append(between);
      const element = mark ? document.createElement(mark.tag) : paragraph;
      element.append(word.word);
      if (mark) paragraph.append(element);
      last = { mark, element };
    }
    at = from + word.word.length;
  }
  paragraph.append(line.text.slice(at));
  return paragraph;
}

function renderSide(side) {
  const text = side.box.querySelector(".text"), count = side.box.querySelector(".count");
  const found = mentionsOf(side);
  const marks = found.map(over => ({ over, tag: "mark" }));
  if (!side.guided) {
    marks.push(...mentionsOf(guided).filter(over => !found.some(other => overlap(over, other) > 0))
      .map(over => ({ over, tag: "s" })));
  }
  const atEnd = text.scrollHeight - text.scrollTop - text.clientHeight < 40;
  const paragraphs = side.state.lines.filter(line => line.text).map(line => write(line, marks));
  if (side.state.buffer_transcription) {
    const open = document.createElement("span");
    open.className = "maybe";
    open.textContent = ` ${side.state.buffer_transcription.trim()}`;
    if (!paragraphs.length) paragraphs.push(document.createElement("p"));
    paragraphs.at(-1).append(open);
  }
  text.replaceChildren(...paragraphs);
  if (atEnd) text.scrollTop = text.scrollHeight;
  count.hidden = false;
  count.textContent = `${found.length} listed ${found.length === 1 ? "name" : "names"}`;
}

function render() {
  for (const side of sides) if (side.state) renderSide(side);
  const line = guided.state?.lines.findLast(({ mentions }) => mentions);
  if (line) {
    const { words, mentions, ...rest } = line;  // The server sends the words only when asked to.
    const short = mentions.map(mention => `    ${JSON.stringify(mention)}`).join(",\n");
    $("json").textContent = `${JSON.stringify(rest, null, 2).slice(0, -2)},\n  "mentions": [\n${short}\n  ]\n}`;
  }
  if (!guided.decoded) return;
  const { samples, seconds } = guided.decoded;
  $("load").textContent = `On this device it computes for ${(seconds * RATE / samples).toFixed(2)} s per second of speech.`;
  const late = sent / RATE - Math.min(...sides.map(side => side.decoded?.samples || 0)) / RATE;
  $("late").hidden = !running || late < LATE;
  $("late").textContent = `This device needs more time than the speech lasts: the text comes ${Math.round(late)} s late.`;
}


// The audio

const bytes = samples => Int16Array.from(samples, sample => Math.max(-1, Math.min(1, sample)) * 32767).buffer;

// Each source calls `push` with 16 kHz samples, and returns when the audio ends or `signal` stops it.
async function recording(context, data, push, signal) {
  const audio = await context.decodeAudioData(data);
  const samples = audio.getChannelData(0);
  const player = new AudioBufferSourceNode(context, { buffer: audio });
  player.connect(context.destination);
  const start = context.currentTime;
  player.start();
  await new Promise(resolve => {
    let at = 0;
    const timer = setInterval(() => {
      const played = Math.min(samples.length, (context.currentTime - start) * RATE);
      for (; at + STEP <= played; at += STEP) push(samples.subarray(at, at + STEP));
      if (played < samples.length && !signal.aborted) return;
      clearInterval(timer);
      push(samples.subarray(at, played));
      resolve();
    }, 50);
  });
  player.stop();
}

async function microphone(context, stream, push, signal) {
  await context.audioWorklet.addModule("pcm_worklet.js");
  const worklet = new AudioWorkletNode(context, "pcm-forwarder");
  const ready = [];
  let sum = 0, count = 0, phase = 0;
  worklet.port.onmessage = ({ data }) => {
    for (const sample of data) {  // Each 16 kHz sample is the average of those it replaces.
      sum += sample;
      count++;
      phase += RATE;
      if (phase < context.sampleRate) continue;
      phase -= context.sampleRate;
      ready.push(sum / count);
      sum = count = 0;
    }
    while (ready.length >= STEP) push(ready.splice(0, STEP));
  };
  const input = context.createMediaStreamSource(stream);
  input.connect(worklet);
  await new Promise(resolve => signal.addEventListener("abort", resolve, { once: true }));
  input.disconnect();
  push(ready);
}


// The buttons

let running = null, sent = 0, offered = null;

function busy(stop) {
  for (const button of document.querySelectorAll("#samples button, #mic, #language")) button.disabled = Boolean(stop);
  $("stop").hidden = !stop;
  $("stop").onclick = stop;
}

async function run(example, language, source) {
  const stop = new AbortController();
  busy(() => stop.abort());
  $("problem").hidden = $("earlier").hidden = true;
  $("applied").textContent = HOW;
  offer(example);
  for (const side of sides) {
    Object.assign(side, { state: null, decoded: null });
    side.box.querySelector(".text").replaceChildren();
    side.box.querySelector(".text").lang = language;
    side.box.querySelector(".text").dataset.empty = "";
    side.box.querySelector(".count").hidden = true;
  }
  // Made in the click: browsers refuse sound to a page that starts it later.
  const context = new AudioContext(source.stream ? {} : { sampleRate: RATE });
  const steps = async () => {
    await prepare(language);
    const phrases = listed();
    await Promise.all(sides.map(side => side.ask("start", { language, phrases, guided: side.guided }, "started")));
    showProgress(null);
    if (stop.signal.aborted) return;
    running = stop;
    sent = 0;
    for (const side of sides) side.box.querySelector(".text").dataset.empty = "Listening…";
    await source.play(context, samples => {
      if (!samples.length) return;
      const pcm = bytes(samples);
      sent += samples.length;
      for (const side of sides) side.send("audio", { pcm });
    }, stop.signal);
    await both("stop", {}, "stopped");
  };
  try {
    await Promise.race([steps(), new Promise((_, reject) => sides.forEach(side => side.open(reject)))]);
  } catch (error) {
    console.error(error);
    $("problem").textContent = `This did not work: ${error.message.replace(/\.$/, "")}. Press a button to try again.`;
    $("problem").hidden = false;
    stop.abort();
    for (const side of sides) Object.assign(side, { ready: false }).close();
  }
  running = null;
  transfers.clear();
  showProgress(null);
  render();
  context.close();
  busy(null);
}

for (const example of examples.recordings) {
  const button = document.createElement("button");
  button.textContent = `▶ ${example.title}`;
  button.lang = example.language;
  button.onclick = () => run(example, example.language, {
    play: async (context, ...rest) =>
      recording(context, await (await fetch(example.audio)).arrayBuffer(), ...rest),
  });
  $("samples").append(button);
  const link = Object.assign(document.createElement("a"), { href: example.link, textContent: example.credit });
  $("credits").append($("credits").childNodes.length ? "; " : "", link);
}

const nameOf = new Intl.DisplayNames(["en"], { type: "language" });
const languages = Object.keys(config.packs).map(code => [nameOf.of(code), code]).sort();
$("language").append(...languages.map(([name, code]) => new Option(name, code)));
$("language").value = [...navigator.languages.map(code => code.split("-")[0]), "en"].find(code => config.packs[code]);

$("mic").onclick = async () => {
  let stream;
  busy(() => {});
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (error) {
    $("problem").textContent = `The microphone did not open: ${error.message.replace(/\.$/, "")}.`;
    $("problem").hidden = false;
    return busy(null);
  }
  await run(examples.microphone, $("language").value, {
    stream, play: (context, ...rest) => microphone(context, stream, ...rest),
  });
  for (const track of stream.getTracks()) track.stop();
};

// Before the first start, the result of an earlier run.
const first = examples.recordings[0];
offer(first);
[plain.state, guided.state] = await json(first.result);
render();
