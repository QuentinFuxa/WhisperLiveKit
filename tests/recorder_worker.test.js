const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const worker = fs.readFileSync(path.join(__dirname, '../whisperlivekit/web/recorder_worker.js'), 'utf8');

function record(sampleRate, input, blockSize) {
  const chunks = [];
  const self = { postMessage: ({ buffer }) => chunks.push(Buffer.from(buffer)) };
  vm.runInNewContext(worker, { self });
  self.onmessage({ data: { command: 'init', config: { sampleRate } } });
  for (let i = 0; i < input.length; i += blockSize) {
    const buffer = input.slice(i, i + blockSize).buffer;
    self.onmessage({ data: { command: 'record', buffer } });
  }
  return Buffer.concat(chunks);
}

for (const rate of [48000, 44100, 16000]) {
  test(`128-frame worklet blocks preserve PCM at ${rate} Hz`, () => {
    const input = Float32Array.from({ length: rate }, (_, i) => Math.sin(i / 10));
    const pcm = record(rate, input, 128);
    assert.equal(pcm.length / 2, 16000);
    assert.deepEqual(pcm, record(rate, input, input.length));
  });
}
