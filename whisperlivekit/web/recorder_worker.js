let sampleRate = 48000;
let targetSampleRate = 16000;
let phase = 0;
let sum = 0;
let count = 0;

self.onmessage = function (e) {
  switch (e.data.command) {
    case 'init':
      init(e.data.config);
      break;
    case 'record':
      record(e.data.buffer);
      break;
  }
};

function init(config) {
  sampleRate = config.sampleRate;
  targetSampleRate = config.targetSampleRate || 16000;
  phase = 0;
  sum = 0;
  count = 0;
}

function record(inputBuffer) {
  const buffer = new Float32Array(inputBuffer);
  const resampledBuffer = resample(buffer, sampleRate, targetSampleRate);
  // An empty WebSocket frame signals end of stream.
  if (!resampledBuffer.length) return;
  const pcmBuffer = toPCM(resampledBuffer);
  self.postMessage({ buffer: pcmBuffer }, [pcmBuffer]);
}

function resample(buffer, from, to) {
  if (from === to) {
    return buffer;
  }
  const result = new Float32Array(Math.floor((phase + buffer.length * to) / from));
  let length = 0;
  // Keep the unfinished average and fractional position across worklet blocks.
  for (const sample of buffer) {
    sum += sample;
    count++;
    phase += to;
    if (phase >= from) {
      const average = sum / count;
      while (phase >= from) {
        result[length++] = average;
        phase -= from;
      }
      sum = 0;
      count = 0;
    }
  }
  return result;
}

function toPCM(input) {
  const buffer = new ArrayBuffer(input.length * 2);
  const view = new DataView(buffer);
  for (let i = 0; i < input.length; i++) {
    const s = Math.max(-1, Math.min(1, input[i]));
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return buffer;
}
