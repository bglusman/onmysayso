// Mic capture for the PTT page. Runs on the audio thread: mono down-mix (channel 0), a box-filter decimation
// from the context rate to 16 kHz, PCM16 little endian, posted as ~20 ms ArrayBuffers while "start"ed.
// "stop" flushes the tail and answers {flushed: true}, so the page sends turn.end after the last frame.
class PcmCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;      // input samples per output sample (3 at 48 kHz, 2.75625 at 44.1 kHz)
    this.active = false;
    this.phase = 0; this.sum = 0; this.count = 0;
    this.out = new Int16Array(320);       // 20 ms at 16 kHz
    this.n = 0;
    this.port.onmessage = (e) => {
      if (e.data === 'start') { this.phase = 0; this.sum = 0; this.count = 0; this.n = 0; this.active = true; }
      else if (e.data === 'stop') { this.post(); this.active = false; this.port.postMessage({ flushed: true }); }
    };
  }
  post() {
    if (this.n === 0) return;
    const chunk = this.out.slice(0, this.n);
    this.n = 0;
    this.port.postMessage(chunk.buffer, [chunk.buffer]);
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!this.active || !ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.sum += ch[i]; this.count++; this.phase++;
      if (this.phase >= this.ratio) {
        this.phase -= this.ratio;
        const v = Math.max(-1, Math.min(1, this.sum / this.count));
        this.out[this.n++] = v < 0 ? v * 32768 : v * 32767;
        this.sum = 0; this.count = 0;
        if (this.n === this.out.length) this.post();
      }
    }
    return true;
  }
}
registerProcessor('pcm-capture', PcmCapture);
