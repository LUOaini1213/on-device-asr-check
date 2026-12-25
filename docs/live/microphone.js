// Hands the sound of the microphone to the page in pieces of a tenth of a second.
class Pieces extends AudioWorkletProcessor {
  constructor() {
    super();
    this.piece = new Float32Array(1600);
    this.filled = 0;
  }
  process([input]) {
    const samples = input[0];
    if (samples) for (const value of samples) {
      this.piece[this.filled++] = value;
      if (this.filled === this.piece.length) {
        this.port.postMessage(this.piece.slice());
        this.filled = 0;
      }
    }
    return true;
  }
}
registerProcessor("pieces", Pieces);
