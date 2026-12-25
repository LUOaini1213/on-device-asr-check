// Runs both models in one background thread, so the page itself never freezes.
// Messages in:  {type:"load"}, {type:"start"}, {type:"sound", samples}, {type:"end"}
// Messages out: {type:"progress"}, {type:"ready"}, {type:"missing"}, {type:"text"}, {type:"done"}, {type:"error"}
importScripts("engine/sherpa-onnx-asr.js");

const RATE = 16000;
const FILES = {before: "models/published-640.int8.onnx", after: "models/trained-640.int8.onnx"};
const TOKENS = "models/tokens.txt";
let running = {}; // name -> {recogniser, stream, spent, text}
let heard = 0;

function engine() {
  return new Promise((resolve, reject) => {
    self.Module = {
      locateFile: name => "engine/" + name,
      onRuntimeInitialized: () => resolve(self.Module),
      onAbort: reason => reject(new Error(String(reason))),
      print() {}, printErr() {},
    };
    importScripts("engine/sherpa-onnx-wasm-main-asr.js");
  });
}

async function fetchFile(url, onBytes) {
  const reply = await fetch(url);
  if (!reply.ok) throw Object.assign(new Error(url + ": " + reply.status), {missing: true});
  const reader = reply.body.getReader(), parts = [];
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    parts.push(value);
    onBytes(value.length);
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

async function load() {
  // Ask for the files first. If the weights are not on this server, the engine is not needed either.
  let bytes = 0;
  const count = n => postMessage({type: "progress", bytes: bytes += n});
  const tokens = await fetchFile(TOKENS, () => {});
  const models = {};
  for (const [name, url] of Object.entries(FILES)) models[name] = await fetchFile(url, count);
  postMessage({type: "progress", bytes, starting: true});
  const module = await engine();
  module.FS.writeFile("/tokens.txt", tokens);
  for (const [name, data] of Object.entries(models)) {
    module.FS.writeFile(`/${name}.onnx`, data);
    const recogniser = createOnlineRecognizer(module, {
      featConfig: {sampleRate: RATE, featureDim: 80},
      modelConfig: {
        transducer: {encoder: "", decoder: "", joiner: ""}, paraformer: {encoder: "", decoder: ""},
        zipformer2Ctc: {model: `/${name}.onnx`}, nemoCtc: {model: ""}, toneCtc: {model: ""},
        tokens: "/tokens.txt", numThreads: 1, provider: "cpu", debug: 0, modelType: "", modelingUnit: "", bpeVocab: "",
      },
      decodingMethod: "greedy_search", maxActivePaths: 4, enableEndpoint: 0,
      rule1MinTrailingSilence: 2.4, rule2MinTrailingSilence: 1.2, rule3MinUtteranceLength: 20,
      hotwordsFile: "", hotwordsScore: 1.5, ctcFstDecoderConfig: {graph: "", maxActive: 3000}, ruleFsts: "", ruleFars: "",
    });
    module.FS.unlink(`/${name}.onnx`);
    running[name] = {recogniser, stream: null, spent: 0, text: ""};
  }
}

function start() {
  heard = 0;
  for (const one of Object.values(running)) {
    if (one.stream) one.stream.free();
    one.stream = one.recogniser.createStream();
    one.spent = 0;
    one.text = "";
  }
}

function feed(samples) {
  heard += samples.length / RATE;
  for (const [name, one] of Object.entries(running)) {
    const began = performance.now();
    one.stream.acceptWaveform(RATE, samples);
    let stepped = false;
    while (one.recogniser.isReady(one.stream)) {
      one.recogniser.decode(one.stream);
      stepped = true;
    }
    if (stepped) one.text = one.recogniser.getResult(one.stream).text;
    one.spent += performance.now() - began;
    if (stepped) postMessage({type: "text", name, text: one.text, heard, spent: one.spent / 1000});
  }
}

onmessage = async ({data}) => {
  try {
    if (data.type === "load") {
      await load();
      postMessage({type: "ready"});
    } else if (data.type === "start") {
      start();
    } else if (data.type === "sound") {
      feed(data.samples);
    } else if (data.type === "end") {
      const sound = heard;
      feed(new Float32Array(RATE)); // a second of silence, so that the last step can finish
      postMessage({type: "done", run: data.run, sound, results: Object.fromEntries(
        Object.entries(running).map(([name, one]) => [name, {text: one.text, spent: one.spent / 1000}]))});
    }
  } catch (error) {
    postMessage({type: error.missing ? "missing" : "error", message: String(error.message || error)});
  }
};
