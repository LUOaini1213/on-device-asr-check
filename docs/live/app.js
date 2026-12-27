"use strict";
const RATE = 16000, PIECE = 1600;
const NAMES = {before: ["As published", "--before"], after: ["Trained here on noise", "--after"]};
const KIND = {quiet: "No noise added", street_mild: "Street, mild", street_strong: "Street, strong", metro_mild: "Metro, mild",
  metro_strong: "Metro, strong", wind_mild: "Wind, mild", wind_strong: "Wind, strong"};
const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
const box = {};
let worker = null, ready = false, clip = null, samples = null, sent = 0, run = 0, listening = null, asking = false, timer = 0;

for (const [name, [title, dot]] of Object.entries(NAMES)) {
  const text = el("p", {className: "text", lang: "zh"}), facts = el("p", {className: "facts"});
  const card = el("div", {className: "model"}, el("h3", {textContent: title}), text, facts);
  card.style.setProperty("--dot", `var(${dot})`);
  box[name] = {text, facts};
  $("pair").append(card);
}

const state = text => { $("state").textContent = text; };

// Only Chinese characters are compared, with the same three double spellings as in the scores.
const FOLD = {"两": "二", "〇": "零", "幺": "一"};
const units = text => [...text].filter(c => /[\u3400-\u9fff〇]/.test(c)).map(c => FOLD[c] || c);

function align(ref, hyp) {
  const cost = Array.from({length: ref.length + 1}, (_, i) => Array.from({length: hyp.length + 1}, (_, j) => i ? (j ? 0 : i) : j));
  for (let i = 1; i <= ref.length; i++) for (let j = 1; j <= hyp.length; j++)
    cost[i][j] = Math.min(cost[i - 1][j - 1] + (ref[i - 1] !== hyp[j - 1]), cost[i - 1][j] + 1, cost[i][j - 1] + 1);
  const path = [];
  let i = ref.length, j = hyp.length;
  while (i || j) {
    if (i && j && cost[i][j] === cost[i - 1][j - 1] + (ref[i - 1] !== hyp[j - 1])) { i--; j--; path.push([ref[i] === hyp[j] ? "" : "bad", hyp[j]]); }
    else if (i && cost[i][j] === cost[i - 1][j] + 1) { i--; path.push(["gone", ref[i]]); }
    else { j--; path.push(["extra", hyp[j]]); }
  }
  return path.reverse();
}

function showMarked(name, text) {
  const path = align(clip.units, units(text));
  box[name].text.replaceChildren(...path.map(([kind, c]) => kind ? el("span", {className: kind, textContent: c}) : c));
  return path.filter(([kind]) => kind).length;
}

function showSentence() {
  $("saidlabel").textContent = "The reader was given";
  $("said").textContent = clip.text;
}

function choose(next) {
  stopMicrophone();
  clip = next;
  run++;
  clearInterval(timer);
  for (const b of $("clips").children) b.setAttribute("aria-pressed", b.value === clip.file);
  $("sound").src = "clips/" + clip.file;
  showSentence();
  samples = null;
  const mine = run;
  fetch("clips/" + clip.file).then(r => r.arrayBuffer()).then(data => {
    if (mine !== run) return;
    const whole = new Int16Array(data, 44); // plain 16-bit sound after a header of 44 bytes
    samples = Float32Array.from(whole, v => v / 32768);
    $("fast").disabled = !ready;
  });
  if (ready || !worker) for (const name in box) { box[name].text.textContent = ""; box[name].facts.textContent = ready ? "Press play." : ""; }
  if (!ready) showSaved();
}

// Without the models the page still shows what they wrote in the scoring run.
function showSaved() {
  for (const name in box) {
    const wrong = showMarked(name, clip.written[name]);
    box[name].facts.textContent = `Saved from the scoring run: ${wrong} of ${clip.units.length} characters wrong.`;
  }
}

function begin() {
  run++;
  sent = 0;
  for (const name in box) { box[name].text.textContent = ""; box[name].facts.textContent = "Listening …"; }
  worker.postMessage({type: "start"});
}

function sendUpTo(place) {
  while (samples && sent < samples.length && (sent + PIECE <= place || place >= samples.length)) {
    worker.postMessage({type: "sound", samples: samples.slice(sent, sent + PIECE)});
    sent += PIECE;
  }
}

function finish() {
  clearInterval(timer);
  worker.postMessage({type: "end", run});
}

$("sound").addEventListener("play", () => {
  if (!ready || !samples) return;
  stopMicrophone();
  showSentence();
  $("sound").currentTime = 0;
  begin();
  clearInterval(timer);
  timer = setInterval(() => sendUpTo($("sound").currentTime * RATE), 50);
});
$("sound").addEventListener("ended", () => { if (ready && samples) { sendUpTo(samples.length); finish(); } });
$("fast").onclick = () => { $("sound").pause(); clearInterval(timer); stopMicrophone(); showSentence(); begin(); sendUpTo(samples.length); finish(); };

async function startMicrophone() {
  $("sound").pause();
  clearInterval(timer);
  const media = await navigator.mediaDevices.getUserMedia({audio: {channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false}});
  let context = null;
  try {
    context = new AudioContext({sampleRate: RATE});
    await context.audioWorklet.addModule("microphone.js");
    const node = new AudioWorkletNode(context, "pieces"), source = context.createMediaStreamSource(media);
    $("sound").pause(); // it may have been started while the browser was asking
    clearInterval(timer);
    begin();
    $("saidlabel").textContent = "Your microphone is on. Speak Mandarin, then press the button again.";
    $("said").textContent = "";
    node.port.onmessage = ({data}) => worker.postMessage({type: "sound", samples: data});
    source.connect(node);
  } catch (error) { // never leave the microphone open when it cannot be used
    for (const track of media.getTracks()) track.stop();
    if (context) context.close();
    throw error;
  }
  listening = {media, context};
  $("mic").textContent = "Stop the microphone";
  $("mic").setAttribute("aria-pressed", "true");
}

function stopMicrophone() {
  if (!listening) return;
  for (const track of listening.media.getTracks()) track.stop();
  listening.context.close();
  listening = null;
  $("saidlabel").textContent = "Your microphone is off.";
  $("mic").textContent = "Use my microphone";
  $("mic").setAttribute("aria-pressed", "false");
  worker.postMessage({type: "end", run});
}
$("mic").onclick = async () => {
  if (listening) return stopMicrophone();
  if (asking) return; // a second press while the browser asks would open the microphone twice
  asking = true;
  try { await startMicrophone(); } catch (error) { state("The microphone is not available: " + error.message); }
  asking = false;
};

$("load").onclick = () => {
  $("load").disabled = true;
  state("Loading the models …");
  worker = new Worker("worker.js");
  worker.onerror = event => { state("The speech engine did not start: " + (event.message || "unknown reason") + " Below is what both models wrote in the scoring run."); worker = null; };
  worker.onmessage = ({data}) => {
    if (data.type === "progress") state(data.starting ? "Starting the engine …" : `Loading the models: ${(data.bytes / 1e6).toFixed(0)} of ${(CLIPS.bytes / 1e6).toFixed(0)} MB`);
    if (data.type === "ready") {
      ready = true;
      $("loader").hidden = true;
      $("mic").disabled = false;
      state("Both models are ready. Choose a recording and press play.");
      choose(clip);
    }
    if (data.type === "missing") { worker = null; state("The model files are not on this server, so nothing is recognised live. Below is what both models wrote in the scoring run."); }
    if (data.type === "error") state("Something went wrong in the speech engine: " + data.message);
    if (data.type === "text" && !box[data.name].closed) {
      box[data.name].text.textContent = data.text;
      box[data.name].facts.textContent = `${data.heard.toFixed(1)} s heard, ${data.spent.toFixed(2)} s of computing.`;
    }
    if (data.type === "done" && data.run === run) for (const [name, result] of Object.entries(data.results)) {
      const speed = `${result.spent.toFixed(2)} s of computing for ${data.sound.toFixed(1)} s of sound (${(result.spent / data.sound).toFixed(2)} s per second).`;
      const mine = $("said").textContent !== "";
      if (mine) box[name].facts.textContent = `${showMarked(name, result.text)} of ${clip.units.length} characters wrong. ${speed}`;
      else { box[name].text.textContent = result.text || "(nothing)"; box[name].facts.textContent = speed; }
    }
  };
  worker.postMessage({type: "load"});
};

for (const c of CLIPS.clips) $("clips").append(el("button", {value: c.file, textContent: `${c.number}. ${KIND[c.condition]}`, onclick() { choose(c); }}));
$("fewer").textContent = CLIPS.fewer_errors_percent;
$("size").textContent = (CLIPS.bytes / 1e6).toFixed(0);
state("Below is what both models wrote in the scoring run. Load the models to hear and see it live.");
choose(CLIPS.clips[0]);
