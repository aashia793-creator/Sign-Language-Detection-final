const state = {
  mode: "words",
  cameraType: null, // "local" | "browser" | null
  ws: null,
  browserStream: null,
  browserTimer: null,
  mirror: true,
  dwellSeconds: 0.8,
  autoSpeak: false,
  letterBuffer: [],
  tokens: [],
  finalSentence: "",
  history: [],
  recording: false,
};

const RING_CIRCUMFERENCE = 2 * Math.PI * 26; // ~163.36

const SIGN_GUIDE = [
  { word: "HELLO", type: "Word Sign", desc: "Open palm upright with all 5 fingers extended and spread." },
  { word: "I LOVE YOU", type: "Word Sign", desc: "Thumb, index, and pinky extended; middle and ring fingers curled." },
  { word: "GOOD", type: "Word Sign", desc: "Thumbs-up gesture with all other fingers curled into palm." },
  { word: "BAD", type: "Word Sign", desc: "Thumbs-down gesture pointing downward." },
  { word: "OK", type: "Word Sign", desc: "Touch thumb and index tips in a circle; raise middle, ring, and pinky." },
  { word: "YES", type: "Word Sign", desc: "Closed fist held steady (ASL S/A fist posture)." },
  { word: "NO", type: "Word Sign", desc: "Index and middle fingers extended together while ring and pinky curl." },
  { word: "PEACE", type: "Word Sign", desc: "Index and middle fingers spread apart in a V-shape." },
  { word: "WATER", type: "Word Sign", desc: "Index, middle, and ring fingers extended in a W-shape." },
  { word: "STOP", type: "Word Sign", desc: "Flat upright palm with 4 fingers pressed together and thumb tucked." },
  { word: "PLEASE", type: "Word Sign", desc: "Flat hand held horizontally across the chest." },
  { word: "CALL", type: "Word Sign", desc: "Shaka sign: thumb and pinky extended outward, middle 3 fingers curled." },
  { word: "WHAT", type: "Word Sign", desc: "L-shape: thumb and index finger extended at 90 degrees." },
  { word: "I", type: "Word Sign", desc: "Only index finger pointing upright." },
  { word: "WAIT", type: "Word Sign", desc: "Only pinky finger extended upright." },
  { word: "HELP", type: "Two-Hand Sign", desc: "Show both hands in view (closed fist resting on open palm)." },
  { word: "A–Z LETTERS", type: "Fingerspelling", desc: "Switch to Fingerspell (A-Z) mode to spell custom names & words with live autocomplete!" },
];

// DOM elements
const els = {
  tabs: document.querySelectorAll(".tab-btn"),
  panels: document.querySelectorAll(".tab-panel"),
  modeBtns: document.querySelectorAll(".mode-btn"),
  btnStartLocal: document.getElementById("btnStartLocal"),
  btnStartBrowser: document.getElementById("btnStartBrowser"),
  btnStopCam: document.getElementById("btnStopCam"),
  imageUploadInput: document.getElementById("imageUploadInput"),
  browserVideo: document.getElementById("browserVideo"),
  captureCanvas: document.getElementById("captureCanvas"),
  streamFrame: document.getElementById("streamFrame"),
  placeholderScreen: document.getElementById("placeholderScreen"),
  liveIndicator: document.getElementById("liveIndicator"),
  connectionBadge: document.getElementById("connectionBadge"),
  connectionText: document.getElementById("connectionText"),
  hudSignText: document.getElementById("hudSignText"),
  hudSource: document.getElementById("hudSource"),
  hudConfFill: document.getElementById("hudConfFill"),
  dwellRingFg: document.getElementById("dwellRingFg"),
  dwellPercent: document.getElementById("dwellPercent"),
  candidatesStrip: document.getElementById("candidatesStrip"),
  fpsPill: document.getElementById("fpsPill"),
  dwellSlider: document.getElementById("dwellSlider"),
  dwellValLabel: document.getElementById("dwellValLabel"),
  mirrorToggle: document.getElementById("mirrorToggle"),
  autoSpeakToggle: document.getElementById("autoSpeakToggle"),
  spellingCard: document.getElementById("spellingCard"),
  letterBufferBox: document.getElementById("letterBufferBox"),
  autocompleteChips: document.getElementById("autocompleteChips"),
  wordTokensBox: document.getElementById("wordTokensBox"),
  nextWordChips: document.getElementById("nextWordChips"),
  finalSentenceBox: document.getElementById("finalSentenceBox"),
  historyList: document.getElementById("historyList"),
  btnCommitSpelling: document.getElementById("btnCommitSpelling"),
  btnBackspaceLetter: document.getElementById("btnBackspaceLetter"),
  btnUndoWord: document.getElementById("btnUndoWord"),
  btnClearSentence: document.getElementById("btnClearSentence"),
  btnSpeakSentence: document.getElementById("btnSpeakSentence"),
  btnCopySentence: document.getElementById("btnCopySentence"),
  btnSaveHistory: document.getElementById("btnSaveHistory"),
  btnExportTxt: document.getElementById("btnExportTxt"),
  btnClearHistory: document.getElementById("btnClearHistory"),
  customLabelInput: document.getElementById("customLabelInput"),
  btnRecordSamples: document.getElementById("btnRecordSamples"),
  btnTrainModel: document.getElementById("btnTrainModel"),
  recordProgressWrap: document.getElementById("recordProgressWrap"),
  recordProgressFill: document.getElementById("recordProgressFill"),
  recordProgressText: document.getElementById("recordProgressText"),
  modelStatusText: document.getElementById("modelStatusText"),
  customClassesList: document.getElementById("customClassesList"),
  signGuideGrid: document.getElementById("signGuideGrid"),
  toast: document.getElementById("toast"),
};

function showToast(msg) {
  els.toast.textContent = msg;
  els.toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => els.toast.classList.add("hidden"), 2800);
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || "Request failed");
  return data;
}

function speakText(text) {
  if (!text || !text.trim()) return;
  // Use browser Web Speech API immediately for crisp instant voice, fallback to backend pyttsx3
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.rate = 0.96;
    window.speechSynthesis.speak(utter);
  } else {
    apiJson("/api/speak", {
      method: "POST",
      body: JSON.stringify({ text }),
    }).catch(() => {});
  }
}

// Navigation Tabs
els.tabs.forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    els.tabs.forEach((b) => b.classList.toggle("active", b === btn));
    els.panels.forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
    if (target === "trainer") loadCustomSummary();
  });
});

// Detection Mode Switch
els.modeBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    state.mode = btn.dataset.mode;
    els.modeBtns.forEach((b) => b.classList.toggle("active", b === btn));
    sendStreamConfig();
    showToast(`Switched to ${btn.textContent} mode`);
  });
});

els.dwellSlider.addEventListener("input", (e) => {
  state.dwellSeconds = parseFloat(e.target.value);
  els.dwellValLabel.textContent = `${state.dwellSeconds.toFixed(1)}s`;
  sendStreamConfig();
});

els.mirrorToggle.addEventListener("change", (e) => {
  state.mirror = e.target.checked;
  sendStreamConfig();
});

els.autoSpeakToggle.addEventListener("change", (e) => {
  state.autoSpeak = e.target.checked;
});

function sendStreamConfig() {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(
      JSON.stringify({
        type: "config",
        mode: state.mode,
        mirror: state.mirror,
        dwell: state.dwellSeconds,
      })
    );
  }
}

// Camera Controls
els.btnStartLocal.addEventListener("click", startLocalCamera);
els.btnStartBrowser.addEventListener("click", startBrowserCamera);
els.btnStopCam.addEventListener("click", stopCamera);

function setCameraUiActive(active, label = "LIVE") {
  els.btnStopCam.classList.toggle("hidden", !active);
  els.btnStartLocal.classList.toggle("hidden", active);
  els.btnStartBrowser.classList.toggle("hidden", active);
  els.placeholderScreen.classList.toggle("hidden", active);
  els.streamFrame.classList.toggle("hidden", !active);
  els.liveIndicator.textContent = active ? label : "IDLE";
  els.liveIndicator.classList.toggle("active", active);
  els.connectionText.textContent = active ? `${label} Streaming` : "Ready";
}

function stopCamera() {
  if (state.ws) {
    state.ws.close();
    state.ws = null;
  }
  if (state.browserTimer) {
    clearInterval(state.browserTimer);
    state.browserTimer = null;
  }
  if (state.browserStream) {
    state.browserStream.getTracks().forEach((t) => t.stop());
    state.browserStream = null;
  }
  state.cameraType = null;
  setCameraUiActive(false);
  updateHud({ label: null, confidence: 0, candidates: [], source: "none" }, 0, 0);
}

function startLocalCamera() {
  stopCamera();
  state.cameraType = "local";
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(
    `${proto}://${location.host}/ws/stream?mode=${encodeURIComponent(state.mode)}&mirror=${state.mirror}&dwell=${state.dwellSeconds}`
  );
  state.ws = ws;

  ws.onopen = () => {
    setCameraUiActive(true, "WEBCAM");
    showToast("Local webcam connected!");
  };

  ws.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    if (data.error) {
      showToast(data.error);
      stopCamera();
      return;
    }
    handleVisionPayload(data);
  };

  ws.onclose = () => {
    if (state.cameraType === "local") stopCamera();
  };
}

async function startBrowserCamera() {
  stopCamera();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: "user" },
      audio: false,
    });
    state.browserStream = stream;
    state.cameraType = "browser";
    els.browserVideo.srcObject = stream;
    await els.browserVideo.play();

    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/browser`);
    state.ws = ws;

    ws.onopen = () => {
      setCameraUiActive(true, "BROWSER CAM");
      sendStreamConfig();
      const canvas = els.captureCanvas;
      canvas.width = 640;
      canvas.height = 480;
      const ctx = canvas.getContext("2d");

      state.browserTimer = setInterval(() => {
        if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
        if (els.browserVideo.readyState < 2) return;
        ctx.drawImage(els.browserVideo, 0, 0, canvas.width, canvas.height);
        const dataUrl = canvas.toDataURL("image/jpeg", 0.72);
        state.ws.send(JSON.stringify({ type: "frame", image: dataUrl }));
      }, 65);
    };

    ws.onmessage = (ev) => {
      const data = JSON.parse(ev.data);
      handleVisionPayload(data);
    };

    ws.onclose = () => {
      if (state.cameraType === "browser") stopCamera();
    };
  } catch (err) {
    showToast("Browser camera permission denied or unavailable.");
  }
}

// Image Upload Prediction
els.imageUploadInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  form.append("mode", state.mode);
  try {
    const res = await fetch("/api/predict_image", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Image prediction failed");
    stopCamera();
    els.placeholderScreen.classList.add("hidden");
    els.streamFrame.classList.remove("hidden");
    els.streamFrame.src = data.frame;
    updateHud(data.detection, 1.0, 0);
    if (data.detection?.label) {
      await acceptDetectedSign(data.detection.label);
      showToast(`Detected: ${data.detection.label}`);
    } else {
      showToast("No hand gesture recognized in image.");
    }
  } catch (err) {
    showToast(err.message);
  }
  e.target.value = "";
});

function handleVisionPayload(data) {
  if (data.frame) {
    els.streamFrame.src = data.frame;
  }
  updateHud(data.detection, data.dwell_progress || 0, data.fps || 0);
  if (data.locked_token) {
    acceptDetectedSign(data.locked_token);
  }
}

function updateHud(det, dwellProgress, fps) {
  const label = det?.label || null;
  const conf = det?.confidence || 0;
  const source = det?.source || "none";
  const candidates = det?.candidates || [];

  els.hudSignText.textContent = label || "Waiting for hand...";
  els.hudSource.textContent = source !== "none" ? source : "—";
  els.hudConfFill.style.width = `${Math.round(conf * 100)}%`;
  els.fpsPill.textContent = `${fps.toFixed ? fps.toFixed(1) : fps} FPS`;

  const clamped = Math.max(0, Math.min(1, dwellProgress));
  els.dwellRingFg.style.strokeDashoffset = `${RING_CIRCUMFERENCE * (1 - clamped)}`;
  els.dwellPercent.textContent = clamped > 0.05 ? `${Math.round(clamped * 100)}%` : "HOLD";

  els.candidatesStrip.innerHTML = candidates
    .map((c) => `<span class="cand-pill">${c.label} <strong>${Math.round(c.confidence * 100)}%</strong></span>`)
    .join("");
}

// Sentence & Word Logic
async function acceptDetectedSign(sign) {
  const clean = sign.trim().toUpperCase();
  if (!clean) return;

  if (clean === "SPACE") {
    commitLetterBuffer();
    return;
  }
  if (clean === "BACKSPACE") {
    if (state.letterBuffer.length > 0) {
      state.letterBuffer.pop();
    } else if (state.tokens.length > 0) {
      state.tokens.pop();
    }
    await refreshPredictions();
    return;
  }

  // Single letter in fingerspell mode goes into letter buffer
  if (state.mode === "letters" && clean.length === 1 && /^[A-Z]$/.test(clean)) {
    state.letterBuffer.push(clean);
  } else {
    if (state.letterBuffer.length > 0) {
      commitLetterBuffer(false);
    }
    state.tokens.push(clean);
    if (state.autoSpeak) speakText(clean);
  }

  await refreshPredictions();
}

function commitLetterBuffer(refresh = true) {
  if (state.letterBuffer.length === 0) return;
  const word = state.letterBuffer.join("");
  state.letterBuffer = [];
  state.tokens.push(word);
  if (state.autoSpeak) speakText(word);
  if (refresh) refreshPredictions();
}

async function refreshPredictions() {
  renderTokensAndLetters();
  try {
    const prefix = state.letterBuffer.join("");
    const data = await apiJson("/api/nlp/predict", {
      method: "POST",
      body: JSON.stringify({
        tokens: state.tokens,
        prefix,
      }),
    });
    state.finalSentence = data.sentence || "";
    renderAutocomplete(data.autocomplete || []);
    renderNextWords(data.next_words || []);
    renderFinalSentence(state.finalSentence);
  } catch (err) {
    console.error(err);
  }
}

function renderTokensAndLetters() {
  if (state.letterBuffer.length === 0) {
    els.letterBufferBox.innerHTML = `<span class="muted-placeholder">Spell letters A–Z to autocomplete words...</span>`;
  } else {
    els.letterBufferBox.innerHTML = state.letterBuffer
      .map((ch) => `<span class="letter-chip">${ch}</span>`)
      .join("");
  }

  if (state.tokens.length === 0) {
    els.wordTokensBox.innerHTML = `<span class="muted-placeholder">Recognized hand gestures will appear here as words...</span>`;
  } else {
    els.wordTokensBox.innerHTML = state.tokens
      .map(
        (tok, idx) =>
          `<span class="token-pill">${tok}<button title="Remove" onclick="removeToken(${idx})">×</button></span>`
      )
      .join("");
  }
}

window.removeToken = async (idx) => {
  state.tokens.splice(idx, 1);
  await refreshPredictions();
};

function renderAutocomplete(words) {
  els.autocompleteChips.innerHTML = words
    .map(
      (w) =>
        `<button class="pred-chip" onclick="selectAutocomplete('${w}')">${w}</button>`
    )
    .join("");
}

window.selectAutocomplete = async (word) => {
  state.letterBuffer = [];
  state.tokens.push(word);
  if (state.autoSpeak) speakText(word);
  await refreshPredictions();
};

function renderNextWords(items) {
  els.nextWordChips.innerHTML = items
    .map(
      (item) =>
        `<button class="pred-chip" onclick="selectNextWord('${item.word}')">${item.word}<span>${Math.round(
          item.confidence * 100
        )}%</span></button>`
    )
    .join("");
}

window.selectNextWord = async (word) => {
  if (state.letterBuffer.length > 0) commitLetterBuffer(false);
  state.tokens.push(word);
  if (state.autoSpeak) speakText(word);
  await refreshPredictions();
};

function renderFinalSentence(sentence) {
  if (!sentence) {
    els.finalSentenceBox.innerHTML = `<span class="muted-placeholder">Your predicted sentence will appear here...</span>`;
  } else {
    els.finalSentenceBox.textContent = sentence;
  }
}

// Action Buttons
els.btnCommitSpelling.addEventListener("click", () => commitLetterBuffer(true));
els.btnBackspaceLetter.addEventListener("click", async () => {
  state.letterBuffer.pop();
  await refreshPredictions();
});
els.btnUndoWord.addEventListener("click", async () => {
  if (state.letterBuffer.length > 0) state.letterBuffer.pop();
  else state.tokens.pop();
  await refreshPredictions();
});
els.btnClearSentence.addEventListener("click", async () => {
  state.letterBuffer = [];
  state.tokens = [];
  await refreshPredictions();
});

els.btnSpeakSentence.addEventListener("click", () => {
  if (!state.finalSentence) {
    showToast("No sentence to speak yet.");
    return;
  }
  speakText(state.finalSentence);
});

els.btnCopySentence.addEventListener("click", async () => {
  if (!state.finalSentence) return;
  await navigator.clipboard.writeText(state.finalSentence);
  showToast("Copied sentence to clipboard!");
});

els.btnSaveHistory.addEventListener("click", async () => {
  if (!state.finalSentence) return;
  state.history.unshift({
    time: new Date().toLocaleTimeString(),
    gloss: state.tokens.join(" "),
    sentence: state.finalSentence,
  });
  renderHistory();
  state.tokens = [];
  state.letterBuffer = [];
  await refreshPredictions();
  showToast("Saved sentence to transcript!");
});

function renderHistory() {
  if (state.history.length === 0) {
    els.historyList.innerHTML = `<li class="muted-placeholder">Saved sentences will appear here.</li>`;
    return;
  }
  els.historyList.innerHTML = state.history
    .map(
      (h, i) => `
      <li class="history-item">
        <div>
          <strong>${h.sentence}</strong>
          <div style="font-size:0.74rem;color:#94a3b8;">Gloss: ${h.gloss} • ${h.time}</div>
        </div>
        <button class="btn-xs" onclick="speakHistory(${i})">🔊</button>
      </li>`
    )
    .join("");
}

window.speakHistory = (idx) => speakText(state.history[idx]?.sentence || "");

els.btnClearHistory.addEventListener("click", () => {
  state.history = [];
  renderHistory();
});

els.btnExportTxt.addEventListener("click", () => {
  const lines = state.history.map((h) => `[${h.time}] (${h.gloss}) -> ${h.sentence}`);
  if (state.finalSentence) {
    lines.unshift(`[CURRENT] (${state.tokens.join(" ")}) -> ${state.finalSentence}`);
  }
  if (lines.length === 0) {
    showToast("Nothing to export yet.");
    return;
  }
  const blob = new Blob([lines.join("\n")], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "signflow_transcript.txt";
  a.click();
});

// Custom Sign Trainer
async function loadCustomSummary() {
  try {
    const data = await apiJson("/api/train/summary");
    const entries = Object.entries(data.samples || {});
    if (entries.length === 0) {
      els.customClassesList.innerHTML = `<p class="muted-placeholder">No custom signs recorded yet.</p>`;
    } else {
      els.customClassesList.innerHTML = entries
        .map(
          ([lbl, count]) => `
          <div class="custom-class-row">
            <div><strong>${lbl}</strong> <span style="color:#94a3b8;font-size:0.82rem;">(${count} samples)</span></div>
            <button class="btn-xs btn-xs-danger" onclick="deleteCustomClass('${lbl}')">Delete</button>
          </div>`
        )
        .join("");
    }
    if (data.trained_labels?.length >= 2) {
      els.modelStatusText.textContent = `Trained on ${data.trained_labels.length} custom words: ${data.trained_labels.join(", ")}`;
    }
  } catch (err) {
    console.error(err);
  }
}

window.deleteCustomClass = async (label) => {
  await apiJson(`/api/train/class/${encodeURIComponent(label)}`, { method: "DELETE" });
  await loadCustomSummary();
  showToast(`Deleted custom sign "${label}"`);
};

els.btnRecordSamples.addEventListener("click", async () => {
  const label = els.customLabelInput.value.trim().toUpperCase();
  if (!label) {
    showToast("Please enter a word label first.");
    return;
  }
  if (!state.cameraType) {
    showToast("Please start the Webcam in Live Studio first!");
    return;
  }
  state.recording = true;
  els.recordProgressWrap.classList.remove("hidden");
  let captured = 0;
  const target = 30;

  for (let step = 0; step < 50 && captured < target; step++) {
    try {
      const res = await apiJson("/api/train/capture", {
        method: "POST",
        body: JSON.stringify({ label }),
      });
      if (res.captured) {
        captured++;
        els.recordProgressFill.style.width = `${(captured / target) * 100}%`;
        els.recordProgressText.textContent = `Recording "${label}": ${captured} / ${target} samples`;
      }
    } catch {
      // Wait if hand momentarily out of frame
    }
    await new Promise((r) => setTimeout(r, 70));
  }

  state.recording = false;
  await loadCustomSummary();
  showToast(
    captured >= 10
      ? `Recorded ${captured} samples for "${label}"!`
      : `Could not detect hand clearly. Ensure hand is visible in webcam.`
  );
});

els.btnTrainModel.addEventListener("click", async () => {
  try {
    const res = await apiJson("/api/train/fit", { method: "POST" });
    els.modelStatusText.textContent = `Model trained! Accuracy: ${res.train_accuracy}% across ${res.total_samples} samples (${res.labels.join(", ")})`;
    await loadCustomSummary();
    showToast(`ML Model Trained (${res.train_accuracy}% accuracy)!`);
  } catch (err) {
    showToast(err.message);
  }
});

// Populate Sign Guide
function initSignGuide() {
  els.signGuideGrid.innerHTML = SIGN_GUIDE.map(
    (item) => `
    <div class="guide-card">
      <div class="guide-type">${item.type}</div>
      <div class="guide-word">${item.word}</div>
      <p>${item.desc}</p>
    </div>`
  ).join("");
}

initSignGuide();
refreshPredictions();
loadCustomSummary();
