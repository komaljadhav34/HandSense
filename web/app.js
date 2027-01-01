/* HandSense live demo: camera capture, worker round-trips, overlay rendering. */
"use strict";

const W = 640, H = 480;
const $ = (id) => document.getElementById(id);
const view = $("view"), ctx = view.getContext("2d");
const maskCanvas = $("mask"), maskCtx = maskCanvas.getContext("2d");
const grab = document.createElement("canvas");
grab.width = W; grab.height = H;
const grabCtx = grab.getContext("2d", { willReadFrequently: true });

const state = {
  ready: false, running: false, busy: false, showMask: false,
  result: null, video: null, freeBuffers: [],
  procTimes: [], lastResultAt: 0, fps: 0, newFrame: true, cameraFps: null,
};
// exposed for automated browser tests
window.__handsense = state;

const worker = new Worker("worker.js");
const HAS_RVFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;

// ── worker messages ─────────────────────────────────────────────────────────
worker.onmessage = (ev) => {
  const m = ev.data;
  switch (m.type) {
    case "status":
      $("loadText").textContent = m.text;
      $("loadBar").style.width = m.pct + "%";
      break;
    case "ready":
      state.ready = true;
      $("loadBar").style.width = "100%";
      $("spinner").classList.add("done");
      $("loadText").textContent = "Ready. Allow camera access when asked.";
      $("startBtn").disabled = false;
      $("state").textContent = "Ready";
      $("version").textContent = "HandSense " + m.version + " · Pyodide (WebAssembly)";
      break;
    case "result":
      state.busy = false;
      if (m.buffer) state.freeBuffers.push(m.buffer);
      onResult(m.result, m.mask);
      break;
    case "threshold":
      $("thr").textContent = m.value;
      break;
    case "error":
      state.busy = false;
      if (m.buffer) state.freeBuffers.push(m.buffer);
      showError("Processing error: " + m.text);
      break;
  }
};
worker.onerror = (e) => showError("Worker failed to start: " + (e.message || e));

function showError(text) {
  console.error(text);
  $("overlay").hidden = false;
  $("spinner").classList.add("done");
  $("loadText").textContent = text;
  $("state").textContent = "Error";
  $("state").className = "state warn";
}

// ── camera ──────────────────────────────────────────────────────────────────
async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("This browser does not support camera access (needs HTTPS and a modern browser).");
    return;
  }
  $("startBtn").disabled = true;
  $("overlay").hidden = false;
  $("state").className = "state";
  $("loadText").textContent = "Waiting for camera permission...";
  try {
    const stream = await openCamera();
    const video = document.createElement("video");
    video.playsInline = true;
    video.muted = true;
    video.srcObject = stream;
    await video.play();
    state.video = video;
    state.running = true;
    const settings = stream.getVideoTracks()[0].getSettings();
    state.cameraFps = settings.frameRate ? Math.round(settings.frameRate) : null;
    if (HAS_RVFC) {
      // fires exactly once per frame delivered by the camera
      const onFrame = () => { state.newFrame = true; video.requestVideoFrameCallback(onFrame); };
      video.requestVideoFrameCallback(onFrame);
    }
    $("overlay").hidden = true;
    for (const id of ["resetBtn", "thrDown", "thrUp", "maskBtn"]) $(id).disabled = false;
    requestAnimationFrame(loop);
  } catch (err) {
    $("startBtn").disabled = false;
    const name = err && err.name;
    showError(name === "NotAllowedError" ? "Camera permission was denied. Click the camera icon in the address bar, allow access, then try again."
            : name === "NotFoundError" ? "No camera was found on this device."
            : name === "NotReadableError" ? "Your camera is being used by another app (e.g. Teams, Zoom, the Camera app or another browser tab). Close it, then click Try again."
            : name === "OverconstrainedError" ? "Your camera does not support the requested video mode."
            : "Could not start the camera: " + (err && err.message || err));
    $("startBtn").textContent = "Try again";
    $("startBtn").disabled = false;
  }
}

// Windows often releases a camera a moment after another app lets go of it,
// so retry "device busy" errors a few times before reporting them.
async function openCamera(retries = 3) {
  const constraints = {
    video: { width: { ideal: W }, height: { ideal: H }, facingMode: "user" },
    audio: false,
  };
  for (let attempt = 0; ; attempt++) {
    try {
      return await navigator.mediaDevices.getUserMedia(constraints);
    } catch (err) {
      const busy = err && (err.name === "NotReadableError" || err.name === "AbortError");
      if (!busy || attempt >= retries) throw err;
      $("loadText").textContent = `Camera busy, retrying (${attempt + 1}/${retries})...`;
      await new Promise((r) => setTimeout(r, 800));
    }
  }
}

// ── main loop: draw video every frame, send a frame whenever the worker is idle ──
function drawMirrored(target, video) {
  target.save();
  target.translate(W, 0);
  target.scale(-1, 1);
  // cover-fit the camera image into 640x480
  const vw = video.videoWidth, vh = video.videoHeight;
  const s = Math.max(W / vw, H / vh);
  const dw = vw * s, dh = vh * s;
  target.drawImage(video, (W - dw) / 2, (H - dh) / 2, dw, dh);
  target.restore();
}

function loop() {
  if (!state.running) return;
  const v = state.video;
  if (v.readyState >= 2 && v.videoWidth) {
    drawMirrored(ctx, v);
    // Only analyse *new* camera frames: re-processing duplicates would make
    // calibration (50 frames) finish faster than the camera actually delivers.
    if (!state.busy && state.newFrame) {
      if (HAS_RVFC) state.newFrame = false;
      drawMirrored(grabCtx, v);
      const img = grabCtx.getImageData(0, 0, W, H);
      state.busy = true;
      worker.postMessage({ type: "frame", buffer: img.data.buffer, width: W, height: H,
                           wantMask: state.showMask }, [img.data.buffer]);
    }
    drawOverlay(state.result);
  }
  requestAnimationFrame(loop);
}

// ── results ─────────────────────────────────────────────────────────────────
function onResult(r, mask) {
  state.result = r;
  const now = performance.now();
  if (state.lastResultAt) {
    const inst = 1000 / Math.max(now - state.lastResultAt, 1);
    state.fps = state.fps ? 0.9 * state.fps + 0.1 * inst : inst;
  }
  state.lastResultAt = now;
  state.procTimes.push(r.ms);
  if (state.procTimes.length > 30) state.procTimes.shift();

  const countEl = $("count"), stateEl = $("state");
  $("thr").textContent = r.threshold;
  if (r.phase === "calibrating") {
    setEmpty(countEl);
    stateEl.textContent = `Learning background ${Math.round(r.progress * 100)}%`;
    stateEl.className = "state warn";
  } else if (r.phase === "no_hand") {
    setEmpty(countEl);
    stateEl.textContent = "Show your hand in the box";
    stateEl.className = "state";
  } else {
    countEl.textContent = r.count; countEl.dataset.count = r.count;
    countEl.classList.remove("empty");
    stateEl.textContent = "Hand detected";
    stateEl.className = "state good";
  }
  stateEl.dataset.phase = r.phase;

  if (state.showMask) drawMask(mask, r);
  const avg = state.procTimes.reduce((a, b) => a + b, 0) / state.procTimes.length;
  $("stats").textContent = `${state.fps.toFixed(1)} FPS processed · ${avg.toFixed(1)} ms/frame`
    + (state.cameraFps ? ` · camera ${state.cameraFps} FPS` : "");
}

function setEmpty(el) {
  el.textContent = "–"; el.dataset.count = ""; el.classList.add("empty");
}

function drawMask(mask, r) {
  const [l, t, rr, b] = r.roi;
  const w = rr - l, h = b - t;
  if (maskCanvas.width !== w || maskCanvas.height !== h) { maskCanvas.width = w; maskCanvas.height = h; }
  if (!mask) { maskCtx.fillStyle = "#000"; maskCtx.fillRect(0, 0, w, h); return; }
  const img = maskCtx.createImageData(mask.w, mask.h);
  for (let i = 0, j = 0; i < mask.data.length; i++, j += 4) {
    const v = mask.data[i];
    img.data[j] = img.data[j + 1] = img.data[j + 2] = v;
    img.data[j + 3] = 255;
  }
  maskCtx.putImageData(img, 0, 0);
}

function drawOverlay(r) {
  if (!r) return;
  const [l, t, rr, b] = r.roi;
  ctx.lineWidth = 3;
  ctx.strokeStyle = "#2f8bff";
  ctx.strokeRect(l, t, rr - l, b - t);

  ctx.font = "700 22px system-ui, sans-serif";
  ctx.lineJoin = "round";
  const label = (txt, color) => {
    ctx.lineWidth = 5; ctx.strokeStyle = "rgba(0,0,0,.7)";
    ctx.strokeText(txt, l, Math.max(t - 12, 26));
    ctx.fillStyle = color; ctx.fillText(txt, l, Math.max(t - 12, 26));
  };

  if (r.phase === "calibrating") {
    label("Keep hands out of the box...", "#ffb020");
    ctx.fillStyle = "rgba(0,0,0,.6)";
    ctx.fillRect(l, b + 8, rr - l, 10);
    ctx.fillStyle = "#34d17f";
    ctx.fillRect(l, b + 8, (rr - l) * r.progress, 10);
  } else if (r.phase === "no_hand") {
    label("No hand in box", "#ffb020");
  } else {
    if (r.contour && r.contour.length) {
      ctx.beginPath();
      ctx.moveTo(r.contour[0][0], r.contour[0][1]);
      for (const [x, y] of r.contour) ctx.lineTo(x, y);
      ctx.closePath();
      ctx.lineWidth = 3; ctx.strokeStyle = "#22dd66"; ctx.stroke();
    }
    for (const [x, y] of r.tips || []) {
      ctx.beginPath(); ctx.arc(x, y, 9, 0, Math.PI * 2);
      ctx.fillStyle = "#ff3344"; ctx.fill();
      ctx.lineWidth = 2.5; ctx.strokeStyle = "#fff"; ctx.stroke();
    }
    ctx.font = "800 44px system-ui, sans-serif";
    ctx.lineWidth = 6; ctx.strokeStyle = "rgba(0,0,0,.7)";
    const txt = `Count: ${r.count}`, y = Math.max(t - 14, 48);
    ctx.strokeText(txt, l, y);
    ctx.fillStyle = "#ffe14d"; ctx.fillText(txt, l, y);
  }
}

// ── controls ────────────────────────────────────────────────────────────────
function recalibrate() { worker.postMessage({ type: "reset" }); state.result = null; }
function threshold(delta) { worker.postMessage({ type: "threshold", delta }); }
function toggleMask() {
  state.showMask = !state.showMask;
  maskCanvas.hidden = !state.showMask;
  $("maskBtn").setAttribute("aria-pressed", String(state.showMask));
}

$("startBtn").addEventListener("click", startCamera);
$("resetBtn").addEventListener("click", recalibrate);
$("thrUp").addEventListener("click", () => threshold(5));
$("thrDown").addEventListener("click", () => threshold(-5));
$("maskBtn").addEventListener("click", toggleMask);
document.addEventListener("keydown", (e) => {
  if (!state.running || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "r") recalibrate();
  else if (k === "+" || k === "=") threshold(5);
  else if (k === "-" || k === "_") threshold(-5);
  else if (k === "d") toggleMask();
});
