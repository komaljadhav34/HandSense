/* HandSense web worker: hosts Pyodide + OpenCV so processing never blocks the UI. */
"use strict";

const PYODIDE_VERSION = "0.28.3";
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const PY_FILES = [
  "handsense/__init__.py",
  "handsense/config.py",
  "handsense/vision.py",
  "handsense/pipeline.py",
  "web_bridge.py",
];

importScripts(PYODIDE_URL + "pyodide.js");

let bridge = null;

function status(text, pct) {
  postMessage({ type: "status", text, pct });
}

async function init() {
  try {
    status("Loading Python runtime (WebAssembly)...", 10);
    const py = await loadPyodide({ indexURL: PYODIDE_URL });

    status("Loading OpenCV + NumPy...", 35);
    await py.loadPackage(["numpy", "opencv-python"]);

    status("Loading HandSense pipeline...", 85);
    py.FS.mkdirTree("/app/handsense");
    await Promise.all(PY_FILES.map(async (f) => {
      const res = await fetch(`py/${f}`, { cache: "no-cache" });
      if (!res.ok) throw new Error(`Failed to fetch py/${f} (${res.status})`);
      py.FS.writeFile(`/app/${f}`, await res.text());
    }));
    py.runPython("import sys; sys.path.insert(0, '/app')");
    bridge = py.pyimport("web_bridge");
    postMessage({ type: "ready", version: bridge.version() });
  } catch (err) {
    postMessage({ type: "error", text: String(err && err.message || err) });
  }
}

onmessage = (ev) => {
  const msg = ev.data;
  if (!bridge) return;
  try {
    switch (msg.type) {
      case "frame": {
        const t0 = performance.now();
        const result = JSON.parse(bridge.process(new Uint8Array(msg.buffer), msg.width, msg.height));
        let mask = null;
        if (msg.wantMask && result.phase === "hand") {
          const shapeProxy = bridge.mask_shape();
          const shape = shapeProxy.toJs();
          shapeProxy.destroy();                 // free Python objects (no leaks)
          const bytes = bridge.mask_bytes();
          mask = { data: bytes.toJs(), h: shape[0], w: shape[1] };
          bytes.destroy();
        }
        result.ms = performance.now() - t0;
        postMessage({ type: "result", result, mask, buffer: msg.buffer },
                    mask ? [msg.buffer, mask.data.buffer] : [msg.buffer]);
        break;
      }
      case "reset":
        bridge.reset();
        break;
      case "threshold":
        postMessage({ type: "threshold", value: bridge.adjust_threshold(msg.delta) });
        break;
    }
  } catch (err) {
    postMessage({ type: "error", text: String(err && err.message || err), buffer: msg.buffer });
  }
};

init();
