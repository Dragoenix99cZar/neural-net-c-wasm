const ARCH =[64, 32, 16, 10];
const HI_RES = 64;
const LOW_RES = 8;

let wasm = null;
let hiRes = new Float32Array(HI_RES * HI_RES);
let pixels = new Float32Array(LOW_RES * LOW_RES);
let drawing = false;
let lastPt = null;
let predictedDigit = 0;
let pulsePhase = 0;

// Build 0-9 confidence bars
const probBarsEl = document.getElementById("probBars");
for (let d = 0; d < 10; d++) {
  probBarsEl.innerHTML += `
    <div class="bar-row" id="row-${d}">
      <span>${d}</span>
      <div class="bar-track"><div class="bar-fill" id="bar-${d}" style="width:0%"></div></div>
      <span id="pct-${d}" style="text-align:right">&lt;0.1%</span>
    </div>`;
}

// -------------------------------------------------------------------------
// 1. 360x360 Input Pad (64x64 internal buffer -> centered 8x8 downsampling)
// -------------------------------------------------------------------------
const drawPad = document.getElementById("drawPad");
const pctx = drawPad.getContext("2d");

function downsampleTo8x8() {
  let minR = HI_RES, maxR = -1, minC = HI_RES, maxC = -1;
  for (let r = 0; r < HI_RES; r++) {
    for (let c = 0; c < HI_RES; c++) {
      if (hiRes[r * HI_RES + c] > 0.08) {
        if (r < minR) minR = r;
        if (r > maxR) maxR = r;
        if (c < minC) minC = c;
        if (c > maxC) maxC = c;
      }
    }
  }
  if (maxR < minR) {
    pixels.fill(0);
    return;
  }

  const h = maxR - minR + 1;
  const w = maxC - minC + 1;
  const side = Math.max(h, w) + 4;
  const startR = (minR + maxR) * 0.5 - side * 0.5;
  const startC = (minC + maxC) * 0.5 - side * 0.5;

  for (let lr = 0; lr < LOW_RES; lr++) {
    for (let lc = 0; lc < LOW_RES; lc++) {
      let sum = 0;
      for (let sr = 0; sr < 4; sr++) {
        for (let sc = 0; sc < 4; sc++) {
          const yr = Math.floor(startR + ((lr + (sr + 0.5) / 4) / LOW_RES) * side);
          const xc = Math.floor(startC + ((lc + (sc + 0.5) / 4) / LOW_RES) * side);
          if (yr >= 0 && yr < HI_RES && xc >= 0 && xc < HI_RES) {
            sum += hiRes[yr * HI_RES + xc];
          }
        }
      }
      pixels[lr * LOW_RES + lc] = Math.min(1.0, (sum / 16) * 1.35);
    }
  }
}

function renderPad() {
  const w = drawPad.width;
  const h = drawPad.height;
  pctx.fillStyle = "#f3eee3";
  pctx.fillRect(0, 0, w, h);

  // Warm graph-paper dot grid
  const step = w / 8;
  pctx.fillStyle = "#c9bfae";
  for (let r = 1; r < 8; r++) {
    for (let c = 1; c < 8; c++) {
      pctx.fillRect(c * step - 1, r * step - 1, 2, 2);
    }
  }

  // Charcoal-brown fountain pen ink strokes (#3b3630)
  const cell = w / HI_RES;
  for (let r = 0; r < HI_RES; r++) {
    for (let c = 0; c < HI_RES; c++) {
      const val = hiRes[r * HI_RES + c];
      if (val > 0.01) {
        pctx.fillStyle = `rgba(59, 54, 48, ${val})`;
        pctx.fillRect(Math.floor(c * cell), Math.floor(r * cell), Math.ceil(cell), Math.ceil(cell));
      }
    }
  }
}

function stampBrush(gx, gy) {
  const radius = 2.9;
  const minR = Math.max(0, Math.floor(gy - radius));
  const maxR = Math.min(HI_RES - 1, Math.ceil(gy + radius));
  const minC = Math.max(0, Math.floor(gx - radius));
  const maxC = Math.min(HI_RES - 1, Math.ceil(gx + radius));

  for (let r = minR; r <= maxR; r++) {
    for (let c = minC; c <= maxC; c++) {
      const dist = Math.hypot(c + 0.5 - gx, r + 0.5 - gy);
      if (dist < radius) {
        const alpha = dist < radius * 0.65 ? 1.0 : 1.0 - (dist - radius * 0.65) / (radius * 0.35);
        const idx = r * HI_RES + c;
        hiRes[idx] = Math.min(1.0, Math.max(hiRes[idx], alpha));
      }
    }
  }
}

function paintAt(e) {
  const rect = drawPad.getBoundingClientRect();
  const gx = ((e.clientX - rect.left) / rect.width) * HI_RES;
  const gy = ((e.clientY - rect.top) / rect.height) * HI_RES;

  if (lastPt) {
    const steps = Math.max(1, Math.ceil(Math.hypot(gx - lastPt.x, gy - lastPt.y) * 2));
    for (let s = 1; s <= steps; s++) {
      const t = s / steps;
      stampBrush(lastPt.x + (gx - lastPt.x) * t, lastPt.y + (gy - lastPt.y) * t);
    }
  } else {
    stampBrush(gx, gy);
  }
  lastPt = { x: gx, y: gy };

  downsampleTo8x8();
  renderPad();
  runInference();
}

drawPad.addEventListener("pointerdown", (e) => {
  drawing = true;
  lastPt = null;
  paintAt(e);
});
window.addEventListener("pointermove", (e) => {
  if (drawing) paintAt(e);
});
window.addEventListener("pointerup", () => {
  drawing = false;
  lastPt = null;
});

function clearPad() {
  hiRes.fill(0);
  pixels.fill(0);
  lastPt = null;
  renderPad();
  runInference();
}

document.getElementById("clearBtn").onclick = clearPad;
window.addEventListener("keydown", (e) => {
  if (e.key.toLowerCase() === "c") clearPad();
});

function drawSampleDigit() {
  clearPad();
  const segs = [
    [[28, 12], [14, 34]],
    [[14, 34], [48, 34]],
    [[34, 12], [34, 52]]
  ];
  for (const [p1, p2] of segs) {
    for (let s = 0; s <= 30; s++) {
      const t = s / 30;
      stampBrush(p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t);
    }
  }
  downsampleTo8x8();
  renderPad();
  runInference();
}

// -------------------------------------------------------------------------
// 2. Wasm Forward Pass & Prediction Bars
// -------------------------------------------------------------------------
function runInference() {
  if (!wasm) return;
  const mem = new Float32Array(wasm.memory.buffer);
  mem.set(pixels, wasm.get_input_ptr() / 4);
  predictedDigit = wasm.predict();
  const probsPtr = wasm.get_probs_ptr() / 4;

  const topConf = mem[probsPtr + predictedDigit] * 100;
  document.getElementById("predDigit").textContent = predictedDigit;
  document.getElementById("confText").textContent = `${topConf.toFixed(1)}%`;

  for (let d = 0; d < 10; d++) {
    const p = mem[probsPtr + d] * 100;
    const row = document.getElementById(`row-${d}`);
    row.classList.toggle("active", d === predictedDigit);
    document.getElementById(`bar-${d}`).style.width = `${p}%`;
    document.getElementById(`pct-${d}`).textContent = p < 0.1 ? "<0.1%" : `${p.toFixed(1)}%`;
  }

  const h1Ptr = wasm.get_act_ptr(1) / 4;
  const h2Ptr = wasm.get_act_ptr(2) / 4;
  let act1 = 0, act2 = 0;
  for (let i = 0; i < 32; i++) if (mem[h1Ptr + i] > 0.5) act1++;
  for (let i = 0; i < 16; i++) if (mem[h2Ptr + i] > 0.5) act2++;
  document.getElementById("activeHud").textContent = `${act1} / 32 active  ·  ${act2} / 16 active`;
}

// -------------------------------------------------------------------------
// 3. Right Canvas: Crisp 8x8 Matrix & Inked Network Graph
// -------------------------------------------------------------------------
const netCanvas = document.getElementById("netCanvas");
const nctx = netCanvas.getContext("2d");

function resizeNetCanvas() {
  const rect = netCanvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  netCanvas.width = rect.width * dpr;
  netCanvas.height = rect.height * dpr;
  nctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener("resize", resizeNetCanvas);

function renderNetwork() {
  const w = netCanvas.clientWidth;
  const h = netCanvas.clientHeight;
  nctx.clearRect(0, 0, w, h);

  if (!wasm || w === 0 || h === 0) {
    requestAnimationFrame(renderNetwork);
    return;
  }

  const mem = new Float32Array(wasm.memory.buffer);
  const gridBoxSize = Math.min(148, h * 0.25, w * 0.18);
  const gridLeft = 24;
  const gridTop = (h - gridBoxSize) * 0.5;

  const layerX = [
    gridLeft + gridBoxSize * 0.5,
    w * 0.43,
    w * 0.68,
    w * 0.90
  ];

  const nodes = [];
  const tileStep = gridBoxSize / 8;
  const l0 = [];
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      l0.push({
        x: gridLeft + (c + 0.5) * tileStep,
        y: gridTop + (r + 0.5) * tileStep,
        act: pixels[r * 8 + c]
      });
    }
  }
  nodes.push(l0);

  const padY = 46;
  for (let l = 1; l < ARCH.length; l++) {
    const count = ARCH[l];
    const actPtr = wasm.get_act_ptr(l) / 4;
    const col = [];
    for (let i = 0; i < count; i++) {
      col.push({
        x: layerX[l],
        y: padY + ((i + 0.5) / count) * (h - padY * 2),
        act: mem[actPtr + i] || 0
      });
    }
    nodes.push(col);
  }

  // 1. Cubic Bezier Weight Curves (drawn first so 8x8 tiles stay completely clear on top)
  for (let l = 0; l < ARCH.length - 1; l++) {
    const wPtr = wasm.get_weight_ptr(l) / 4;
    const nextCount = ARCH[l + 1];

    for (let i = 0; i < ARCH[l]; i++) {
      const a = nodes[l][i];
      for (let j = 0; j < nextCount; j++) {
        const weight = mem[wPtr + i * nextCount + j];
        const absW = Math.abs(weight);
        if (absW < (l === 0 ? 0.42 : 0.35)) continue;

        const b = nodes[l + 1][j];
        const signal = a.act * Math.min(1, absW / 1.8);
        const alpha = 0.06 + signal * 0.68;
        const midX = (a.x + b.x) * 0.5;

        nctx.strokeStyle = weight >= 0
          ? `rgba(217, 104, 70, ${alpha})`
          : `rgba(87, 140, 166, ${alpha})`;
        nctx.lineWidth = 0.7 + signal * 1.4;

        nctx.beginPath();
        nctx.moveTo(a.x, a.y);
        nctx.bezierCurveTo(midX, a.y, midX, b.y, b.x, b.y);
        nctx.stroke();

        // Traveling tactile beads (clipped outside the 8x8 tile box)
        if (signal > 0.32) {
          const t = (pulsePhase + i * 0.17 + j * 0.11) % 1;
          const inv = 1 - t;
          const inv2 = inv * inv;
          const inv3 = inv2 * inv;
          const t2 = t * t;
          const t3 = t2 * t;

          const px = inv3 * a.x + 3 * inv2 * t * midX + 3 * inv * t2 * midX + t3 * b.x;
          const py = inv3 * a.y + 3 * inv2 * t * a.y  + 3 * inv * t2 * b.y  + t3 * b.y;

          if (l > 0 || px > gridLeft + gridBoxSize) {
            nctx.fillStyle = weight >= 0 ? "#d96846" : "#578ca6";
            nctx.beginPath();
            nctx.arc(px, py, 2.2, 0, Math.PI * 2);
            nctx.fill();
          }
        }
      }
    }
  }

  // 2. 8x8 Tactile Tile Grid (drawn on top of curves so grid cells remain sharp)
  const tilePad = 1.5;
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const val = pixels[r * 8 + c];
      const red   = Math.round(235 - val * 176);
      const green = Math.round(229 - val * 175);
      const blue  = Math.round(216 - val * 168);
      nctx.fillStyle = `rgb(${red}, ${green}, ${blue})`;
      nctx.beginPath();
      nctx.roundRect(
        gridLeft + c * tileStep + tilePad,
        gridTop + r * tileStep + tilePad,
        tileStep - tilePad * 2,
        tileStep - tilePad * 2,
        3
      );
      nctx.fill();
      nctx.strokeStyle = "#c9bfae";
      nctx.lineWidth = 0.8;
      nctx.stroke();
    }
  }
  // 3. Inked Retro Neurons
  for (let l = 1; l < nodes.length; l++) {
    const layer = nodes[l];
    for (let idx = 0; idx < layer.length; idx++) {
      const n = layer[idx];
      const isWinner = (l === 3 && idx === predictedDigit);
      const radius = l === 3 ? 7.2 : (l === 2 ? 5.2 : 4.2);
      nctx.beginPath();
      nctx.arc(n.x, n.y, radius, 0, Math.PI * 2);
      if (isWinner) {
        nctx.fillStyle = "#d96846";
      } else if (n.act > 0.45) {
        nctx.fillStyle = n.act > 0.75 ? "#dfa048" : "#e8be7a";
      } else {
        nctx.fillStyle = "#fcfaf4";
      }
      nctx.fill();
      nctx.strokeStyle = "#4a433b";
      nctx.lineWidth = 1.3;
      nctx.stroke();
      if (isWinner) {
        nctx.strokeStyle = "#d96846";
        nctx.lineWidth = 1.5;
        nctx.beginPath();
        nctx.arc(n.x, n.y, radius + 3.8, 0, Math.PI * 2);
        nctx.stroke();
      }
      if (l === 3) {
        nctx.fillStyle = isWinner ? "#d96846" : "#857d72";
        nctx.font = isWinner ? "bold 12px monospace" : "12px monospace";
        nctx.fillText(String(idx), n.x + 18, n.y + 4);
      }
    }
  }
  // 4. Layer labels
  nctx.fillStyle = "#857d72";
  nctx.font = "bold 11px monospace";
  nctx.textAlign = "center";
  nctx.fillText("8 × 8 pixels", layerX[0], h - 14);
  nctx.fillText("32 Hidden",    layerX[1], h - 14);
  nctx.fillText("16 Hidden",    layerX[2], h - 14);
  nctx.fillText("Softmax",      layerX[3], h - 14);
  nctx.textAlign = "left";
  pulsePhase = (pulsePhase + 0.01) % 1;
  requestAnimationFrame(renderNetwork);
}
// -------------------------------------------------------------------------
// 4. Boot Wasm Module
// -------------------------------------------------------------------------
async function boot() {
  resizeNetCanvas();
  renderPad();
  const { instance } = await WebAssembly.instantiateStreaming(fetch("infer.wasm"), {
    env: {
      expf: Math.exp,
      sinf: Math.sin,
      cosf: Math.cos,
      asinf: Math.asin
    }
  });
  wasm = instance.exports;
  wasm.init();
  drawSampleDigit();
  requestAnimationFrame(renderNetwork);
}
boot();
