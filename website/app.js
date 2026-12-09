const canvas = document.getElementById("draw-canvas");
const ctx = canvas.getContext("2d");
const clearTrigger = document.getElementById("clear-trigger");
const confidenceListEl = document.getElementById("confidence-list");

const DIGIT_WORDS = [
  "Zero", "One", "Two", "Three", "Four",
  "Five", "Six", "Seven", "Eight", "Nine"
];

let isDrawing = false;
let currentMode = "draw"; // "draw" (left click) or "erase" (right click)
let lastPos = null;
let weights = null;

// 1. Load weights.json on startup
async function loadWeights() {
  try {
    const response = await fetch("weights.json");
    weights = await response.json();
  } catch (err) {
    console.error("Error loading weights.json:", err);
  }
}

// 2. Render sorted list of words + 2-decimal percentages
function renderConfidenceList(probabilities, isBlank = false) {
  const ranked = probabilities
    .map((prob, digit) => ({ word: DIGIT_WORDS[digit], prob }))
    .sort((a, b) => b.prob - a.prob);

  confidenceListEl.innerHTML = ranked
    .map((item, index) => {
      const pct = isBlank ? 0 : item.prob * 100;
      const isTop = !isBlank && index === 0;
      return `
        <div class="conf-row ${isTop ? "top" : ""}">
          <span class="conf-word">${item.word}</span>
          <span class="conf-pct">${pct.toFixed(2)}%</span>
        </div>
      `;
    })
    .join("");
}

// 3. Option 1: Radial gradient stamp brush (mimics MNIST anti-aliased falloff)
function stampDot(x, y, mode) {
  if (mode === "erase") {
    ctx.fillStyle = "#000000";
    ctx.beginPath();
    ctx.arc(x, y, 2.0, 0, Math.PI * 2);
    ctx.fill();
    return;
  }

  const radius = 1.6; // Total spread in 28x28 pixels
  const grad = ctx.createRadialGradient(x, y, 0.35, x, y, radius);
  grad.addColorStop(0.0, "rgba(255, 255, 255, 0.95)"); // Solid bright core
  grad.addColorStop(0.45, "rgba(255, 255, 255, 0.45)"); // Mid-gray falloff
  grad.addColorStop(1.0, "rgba(255, 255, 255, 0.0)");   // Smooth fade to black

  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fill();
}

// Interpolate points between fast mouse moves so strokes never look dotted
function drawSegment(from, to, mode) {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const dist = Math.hypot(dx, dy);
  const step = 0.25; // Stamp every quarter-pixel for a seamless line

  if (dist === 0) {
    stampDot(from.x, from.y, mode);
    return;
  }

  for (let d = 0; d <= dist; d += step) {
    const t = d / dist;
    stampDot(from.x + dx * t, from.y + dy * t, mode);
  }
}

// 4. Clear canvas & reset predictions
function resetCanvas() {
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  renderConfidenceList(new Array(10).fill(0), true);
}

// 5. Pointer events: Left-click draws, Right-click erases
function getPos(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (e.clientX - rect.left) * (canvas.width / rect.width),
    y: (e.clientY - rect.top) * (canvas.height / rect.height),
  };
}

// Prevent right-click context menu on canvas
canvas.addEventListener("contextmenu", (e) => e.preventDefault());

canvas.addEventListener("pointerdown", (e) => {
  currentMode = e.button === 2 ? "erase" : "draw";
  isDrawing = true;
  lastPos = getPos(e);
  stampDot(lastPos.x, lastPos.y, currentMode);
  runLivePrediction();
});

canvas.addEventListener("pointermove", (e) => {
  if (!isDrawing || !lastPos) return;
  const pos = getPos(e);
  drawSegment(lastPos, pos, currentMode);
  lastPos = pos;
  runLivePrediction();
});

canvas.addEventListener("pointerup", () => {
  isDrawing = false;
  lastPos = null;
});

canvas.addEventListener("pointerleave", () => {
  isDrawing = false;
  lastPos = null;
});

// Keyboard shortcut ('C' or 'c') + click trigger to clear
window.addEventListener("keydown", (e) => {
  if (e.key === "c" || e.key === "C") {
    resetCanvas();
  }
});

clearTrigger.addEventListener("click", resetCanvas);

// 6. Neural network inference
function getInputVector() {
  const imgData = ctx.getImageData(0, 0, 28, 28).data;
  const input = [];
  for (let i = 0; i < imgData.length; i += 4) {
    input.push(imgData[i] / 255);
  }
  return input;
}

function relu(z) {
  return Math.max(0, z);
}

function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - maxLogit));
  const sumExps = exps.reduce((sum, val) => sum + val, 0);
  return exps.map((e) => e / sumExps);
}

function predict(inputVector) {
  const { W1, b1, W2, b2 } = weights;

  const A1 = new Array(W1.length);
  for (let i = 0; i < W1.length; i++) {
    let z = b1[i];
    const row = W1[i];
    for (let j = 0; j < inputVector.length; j++) {
      z += row[j] * inputVector[j];
    }
    A1[i] = relu(z);
  }

  const Z2 = new Array(W2.length);
  for (let i = 0; i < W2.length; i++) {
    let z = b2[i];
    const row = W2[i];
    for (let j = 0; j < A1.length; j++) {
      z += row[j] * A1[j];
    }
    Z2[i] = z;
  }

  return softmax(Z2);
}

function runLivePrediction() {
  if (!weights) return;

  const inputVector = getInputVector();
  const hasInk = inputVector.some((val) => val > 0);

  if (!hasInk) {
    renderConfidenceList(new Array(10).fill(0), true);
    return;
  }

  const probabilities = predict(inputVector);
  renderConfidenceList(probabilities, false);
}

// Initialize app
resetCanvas();
loadWeights();