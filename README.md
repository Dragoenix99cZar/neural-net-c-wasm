# neural-net-c-wasm
HanddigitRecog in C-Wasm Workflow

Demo
> [Demo 1](https://dragoenix99czar.github.io/neural-net-c-wasm/)

<img src="./screenshots/brave_3EGfoUogtU.webp" width=400>


Here is a complete README.md documenting the C-to-WebAssembly neural network training and interactive browser visualization pipeline, citing tsoding/nn.h.
markdown
## Handwritten Digit Recognition (`C` → `WebAssembly` → `HTML5 Canvas`)

A freestanding, zero-dependency handwritten digit classifier (`0–9`) trained natively in C using **[`tsoding/nn.h`](https://github.com/tsoding/nn.h)** and compiled directly to WebAssembly (`clang --target=wasm32 -nostdlib`) without Emscripten.

Includes an interactive, retro-tactile HTML5 `<canvas>` interface that visualizes real-time forward propagation, neuron activations, and cubic Bezier weight connections as you draw.

---

## Credits & Attribution

* **Neural Network Engine**: Built on [`nn.h`](https://github.com/tsoding/nn.h/blob/master/nn.h) by Alexey Kutepov ([Tsoding](https://github.com/tsoding)) — a single-header C library featuring arena-based memory management (`Region`), matrix operations (`Mat`/`Row`), and backpropagation.
* **Dataset**: Trained on the [THE MNIST DATABASE of handwritten digits](https://web.archive.org/web/20200430193701/http://yann.lecun.com/exdb/mnist/) (`60,000` training images, `10,000` test images).
    > Yann LeCun, Courant Institute, NYU,

    > Corinna Cortes, Google Labs, New York,
    
    > Christopher J.C. Burges, Microsoft Research, Redmond

* Inspired by [neural-network-from-scratch
](https://github.com/LalithPedaballi/neural-network-from-scratch)

---

## System Architecture & Workflow

The pipeline separates heavy training on native hardware from ultra-lightweight inference in the browser:
```text
┌───────────────────────────┐
│   MNIST IDX Dataset       │  (60,000 28×28 grayscale images)
└─────────────┬─────────────┘
              │  Bounding-box crop + 4×4 supersampled downsample
              ▼
┌───────────────────────────┐
│   train_native.c (GCC)    │  Trains 64 → 32 → 16 → 10 MLP via nn.h
└─────────────┬─────────────┘
              │  Exports C float arrays
              ▼
┌───────────────────────────┐
│   model_weights.h         │  Static weights, biases, & loss history
└─────────────┬─────────────┘
              │  Compiled with clang --target=wasm32 -nostdlib
              ▼
┌───────────────────────────┐
│   infer.wasm (~15 KB)     │  Freestanding Wasm module (no libc/Emscripten)
└─────────────┬─────────────┘
              │  Shared Float32Array linear memory
              ▼
┌───────────────────────────┐
│   index.html / app.js     │  360×360 sketchpad + real-time network graph
└───────────────────────────┘

```
### Network Topology (`2,778` Total Parameters)

| Layer | Dimensions | Activation | Parameters | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Input** | `64` (`8 × 8`) | Normalized `[0, 1]` | — | Bounding-box centered, supersampled digit grid |
| **Hidden 1** | `32` | Sigmoid (`ACT_SIG`) | `64 × 32 + 32 = 2,080` | Low-level stroke and edge detectors |
| **Hidden 2** | `16` | Sigmoid (`ACT_SIG`) | `32 × 16 + 16 = 528` | Composite loop and structural feature detectors |
| **Output** | `10` | Sigmoid + Softmax | `16 × 10 + 10 = 170` | Digit class probabilities (`0` through `9`) |

---

## Core Logic & Implementation Details

### 1. Freestanding Wasm Without Emscripten (`infer_wasm.c`)
`nn.h` relies on arena allocation (`Region`) and allows overriding standard library hooks, making it ideal for bare-metal `wasm32`:
* **Bump Allocator**: Overrides `NN_MALLOC` with a simple 8-byte aligned allocator starting at LLVM's `__heap_base` symbol.
* **Expression Assertions**: Overrides `NN_ASSERT(cond)` using `((cond) ? (void)0 : __builtin_trap())` so assertions work inside `nn.h`'s comma expressions (`NN_INPUT`, `region_reset`) and trigger clean Wasm traps on failure.
* **Freestanding Intrinsics**: Implements minimal `memset` and `memcpy` so `wasm-ld` links cleanly at `-O3` without `libc`, while importing `expf` directly from JavaScript's `Math.exp`.

### 2. Preprocessing Parity (`28×28` MNIST ↔ `64×64` Browser Canvas)
To prevent domain shift between offline MNIST images and freehand mouse/touch strokes:
* Both `train_native.c` (`downsample_28_to_8`) and `app.js` (`downsampleTo8x8`) detect the non-empty bounding box of the drawn digit, pad it into a square, and perform `4×4` subpixel averaging into an `8 × 8` input vector.

### 3. Canvas Visualizer (`app.js` & `style.css`)
* **Zero-Copy Memory Sharing**: JavaScript reads neuron activations (`get_act_ptr`), weight matrices (`get_weight_ptr`), and softmax probabilities (`get_probs_ptr`) directly from `wasm.memory.buffer` via `Float32Array`.
* **Z-Ordered Rendering**: Cubic Bezier weight curves (terracotta `#d96846` for positive weights, slate-teal `#578ca6` for negative weights) and animated signal particles are rendered underneath the `8 × 8` pixel tile matrix so active input cells remain crisp and unobstructed.

---

## Project Structure

```text
.
├── nn.h                  # Single-header neural network library (tsoding/nn.h)
├── train_native.c        # Native C trainer & MNIST IDX parser
├── model_weights.h       # Auto-generated C header with trained weights
├── infer_wasm.c          # Freestanding Wasm inference wrapper
├── infer.wasm            # Compiled WebAssembly binary
├── wasm_stubs/           # Empty standard headers for -nostdlib compilation
│   ├── assert.h
│   ├── math.h
│   ├── stdio.h
│   ├── stdlib.h
│   └── string.h
├── data/                 # Decompressed MNIST IDX binary files
│   ├── train-images-idx3-ubyte
│   ├── train-labels-idx1-ubyte
│   ├── t10k-images-idx3-ubyte
│   └── t10k-labels-idx1-ubyte
├── index.html            # UI layout (Input Pad, Prediction, Network Stage)
├── style.css             # Retro-tactile warm minimalism stylesheet
└── app.js                # Wasm loader, sketchpad preprocessing, & Canvas renderer

```
### Setup & Build Commands


#### Prerequisites

- GCC or Clang (for native training)
- LLVM / Clang with wasm32 target & wasm-ld (for building infer.wasm)
- Python 3 or Node.js (to serve files over local HTTP)

##### 1. Extract MNIST Dataset

Decompress the four .gz files inside data/:
```powershell
Add-Type -AssemblyName System.IO.Compression.FileSystem
Get-ChildItem data\*.gz | ForEach-Object {
    out = _.FullName -replace '\.gz\(', ''\)inStream = [System.IO.File]::OpenRead(\(_.FullName)\)gzStream = New-Object System.IO.Compression.GzipStream(\(inStream, [System.IO.Compression.CompressionMode]::Decompress)\)outStream = [System.IO.File]::Create(\(out)\)gzStream.CopyTo(\(outStream)\)outStream.Close(); gzStream.Close(); inStream.Close()
}
```
Linux / macOS:
```bash
gzip -dk data/*.gz
```

##### 2. Train Model Natively & Export model_weights.h

```powershell
gcc -O3 train_native.c -o train.exe
.\train.exe
```
Linux / macOS:
```bash
gcc -O3 train_native.c -lm -o train
./train
```

##### 3. Compile infer.wasm (No Emscripten)

Create the empty freestanding stub headers and compile infer_wasm.c:

```powershell
mkdir wasm_stubs -Force
foreach (\$f in "stdio.h","stdlib.h","math.h","string.h","assert.h") {
    New-Item "wasm_stubs\$f" -ItemType File -Force | Out-Null
}

clang --target=wasm32 -O3 -nostdlib -I./wasm_stubs `
  "-Wl,--no-entry" `
  "-Wl,--allow-undefined" `
  -o infer.wasm infer_wasm.c
```
Linux / macOS:
```bash
mkdir -p wasm_stubs
touch wasm_stubs/{stdio.h,stdlib.h,math.h,string.h,assert.h}

clang --target=wasm32 -O3 -nostdlib -I./wasm_stubs \
  -Wl,--no-entry \
  -Wl,--allow-undefined \
  -Wl,--initial-memory=262144 \
  -o infer.wasm infer_wasm.c
```

##### 4. Run the Web Visualizer

Browsers require HTTP to stream .wasm binaries (WebAssembly.instantiateStreaming). Start a local server in the project root:
```bash
python -m http.server 8000
```
Open http://localhost:8000 in your browser.

### Usage & Controls

- Draw: Click and drag inside the 360 × 360 Input Pad to draw a single digit (0–9). Predictions and network activations update live on every stroke.
- Clear: Click Clear ↺ or press C on your keyboard to reset the canvas.
If you'd like to add a License section, accuracy benchmarks from your training run, or a one-command Makefile / build.ps1 script to automate steps 2 and 3, let me know!
