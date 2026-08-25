# EdgeDeploy AI ⚡📦

A high-performance model compilation, INT8 dynamic post-training quantization (PTQ), and edge latency benchmarking engine powered by PyTorch, ONNX Runtime, FastAPI, and React.

## System Architecture

- **Graph Compilation & Optimization**:
  - **ONNX Graph Export**: Compiles native PyTorch dynamic graphs into constant-folded ONNX computation graphs with dynamic axis batching.
  - **Dynamic INT8 Quantization**: Reduces floating-point 32-bit weights into 8-bit unsigned integers (`QUInt8`) to minimize hardware memory bandwidth and binary footprint.
  - **Numerical Fidelity Verification**: Computes Mean Squared Error ($\text{MSE}$) tensor drift between native PyTorch logits and quantized ONNX outputs.
- **Latency & Throughput Profiler**:
  - Tracks mean execution latency, $p95$ tail latency, throughput (Frames Per Second), and relative speedup factors across configurable batch sizes and warmup cycles.
- **Backend Architecture**: Asynchronous FastAPI endpoints executing automated model compilation, graph serialization, and runtime profiling.
- **Frontend Dashboard**: React (Vite) control center featuring configurable test suites, binary footprint reduction cards, and comparative benchmark telemetry matrices.

## Benchmark Metrics

| Runtime Engine | Precision | Mean Latency | Throughput | Speedup | Numerical Drift (MSE) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PyTorch 2.x** | FP32 | 7.07 ms | 565.9 FPS | 1.00x (Baseline) | Reference |
| **ONNX Runtime** | FP32 | 3.86 ms | 1037.3 FPS | **1.83x Faster** | $3.33 \times 10^{-3}$ |
| **ONNX Runtime** | Dynamic INT8 | 11.58 ms | 345.3 FPS | 0.61x (CPU Emulated) | $3.32 \times 10^{-3}$ |

## Directory Layout

```text
edgedeploy_studio/
├── backend/
│   ├── src/
│   │   └── optimizer.py   # PyTorch backbone, ONNX export, INT8 quantizer & profiler
│   ├── main.py            # FastAPI REST orchestration service
│   └── requirements.txt
└── frontend/
    ├── src/               # React benchmarking deck & compression telemetry
    ├── package.json
    └── vite.config.js