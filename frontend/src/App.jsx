import React, { useState } from 'react';
import './App.css';

const API_BASE = 'http://127.0.0.1:8000';

function App() {
  const [iterations, setIterations] = useState(50);
  const [batchSize, setBatchSize] = useState(1);
  const [loading, setLoading] = useState(false);
  const [data, setData] = useState(null);

  const runPipeline = async () => {
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/api/run_pipeline`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          iterations: Number(iterations),
          batch_size: Number(batchSize),
        }),
      });

      if (!res.ok) {
        const errorJson = await res.json().catch(() => ({}));
        throw new Error(errorJson.detail || `Server returned HTTP ${res.status}`);
      }

      const resData = await res.json();
      setData(resData);
    } catch (err) {
      alert(`Optimization Pipeline Error: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="deploy-container">
      {/* Header */}
      <header className="deploy-header">
        <div>
          <h1>⚡ EdgeDeploy AI</h1>
          <p className="deploy-subtitle">
            PyTorch to ONNX Graph Compilation, INT8 Dynamic Post-Training Quantization (PTQ) & Edge Profiler
          </p>
        </div>
        <span className="engine-pill">ONNX RUNTIME + INT8 PTQ ACTIVE</span>
      </header>

      {/* Execution Controls */}
      <div className="config-bar">
        <div className="config-inputs">
          <div className="input-group">
            <label>Warmup / Test Iterations</label>
            <input
              type="number"
              min="10"
              max="500"
              value={iterations}
              onChange={(e) => setIterations(e.target.value)}
            />
          </div>

          <div className="input-group">
            <label>Batch Size</label>
            <input
              type="number"
              min="1"
              max="64"
              value={batchSize}
              onChange={(e) => setBatchSize(e.target.value)}
            />
          </div>
        </div>

        <button onClick={runPipeline} disabled={loading} className="btn-optimize">
          {loading ? '⚡ Compiling & Profiling...' : '🚀 Run Quantization & Benchmark'}
        </button>
      </div>

      {/* Model Footprint & Compression Metrics */}
      {data && data.export_metrics && (
        <div>
          <div className="section-title">Model Storage & Binary Footprint Reduction</div>
          <div className="compression-grid">
            <div className="compression-card pt">
              <span className="comp-label">Native PyTorch FP32</span>
              <span className="comp-val">{data.export_metrics.sizes_mb.pytorch_fp32} MB</span>
              <span className="comp-sub">Baseline Floating-Point 32</span>
            </div>

            <div className="compression-card onnx">
              <span className="comp-label">Compiled ONNX FP32</span>
              <span className="comp-val">{data.export_metrics.sizes_mb.onnx_fp32} MB</span>
              <span className="comp-sub">Fused Graph Constant Folded</span>
            </div>

            <div className="compression-card int8">
              <span className="comp-label">Dynamic INT8 Quantized</span>
              <span className="comp-val" style={{ color: '#34d399' }}>
                {data.export_metrics.sizes_mb.onnx_int8} MB
              </span>
              <span className="comp-sub">8-Bit Fixed-Point Linear</span>
            </div>

            <div className="compression-card ratio">
              <span className="comp-label">Compression Factor</span>
              <span className="comp-val" style={{ color: '#c084fc' }}>
                {data.export_metrics.compression_ratio}x
              </span>
              <span className="comp-sub">Memory Footprint Saved</span>
            </div>
          </div>
        </div>
      )}

      {/* Latency & Throughput Benchmark Matrix */}
      {data && data.benchmark_metrics && (
        <div>
          <div className="section-title">Inference Latency & Numerical Drift Benchmarks</div>
          <div className="benchmark-panel">
            <table className="benchmark-table">
              <thead>
                <tr>
                  <th>Inference Runtime Engine</th>
                  <th>Mean Latency (ms)</th>
                  <th>p95 Tail Latency (ms)</th>
                  <th>Throughput (FPS)</th>
                  <th>Speedup Factor</th>
                  <th>Fidelity Drift (MSE)</th>
                </tr>
              </thead>
              <tbody>
                {/* PyTorch Row */}
                <tr>
                  <td>
                    <span className="runtime-badge pt">PyTorch 2.x (FP32)</span>
                  </td>
                  <td>{data.benchmark_metrics.pytorch_fp32.mean_latency_ms} ms</td>
                  <td>{data.benchmark_metrics.pytorch_fp32.p95_latency_ms} ms</td>
                  <td>{data.benchmark_metrics.pytorch_fp32.throughput_fps} FPS</td>
                  <td style={{ color: '#94a3b8' }}>1.00x (Baseline)</td>
                  <td style={{ color: '#94a3b8' }}>0.000000 (Reference)</td>
                </tr>

                {/* ONNX FP32 Row */}
                <tr>
                  <td>
                    <span className="runtime-badge onnx">ONNX Runtime (FP32)</span>
                  </td>
                  <td>{data.benchmark_metrics.onnx_fp32.mean_latency_ms} ms</td>
                  <td>{data.benchmark_metrics.onnx_fp32.p95_latency_ms} ms</td>
                  <td>{data.benchmark_metrics.onnx_fp32.throughput_fps} FPS</td>
                  <td>
                    <span className="speedup-tag">
                      {data.benchmark_metrics.onnx_fp32.speedup}x Faster
                    </span>
                  </td>
                  <td>{data.benchmark_metrics.onnx_fp32.mse_drift}</td>
                </tr>

                {/* ONNX INT8 Row */}
                <tr>
                  <td>
                    <span className="runtime-badge int8">ONNX Dynamic INT8 PTQ</span>
                  </td>
                  <td style={{ color: '#34d399', fontWeight: 'bold' }}>
                    {data.benchmark_metrics.onnx_int8.mean_latency_ms} ms
                  </td>
                  <td>{data.benchmark_metrics.onnx_int8.p95_latency_ms} ms</td>
                  <td style={{ color: '#34d399', fontWeight: 'bold' }}>
                    {data.benchmark_metrics.onnx_int8.throughput_fps} FPS
                  </td>
                  <td>
                    <span className="speedup-tag" style={{ borderColor: '#10b981', color: '#6ee7b7' }}>
                      {data.benchmark_metrics.onnx_int8.speedup}x Faster
                    </span>
                  </td>
                  <td>{data.benchmark_metrics.onnx_int8.mse_drift}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Initial Placeholder state */}
      {!data && (
        <div
          style={{
            background: '#0f172a',
            border: '1px dashed #334155',
            borderRadius: '12px',
            padding: '48px 20px',
            textAlign: 'center',
            color: '#64748b',
          }}
        >
          <p style={{ fontSize: '1.1rem', fontWeight: '600', color: '#94a3b8', marginBottom: '6px' }}>
            No Active Benchmark Profile Loaded
          </p>
          <p style={{ fontSize: '0.85rem' }}>
            Click <strong>"Run Quantization & Benchmark"</strong> to trigger PyTorch ONNX export, compute INT8 dynamic PTQ, and measure latency speedups.
          </p>
        </div>
      )}
    </div>
  );
}

export default App;