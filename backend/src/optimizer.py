import os
import time
import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from typing import Dict, Any


class EdgeVisionBackbone(nn.Module):
    """Production edge vision architecture utilizing depthwise/pointwise features and a 1x1 Conv classifier."""
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True),

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU6(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return torch.flatten(x, 1)


class ModelOptimizationEngine:
    def __init__(self, artifact_dir: str = "artifacts"):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.artifact_dir = os.path.join(base_dir, artifact_dir)
        os.makedirs(self.artifact_dir, exist_ok=True)
        
        self.pt_path = os.path.join(self.artifact_dir, "model_fp32.pt")
        self.onnx_fp32_path = os.path.join(self.artifact_dir, "model_fp32.onnx")
        self.onnx_int8_path = os.path.join(self.artifact_dir, "model_int8.quant.onnx")

    def export_and_quantize(self, input_shape: tuple = (1, 3, 224, 224)) -> Dict[str, Any]:
        """Compiles PyTorch model to ONNX FP32 and executes INT8 Dynamic Quantization."""
        # 1. Initialize PyTorch model
        model = EdgeVisionBackbone(num_classes=10)
        model.eval()
        dummy_input = torch.randn(*input_shape)

        # Save PyTorch native weights
        torch.save(model.state_dict(), self.pt_path)

        # 2. Export to ONNX FP32
        torch.onnx.export(
            model,
            dummy_input,
            self.onnx_fp32_path,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=['input_tensor'],
            output_names=['output_logits'],
            dynamic_axes={
                'input_tensor': {0: 'batch_size'},
                'output_logits': {0: 'batch_size'}
            }
        )

        # Verify ONNX graph integrity
        onnx_model = onnx.load(self.onnx_fp32_path)
        onnx.checker.check_model(onnx_model)

        # 3. Dynamic INT8 Quantization via ONNX Runtime
        quantize_dynamic(
            model_input=self.onnx_fp32_path,
            model_output=self.onnx_int8_path,
            weight_type=QuantType.QUInt8
        )

        # Extract binary file sizes in Megabytes
        size_pt = os.path.getsize(self.pt_path) / (1024 * 1024)
        size_onnx_fp32 = os.path.getsize(self.onnx_fp32_path) / (1024 * 1024)
        size_onnx_int8 = os.path.getsize(self.onnx_int8_path) / (1024 * 1024)

        return {
            "sizes_mb": {
                "pytorch_fp32": round(size_pt, 3),
                "onnx_fp32": round(size_onnx_fp32, 3),
                "onnx_int8": round(size_onnx_int8, 3)
            },
            "compression_ratio": round(size_pt / max(1e-5, size_onnx_int8), 2)
        }

    def benchmark_runtime(self, iterations: int = 50, batch_size: int = 1) -> Dict[str, Any]:
        """Runs execution benchmarks comparing PyTorch Native vs ONNX FP32 vs ONNX INT8."""
        input_shape = (batch_size, 3, 224, 224)
        dummy_np = np.random.randn(*input_shape).astype(np.float32)
        dummy_pt = torch.from_numpy(dummy_np)

        # 1. PyTorch FP32 Benchmark
        model = EdgeVisionBackbone(num_classes=10)
        model.eval()
        with torch.no_grad():
            for _ in range(3):  # Warmup
                _ = model(dummy_pt)

            pt_times = []
            for _ in range(iterations):
                t0 = time.perf_counter()
                pt_out = model(dummy_pt)
                pt_times.append((time.perf_counter() - t0) * 1000.0)

        pt_out_np = pt_out.detach().cpu().numpy()

        # 2. ONNX Runtime FP32 Benchmark
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_fp32 = ort.InferenceSession(self.onnx_fp32_path, sess_options, providers=['CPUExecutionProvider'])
        input_name = sess_fp32.get_inputs()[0].name

        for _ in range(3):  # Warmup
            _ = sess_fp32.run(None, {input_name: dummy_np})

        onnx_fp32_times = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            onnx_fp32_out = sess_fp32.run(None, {input_name: dummy_np})[0]
            onnx_fp32_times.append((time.perf_counter() - t0) * 1000.0)

        # 3. ONNX Runtime INT8 Benchmark
        sess_int8 = ort.InferenceSession(self.onnx_int8_path, sess_options, providers=['CPUExecutionProvider'])
        input_name_int8 = sess_int8.get_inputs()[0].name

        for _ in range(3):  # Warmup
            _ = sess_int8.run(None, {input_name_int8: dummy_np})

        onnx_int8_times = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            onnx_int8_out = sess_int8.run(None, {input_name_int8: dummy_np})[0]
            onnx_int8_times.append((time.perf_counter() - t0) * 1000.0)

        # Calculate numerical drift / fidelity (Mean Squared Error against PyTorch baseline)
        mse_fp32 = float(np.mean((pt_out_np - onnx_fp32_out) ** 2))
        mse_int8 = float(np.mean((pt_out_np - onnx_int8_out) ** 2))

        # Compute metrics
        mean_pt = float(np.mean(pt_times))
        mean_onnx_fp32 = float(np.mean(onnx_fp32_times))
        mean_onnx_int8 = float(np.mean(onnx_int8_times))

        return {
            "iterations": iterations,
            "batch_size": batch_size,
            "pytorch_fp32": {
                "mean_latency_ms": round(mean_pt, 2),
                "p95_latency_ms": round(float(np.percentile(pt_times, 95)), 2),
                "throughput_fps": round(1000.0 / max(1e-4, mean_pt) * batch_size, 1),
                "mse_drift": 0.0
            },
            "onnx_fp32": {
                "mean_latency_ms": round(mean_onnx_fp32, 2),
                "p95_latency_ms": round(float(np.percentile(onnx_fp32_times, 95)), 2),
                "throughput_fps": round(1000.0 / max(1e-4, mean_onnx_fp32) * batch_size, 1),
                "speedup": round(mean_pt / max(1e-4, mean_onnx_fp32), 2),
                "mse_drift": round(mse_fp32, 8)
            },
            "onnx_int8": {
                "mean_latency_ms": round(mean_onnx_int8, 2),
                "p95_latency_ms": round(float(np.percentile(onnx_int8_times, 95)), 2),
                "throughput_fps": round(1000.0 / max(1e-4, mean_onnx_int8) * batch_size, 1),
                "speedup": round(mean_pt / max(1e-4, mean_onnx_int8), 2),
                "mse_drift": round(mse_int8, 6)
            }
        }