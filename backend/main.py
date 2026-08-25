import traceback
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from src.optimizer import ModelOptimizationEngine

app = FastAPI(title="EdgeDeploy AI: Model Optimization & Quantization API")

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = ModelOptimizationEngine(artifact_dir="artifacts")


class BenchmarkRequest(BaseModel):
    iterations: int = 50
    batch_size: int = 1


@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "system": "EdgeDeploy AI Engine",
        "runtimes": ["PyTorch FP32", "ONNX Runtime FP32", "ONNX Dynamic INT8"],
        "version": "1.0.0"
    }


@app.post("/api/run_pipeline")
def run_optimization_pipeline(req: BenchmarkRequest):
    """Compiles PyTorch model to ONNX, executes INT8 quantization, and benchmarks runtime metrics."""
    try:
        # 1. Export & Quantize
        export_results = engine.export_and_quantize()

        # 2. Run Latency, Throughput & Drift Benchmarks
        benchmark_results = engine.benchmark_runtime(
            iterations=req.iterations,
            batch_size=req.batch_size
        )

        return {
            "status": "success",
            "export_metrics": export_results,
            "benchmark_metrics": benchmark_results
        }
    except Exception as e:
        print("[Optimization Error]:", traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Pipeline execution failure: {str(e)}")