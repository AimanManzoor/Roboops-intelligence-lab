# ONNX Inference Latency Benchmark

- Benchmark commit: `7b8d763`
- Environment: Darwin 25.6.0 (arm64)
- Python: 3.12.7
- ONNX Runtime: 1.32.0
- Method: three runs of `python src/onnx_replay.py` using the same saved model
  and held-out telemetry. Single-row CPU inference after warm-up.

| Trial | Scored | Abstained | Coverage | Label agreement | P50 (ms) | P95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1966 | 0 | 100.00% | 100.00% | 0.517 | 0.550 |
| 2 | 1966 | 0 | 100.00% | 100.00% | 0.513 | 0.552 |
| 3 | 1966 | 0 | 100.00% | 100.00% | 0.518 | 0.548 |
