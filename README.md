# ThermaCache AI - Thermal-Aware Zero-Copy Context Engine

[![Rust](https://img.shields.io/badge/rust-1.75+-orange.svg)](https://www.rust-lang.org)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A hardware/software co-designed LLM inference optimization system combining zero-copy KV-cache deduplication with thermal-aware GPU scheduling.

## Overview

ThermaCache AI addresses the fundamental challenge of LLM inference efficiency by connecting **memory organization** and **thermal behavior** instead of optimizing them independently.

### Core Innovations

1. **Zero-Copy KV-Cache Deduplication** - Identify and reuse identical context blocks across requests via content-addressable hashing
2. **Thermal-Aware Scheduling** - Route workloads based on GPU thermal headroom, cache locality, and predicted thermal trajectory
3. **Predictive Thermodynamic Profiling** - Estimate energy, power, and thermal impact *before* execution
4. **Multi-Engine Integration** - Clean adapters for vLLM and SGLang without modifying inference engine source

## Architecture

```
                    Incoming Requests
                           │
                           ▼
             ┌─────────────────────────┐
             │ Global Context Engine   │
             │                         │
             │ • Prefix detection      │
             │ • KV-cache dedup        │
             │ • Content hashing       │
             │ • Shared block registry │
             └────────────┬────────────┘
                          │
                          │ Shared Context References
                          │ + Cache Location
                          │ + Thermal Metadata
                          ▼
             ┌─────────────────────────┐
             │ Thermal-Aware Scheduler │
             │                         │
             │ • GPU telemetry        │
             │ • Thermal headroom     │
             │ • KV locality          │
             │ • Load prediction      │
             │ • Routing decisions    │
             └────────────┬────────────┘
                          │
                          │ Optimized placement
                          ▼
       ┌─────────────────────────────────────────┐
       │          GPU Inference Cluster          │
       │                                         │
       │ GPU 0   GPU 1   GPU 2   GPU 3   ...    │
       │  ↓       ↓       ↓       ↓              │
       │ KV Cache / Prefill / Decode             │
       └─────────────────────────────────────────┘
                          │
                          ▼
                 Tokens → User
```

## Quick Start

### Prerequisites

- Rust 1.75+
- Python 3.11+
- NVIDIA GPU with driver 525+ (for real hardware mode)
- Docker & Docker Compose (for containerized deployment)

### Simulation Mode (No GPU Required)

```bash
# Clone and enter
git clone https://github.com/yourorg/thermacache-ai
cd thermacache-ai

# Start all services in simulation mode
docker-compose -f docker-compose.sim.yml up -d

# Access dashboard
open http://localhost:8080
```

### Real Hardware Mode

```bash
# Requires NVIDIA GPU and nvidia-container-toolkit
docker-compose up -d

# Access dashboard
open http://localhost:8080
```

### Development Setup

```bash
# Rust workspace
cd thermacache-scheduler
cargo build --release

# Python packages
cd ../thermacache_python
pip install -e .[dev]

# Run tests
cargo test --workspace
pytest tests/
```

## Components

| Component | Language | Purpose |
|-----------|----------|---------|
| `thermacache-scheduler` | Rust | Core scheduler, cache registry, thermal scoring |
| `thermacache-telemetry` | Rust | NVML wrapper, eBPF programs, high-perf collection |
| `thermacache_python.telemetry` | Python | NVML collector, gRPC client, async collection loop |
| `thermacache_python.adapters` | Python | vLLM/SGLang integration adapters |
| `thermacache_python.dashboard` | Python | FastAPI dashboard, Prometheus metrics, WebSocket UI |
| `thermacache_python.simulation` | Python | GPU/thermal simulators, workload generators |
| `thermacache_python.benchmarks` | Python | Automated benchmarking, comparison, reporting |

## API

### Scheduling Request

```json
POST /schedule
{
  "request_id": "req-123",
  "context_hashes": ["sha256:abc123..."],
  "estimated_tokens": 4096,
  "priority": "normal"
}
```

### Scheduling Response

```json
{
  "gpu_id": 2,
  "cache_hit": true,
  "cache_location": "node-0/gpu-2",
  "thermal_score": 0.87,
  "routing_reason": "cache-local + high thermal headroom",
  "predicted_temp_celsius": 68.5
}
```

## Configuration

Key configuration options in `config/thermacache.toml`:

```toml
[scheduler]
weights = { cache_locality = 0.3, thermal_headroom = 0.3, memory = 0.2, compute = 0.1, migration = 0.1 }
decision_timeout_ms = 1

[telemetry]
collection_interval_ms = 100
nvml_enabled = true
ebpf_enabled = false

[cache]
max_blocks_per_gpu = 10000
eviction_policy = "lru"
zero_copy_enabled = true

[simulation]
enabled = false
gpu_count = 4
gpu_model = "A100"
thermal_capacity = 100.0
thermal_resistance = 0.1
```

## Benchmarking

Run the full benchmark suite:

```bash
# Simulation benchmarks
cd thermacache_python
python -m benchmarks.run_benchmarks --mode simulation --output results/

# Real hardware benchmarks (requires GPU)
python -m benchmarks.run_benchmarks --mode hardware --output results/
```

Experiments compare:
- **Baseline**: Round-robin / default vLLM scheduler
- **Experiment 1**: Context deduplication only
- **Experiment 2**: Thermal scheduling only  
- **Experiment 3**: ThermaCache combined

Metrics measured:
- VRAM consumption & KV-cache memory
- Cache hit rate & deduplication ratio
- TTFT, TPOT, throughput
- GPU temperature, power, throttling events
- Energy per token (J/token)

## Hypothesis Validation

| ID | Hypothesis | Status |
|----|------------|--------|
| H1 | Predictive thermal scheduling reduces peak GPU temperature | 🧪 Testing |
| H2 | Predictive scheduling reduces thermal throttling | 🧪 Testing |
| H3 | KV-cache deduplication reduces VRAM consumption | 🧪 Testing |
| H4 | KV-cache deduplication reduces redundant memory traffic | 🧪 Testing |
| H5 | Combined cache + thermal improves throughput | 🧪 Testing |
| H6 | Thermodynamic scheduling reduces energy/token | 🧪 Testing |
| H7 | Phase-aware scheduling improves sustained performance | 🧪 Testing |
| H8 | Thermal-aware placement improves cluster distribution | 🧪 Testing |
| H9 | Advanced activation reuse reduces computation (valid conditions) | 🔬 Research |
| H10 | Combined system improves total inference cost | 🧪 Testing |

## Failure Modes & Safety

- **Telemetry loss** → Fallback to safe scheduling (round-robin + cache locality)
- **Cache registry failure** → Inference continues without deduplication
- **GPU failure** → Automatic drain and reschedule
- **Thermal sensor failure** → Conservative thermal headroom assumption
- **Network partition** → Local scheduler mode with cached state

## Security

- **Tenant isolation**: Mandatory `cache_salt` per request prevents cross-tenant KV leakage
- **Hash verification**: SHA256 with CBOR serialization for reproducible, collision-resistant hashing
- **Access control**: gRPC mTLS between components
- **No raw pointer sharing**: Zero-copy only via CUDA IPC handles with proper lifetime management

## Roadmap

### MVP (Current)
- [x] Architecture & implementation plan
- [ ] Repository structure & core types
- [ ] Context registry with content hashing
- [ ] NVML telemetry collector
- [ ] Thermal-aware scheduler with multi-dimensional scoring
- [ ] vLLM adapter (prefix caching integration)
- [ ] SGLang adapter (radix cache integration)
- [ ] Dashboard with real-time monitoring
- [ ] Simulation environment
- [ ] Benchmark suite with hypothesis testing

### Next-Generation
- [ ] Thermodynamic Cost Profiler (predictive)
- [ ] Phase-aware prefill/decode scheduling
- [ ] Cross-node KV sharing (RDMA/GPUDirect)
- [ ] Thermic Tensor Deferral
- [ ] Carbon-aware scheduling
- [ ] Rack-density optimization

## Contributing

1. Read the [implementation plan](docs/plans/thermacache-ai-implementation-plan.md)
2. Follow TDD: write failing test → implement → verify → commit
3. Run `cargo test --workspace && pytest tests/` before PR
4. Update documentation with any API changes

## License

MIT License - see [LICENSE](LICENSE) for details.

## Citation

If you use ThermaCache AI in research, please cite:

```bibtex
@software{thermacache2026,
  title = {ThermaCache AI: Thermal-Aware Zero-Copy Context Engine},
  author = {ThermaCache Contributors},
  year = {2026},
  url = {https://github.com/yourorg/thermacache-ai}
}
```

## Acknowledgments

Built on ideas from:
- vLLM's PagedAttention and prefix caching
- SGLang's radix cache and structured output
- NVIDIA NVML for GPU telemetry
- Research on thermal-aware scheduling and RC thermal models