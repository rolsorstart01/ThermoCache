# How to Run ThermaCache AI

This guide covers running ThermaCache AI in different modes: simulation (no GPU required), real hardware, and Docker.

## Quick Start

### 1. Clone and Verify

```bash
git clone https://github.com/rolsorstart01/ThermoCache.git
cd ThermoCache

# Verify the project structure
python run.py verify
```

### 2. Run in Simulation Mode (No GPU Required)

Simulation mode uses a pure Python thermal/GPU simulator - perfect for development and CI.

```bash
# Start the scheduler (in one terminal)
python run.py scheduler

# Start telemetry with simulated GPUs (in another terminal)
python run.py sim --gpus 4 --model A100

# Start the dashboard (in another terminal)
python run.py dashboard
```

Then open http://localhost:8081 in your browser to see the dashboard.

### 3. Run with Docker (Recommended for Production)

```bash
# Start all services (requires NVIDIA GPU and nvidia-container-toolkit)
docker-compose up -d

# Or run in simulation mode (no GPU needed)
docker-compose --profile simulation up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

## Running Components Individually

### Rust Scheduler (Core Service)

```bash
# Build and run
cd thermacache-scheduler
cargo run --release

# Or run with custom config
THERMACACHE_SCHEDULER__BIND_ADDRESS=0.0.0.0 \
THERMACACHE_SCHEDULER__GRPC_PORT=50051 \
THERMACACHE_SCHEDULER__HTTP_PORT=8080 \
cargo run --release
```

The scheduler exposes:
- **gRPC**: port 50051 (for telemetry/adapters)
- **HTTP/Metrics**: port 8080 (Prometheus metrics, health checks)

### Telemetry Collector

```bash
# With real GPU (requires NVIDIA driver + NVML)
python -m thermacache_python.telemetry.collector

# With custom interval and scheduler endpoint
THERMACACHE_TELEMETRY__COLLECTION_INTERVAL_MS=100 \
THERMACACHE_TELEMETRY__SCHEDULER_ENDPOINT=http://localhost:50051 \
python -m thermacache_python.telemetry.collector
```

### Dashboard

```bash
# Default port 8081
python -m thermacache_python.dashboard.app

# Custom port
THERMACACHE_DASHBOARD__PORT=8081 \
THERMACACHE_DASHBOARD__SCHEDULER_ENDPOINT=http://localhost:50051 \
python -m thermacache_python.dashboard.app
```

### Benchmarks

```bash
# Simulation benchmarks (no GPU)
python -m thermacache_python.benchmarks.run_benchmarks \
    --mode simulation \
    --output results/ \
    --quick

# Full simulation benchmarks
python -m thermacache_python.benchmarks.run_benchmarks \
    --mode simulation \
    --output results/

# Hardware benchmarks (requires GPU + vLLM/SGLang)
python -m thermacache_python.benchmarks.run_benchmarks \
    --mode hardware \
    --output results/
```

## Configuration

All components can be configured via:
1. **TOML config file**: `config/thermacache.toml`
2. **Environment variables**: `THERMACACHE_<SECTION>__<KEY>=value`
3. **Command-line args** (where supported)

### Example config/thermacache.toml

```toml
[scheduler]
weights = { cache_locality = 0.3, thermal_headroom = 0.3, memory = 0.2, compute = 0.1, migration = 0.1 }
decision_timeout_ms = 1
bind_address = "0.0.0.0"
grpc_port = 50051
http_port = 8080

[telemetry]
collection_interval_ms = 100
nvml_enabled = true
scheduler_endpoint = "http://localhost:50051"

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
ambient_temp_celsius = 25.0
```

## Development Workflow

### Running Tests

```bash
# Rust tests
cargo test --workspace

# Python tests
cd thermacache_python
pytest tests/ -v

# Specific test
pytest tests/integration/test_telemetry.py -v
```

### Code Quality

```bash
# Rust formatting and linting
cargo fmt --all
cargo clippy --workspace -- -D warnings

# Python formatting and linting
cd thermacache_python
ruff check .
black .
mypy .
```

### Building Release Binaries

```bash
# Rust release build
cargo build --workspace --release

# Binary location
./target/release/thermacache-scheduler
```

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     ThermaCache AI                          │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │   Scheduler │  │  Telemetry  │  │     Dashboard       │  │
│  │   (Rust)    │◄──│  (Python)   │  │     (FastAPI)       │  │
│  │             │   │   NVML      │  │   WebSocket + API   │  │
│  │ • Cache Reg │   │ • GPU Stats │  │   Prometheus / Graf │  │
│  │ • Scoring   │   │ • Thermal   │  └─────────────────────┘  │
│  │ • gRPC API  │   │ • gRPC Push │             ▲             │
│  └──────┬──────┘   └─────────────┘             │             │
│         │                 ▲                    │             │
│         │ gRPC          │ gRPC                 │ HTTP        │
│         ▼               │                      │             │
│  ┌─────────────┐        │        ┌─────────────────────┐    │
│  │   vLLM      │        │        │      Simulation     │    │
│  │  Adapter    │        └────────│   (Python, no GPU)  │    │
│  │             │                 │                     │    │
│  │ • Prefix    │                 │ • Thermal RC Model  │    │
│  │   Caching   │                 │ • GPU Simulator     │    │
│  │ • Block Mgr │                 │ • Workload Gen      │    │
│  └─────────────┘                 └─────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
```

## Troubleshooting

### NVML Not Found
```bash
# Install NVIDIA driver and nvidia-ml-py
pip install nvidia-ml-py

# Or on Ubuntu
sudo apt-get install nvidia-driver-535
```

### Port Already in Use
```bash
# Check what's using the port
lsof -i :50051
lsof -i :8080

# Kill the process
kill -9 <PID>
```

### Docker GPU Issues
```bash
# Verify nvidia-container-toolkit
docker run --rm --gpus all nvidia/cuda:12.2-base nvidia-smi

# Check docker-compose GPU access
docker-compose run --rm thermacache-scheduler nvidia-smi
```

### Python Import Errors
```bash
# Reinstall in development mode
cd thermacache_python
pip install -e .[all]
```

## Next Steps

1. **Explore the dashboard** at http://localhost:8081
2. **Run benchmarks** to see performance comparisons
3. **Integrate with vLLM** using the adapter
4. **Customize scheduling weights** for your workload
5. **Add eBPF telemetry** for kernel-level insights

## Support

- GitHub Issues: https://github.com/rolsorstart01/ThermoCache/issues
- Documentation: See `docs/` directory
- Architecture: `docs/architecture.md`