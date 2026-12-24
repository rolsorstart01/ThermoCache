# ThermaCache AI - Setup & Run Guide

A hardware/software co-designed LLM inference optimization system combining zero-copy KV-cache deduplication with thermal-aware GPU scheduling.

---

## 📋 Prerequisites

### Required for All Modes
| Tool | Version | Purpose |
|------|---------|---------|
| **Rust** | 1.75+ | Core scheduler, cache registry, thermal scoring |
| **Python** | 3.11+ | Telemetry, adapters, dashboard, simulation, benchmarks |
| **Git** | 2.40+ | Version control |

### Required for Real Hardware Mode
| Tool | Version | Purpose |
|------|---------|---------|
| **NVIDIA GPU** | Compute Capability 7.0+ (Volta/Ampere/Hopper) | GPU inference & telemetry |
| **NVIDIA Driver** | 525+ | NVML support |
| **nvidia-container-toolkit** | Latest | GPU access in containers |
| **Docker** | 24+ | Containerized deployment |
| **Docker Compose** | v2+ | Multi-service orchestration |

### Required for Development
| Tool | Purpose |
|------|---------|
| **cargo** | Rust build/test |
| **pip/uv** | Python package management |
| **protoc** | Protocol buffer compilation |
| **grpc_health_probe** | Container health checks |

---

## 🚀 Quick Start

### Option 1: Simulation Mode (No GPU Required) ⭐ Recommended for First Run

```bash
# 1. Clone the repository
git clone https://github.com/yourorg/thermacache-ai
cd thermacache-ai

# 2. Create your local .env (sets the Grafana admin password; never commit it)
#    cp .env.example .env   and edit GRAFANA_ADMIN_PASSWORD

# Start all services in simulation mode
docker-compose --profile simulation up -d

# 3. Verify services are healthy
docker-compose --profile simulation ps

# 4. Access the dashboard
open http://localhost:8082   # Dashboard (simulation)
# or
curl http://localhost:8082/api/health

# 5. Access Grafana (optional)
open http://localhost:3000   # admin / the GRAFANA_ADMIN_PASSWORD from your .env
```

**What runs in simulation mode:**
- `thermacache-scheduler` (port 50051 gRPC, 8082 HTTP) - with simulated GPU state
- `thermacache-simulation` - GPU/thermal simulator generating realistic telemetry
- `thermacache-dashboard` (port 8081) - FastAPI dashboard with WebSocket updates
- `prometheus` (port 9090) - Metrics collection
- `grafana` (port 3000) - Visualization

---

### Option 2: Real Hardware Mode (Requires NVIDIA GPU)

```bash
# 1. Ensure NVIDIA driver & container toolkit are installed
nvidia-smi  # Verify GPU detection

# 2. Create your local .env (sets the Grafana admin password; never commit it)
cp .env.example .env   # then edit GRAFANA_ADMIN_PASSWORD

# 3. Start all services with GPU access
docker-compose up -d

# 4. Verify services
docker-compose ps

# 4. Access dashboard
open http://localhost:8081   # Dashboard (hardware)
# Grafana: http://localhost:3000 (admin / GRAFANA_ADMIN_PASSWORD from .env)
```

---

## 🛠️ Development Setup

### 1. Rust Workspace Setup

```bash
# Navigate to project root
cd thermacache-ai

# Check workspace compiles
cargo check --workspace

# Run all tests (requires GPU for some integration tests)
cargo test --workspace

# Build release binaries
cargo build --workspace --release

# Binary location
ls -la target/release/thermacache-scheduler
```

### 2. Python Workspace Setup

```bash
# The Python workspace will be created during Phase 1.2 of implementation
# For now, install dependencies manually:

# Create virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install core dependencies (once pyproject.toml exists)
pip install -e ./thermacache_python[dev]

# Run Python tests
pytest tests/ -v
```

### 3. Protocol Buffers / gRPC

```bash
# Install protoc and plugins
# Ubuntu/Debian:
sudo apt-get install -y protobuf-compiler
cargo install tonic-build  # Rust plugin

# macOS:
brew install protobuf
cargo install tonic-build

# Generate Rust & Python code from proto/thermacache.proto
# (Run from project root after proto file exists)
cargo build --workspace  # Generates via tonic-build
python -m grpc_tools.protoc --python_out=. --grpc_python_out=. proto/thermacache.proto
```

---

## 🐳 Docker Deployment

### Production Stack (Full Monitoring)

```bash
# Start everything with monitoring (needs a .env created from .env.example)
docker-compose up -d

# Services started:
# thermacache-scheduler :50051 (gRPC) / :8080 (HTTP/metrics)
# thermacache-telemetry :8080 (NVML collector)
# thermacache-dashboard :8081 (FastAPI dashboard + WebSocket)
# prometheus            :9090
# grafana               :3000 (admin / GRAFANA_ADMIN_PASSWORD)

# View logs
docker-compose logs -f thermacache-scheduler
docker-compose logs -f thermacache-telemetry

# Stop everything
docker-compose down

# Stop and remove volumes (clean slate)
docker-compose down -v
```

### Simulation Profile (No GPU)

```bash
# Start with simulation profile
docker-compose --profile simulation up -d

# Services (note different ports for simulation):
# thermacache-simulation :50052 (gRPC) / :8082 (HTTP) - Simulated scheduler + telemetry
# thermacache-dashboard  :8081 (same dashboard, different data source)
# prometheus             :9090
# grafana                :3000

# Clean up
docker-compose --profile simulation down -v
```

### Custom Configuration

```bash
# Use custom config directory
mkdir -p ./my-config
cp -r config/* ./my-config/  # Once config directory exists
# Edit ./my-config/thermacache.toml

# Override in docker-compose
docker-compose -f docker-compose.yml -f docker-compose.override.yml up -d
```

---

## ⚙️ Configuration

### Main Config File: `config/thermacache.toml`

```toml
# Scheduler configuration
[scheduler]
bind_address = "0.0.0.0"
grpc_port = 50051
http_port = 8080
decision_timeout_ms = 1

# Scoring weights (must sum to 1.0)
weights = { 
    cache_locality = 0.3,
    thermal_headroom = 0.3,
    memory = 0.2,
    compute = 0.1,
    migration = 0.1 
}

# Telemetry configuration
[telemetry]
collection_interval_ms = 100
nvml_enabled = true
ebpf_enabled = false
scheduler_endpoint = "http://thermacache-scheduler:50051"
gpu_ids = [0, 1, 2, 3]

# Cache configuration
[cache]
max_blocks_per_gpu = 10000
eviction_policy = "lru"
zero_copy_enabled = true

# Simulation configuration (used when simulation profile enabled)
[simulation]
enabled = true
gpu_count = 4
gpu_model = "A100"
thermal_capacity = 100.0      # J/K
thermal_resistance = 0.1      # K/W
ambient_temp = 25.0           # °C
```

### Environment Variable Overrides

Any config value can be overridden via environment variables:

```bash
# Scheduler
export THERMACACHE_SCHEDULER__BIND_ADDRESS=0.0.0.0
export THERMACACHE_SCHEDULER__GRPC_PORT=50051
export THERMACACHE_SCHEDULER__HTTP_PORT=8080

# Telemetry
export THERMACACHE_TELEMETRY__COLLECTION_INTERVAL_MS=100
export THERMACACHE_TELEMETRY__NVML_ENABLED=true
export THERMACACHE_TELEMETRY__SCHEDULER_ENDPOINT=http://scheduler:50051

# Cache
export THERMACACHE_CACHE__MAX_BLOCKS_PER_GPU=10000
export THERMACACHE_CACHE__EVICTION_POLICY=lru

# Simulation
export THERMACACHE_SIMULATION__ENABLED=true
export THERMACACHE_SIMULATION__GPU_COUNT=4
export THERMACACHE_SIMULATION__GPU_MODEL=A100
```

---

## 🧪 Running Tests

### Rust Tests

```bash
# All workspace tests
cargo test --workspace

# Specific crate tests
cargo test -p thermacache-scheduler
cargo test -p thermacache-telemetry
cargo test -p thermacache-types

# With output
cargo test --workspace -- --nocapture

# Only unit tests (no integration)
cargo test --workspace --lib

# Specific test
cargo test -p thermacache-scheduler test_thermal_headroom_calculation -- --nocapture
```

### Python Tests

```bash
# Install test dependencies
pip install -e ./thermacache_python[test]

# All tests
pytest tests/ -v

# Unit tests only
pytest tests/unit/ -v

# Integration tests only
pytest tests/integration/ -v

# Specific test file
pytest tests/integration/test_scheduler.py -v

# With coverage
pytest tests/ --cov=thermacache_python --cov-report=term-missing
```

### Integration Tests (End-to-End)

```bash
# Start simulation stack
docker-compose --profile simulation up -d

# Wait for health
sleep 10

# Run integration tests against running services
pytest tests/integration/test_e2e.py -v

# Shutdown
docker-compose --profile simulation down -v
```

---

## 📊 Monitoring & Observability

### Dashboard Access

| Service | URL | Credentials |
|---------|-----|-------------|
| **ThermaCache Dashboard (Hardware)** | http://localhost:8081 | - |
| **ThermaCache Dashboard (Simulation)** | http://localhost:8082 | - |
| **Scheduler API** | http://localhost:8080 | - |
| **Scheduler gRPC** | localhost:50051 | - |
| **Prometheus** | http://localhost:9090 | - |
| **Grafana** | http://localhost:3000 | admin / `GRAFANA_ADMIN_PASSWORD` from `.env` |

### Key Dashboard Endpoints

```bash
# Health check
curl http://localhost:8081/api/health

# GPU state
curl http://localhost:8081/api/gpus

# Cache registry
curl http://localhost:8081/api/cache/registry

# Scheduling decisions (recent)
curl http://localhost:8081/api/scheduling/history

# Prometheus metrics
curl http://localhost:8080/metrics
curl http://localhost:9090/api/v1/query?query=thermacache_scheduling_decisions_total
```

### Grafana Dashboards

Pre-configured dashboards (provisioned automatically):
- **GPU Thermal Overview** - Temperature, power, utilization per GPU
- **Scheduler Decisions** - Cache hits, routing reasons, latency
- **Cache Registry** - Block count, deduplication ratio, eviction rate
- **Thermal Trajectories** - Predicted vs actual temperatures

---

## 🔧 Common Development Tasks

### Rebuild a Single Service

```bash
# Rebuild scheduler after code changes
docker-compose build thermacache-scheduler
docker-compose up -d thermacache-scheduler

# Rebuild telemetry
docker-compose build thermacache-telemetry
docker-compose up -d thermacache-telemetry

# Rebuild dashboard
docker-compose build thermacache-dashboard
docker-compose up -d thermacache-dashboard
```

### View Service Logs

```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f thermacache-scheduler
docker-compose logs -f thermacache-telemetry --tail=100

# With timestamps
docker-compose logs -f -t thermacache-scheduler
```

### Access Running Container Shell

```bash
# Scheduler (Rust binary - limited shell)
docker-compose exec thermacache-scheduler sh

# Telemetry / Dashboard (Python)
docker-compose exec thermacache-telemetry python3 -c "import thermacache_python; print('OK')"
docker-compose exec thermacache-dashboard bash
```

### Run One-off Commands

```bash
# Run scheduler with custom config
docker-compose run --rm thermacache-scheduler --help

# Run Python script in telemetry container
docker-compose exec thermacache-telemetry python3 -c "
from thermacache_python.telemetry import NvmlCollector
c = NvmlCollector()
print(c.collect_all())
"

# Run benchmark in simulation mode
docker-compose --profile simulation run --rm thermacache-simulation python3 -m thermacache_python.benchmarks.run_benchmarks --mode simulation
```

---

## 🏗️ Building from Source

### Full Build Pipeline

```bash
# 1. Clean previous builds
cargo clean
docker-compose down -v

# 2. Build all Docker images
docker-compose build

# 3. Verify images
docker images | grep thermacache

# 4. Run tests in containers
docker-compose run --rm thermacache-scheduler cargo test --workspace
docker-compose run --rm thermacache-telemetry pytest tests/ -v
```

### Incremental Development

```bash
# For Rust changes (fast rebuild)
cargo build -p thermacache-scheduler
# Binary at: target/debug/thermacache-scheduler

# For Python changes (editable install)
cd thermacache_python && pip install -e .[dev]
# Changes reflected immediately

# Run single test repeatedly
cargo test -p thermacache-scheduler test_name -- --nocapture
pytest tests/unit/test_specific.py -v --tb=short
```

---

## 🐛 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| **Docker: "no such service"** | Use `docker-compose --profile simulation` for simulation services |
| **GPU not detected in container** | Install `nvidia-container-toolkit` and restart Docker daemon |
| **Rust: "linker `cc` not found"** | Install build tools: `apt-get install build-essential` or `xcode-select --install` |
| **Python: "ModuleNotFoundError"** | Run `pip install -e ./thermacache_python[dev]` from project root |
| **protobuf: "protoc not found"** | Install `protobuf-compiler` (Linux) or `protobuf` (macOS) |
| **Port already in use** | Check `lsof -i :8080` and stop conflicting services |
| **NVML init failed** | Verify `nvidia-smi` works on host; check driver version >= 525 |

### Debug Mode

```bash
# Enable debug logging
export RUST_LOG=debug
export THERMACACHE_SCHEDULER__LOG_LEVEL=debug

# Run scheduler with debug
docker-compose run --rm -e RUST_LOG=debug thermacache-scheduler

# Python debug
docker-compose run --rm -e PYTHONUNBUFFERED=1 thermacache-telemetry python3 -m thermacache_python.telemetry.collector
```

### Health Check Failures

```bash
# Check scheduler health
docker-compose exec thermacache-scheduler grpc_health_probe -addr=localhost:50051

# Check telemetry health
docker-compose exec thermacache-telemetry python3 -c "
import grpc
channel = grpc.insecure_channel('thermacache-scheduler:50051')
print(grpc.channel_ready_future(channel).result(timeout=5))
"
```

---

## 📁 Project Structure Reference

```
thermacache-ai/
├── Cargo.toml                          # Rust workspace root
├── docker-compose.yml                  # Main compose file
├── docker-compose.sim.yml              # Simulation profile (if separate)
├── Dockerfile.scheduler                # Scheduler container
├── Dockerfile.telemetry                # Telemetry container
├── Dockerfile.dashboard                # Dashboard container
├── Dockerfile.simulation               # Simulation container
├── README.md                           # Project overview
├── RUN.md                              # This file
├── config/                             # Configuration files (created at runtime)
│   ├── thermacache.toml
│   ├── prometheus.yml
│   └── grafana/
├── proto/
│   └── thermacache.proto               # gRPC/Protobuf definitions
├── thermacache-scheduler/              # Rust scheduler crate
│   ├── Cargo.toml
│   └── src/
│       ├── main.rs
│       ├── lib.rs
│       ├── scheduler.rs
│       ├── cache_registry.rs
│       ├── thermal_model.rs
│       ├── scoring.rs
│       ├── api.rs
│       └── config.rs
├── thermacache-telemetry/              # Rust telemetry crate
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs
│       ├── nvml_wrapper.rs
│       └── ebpf.rs
├── thermacache-types/                  # Shared Rust types
│   ├── Cargo.toml
│   ├── build.rs
│   └── src/lib.rs
├── thermacache_python/                 # Python workspace (created Phase 1.2)
│   ├── pyproject.toml
│   ├── thermacache_python/
│   │   ├── __init__.py
│   │   ├── telemetry/
│   │   ├── adapters/
│   │   ├── scheduler_client/
│   │   ├── dashboard/
│   │   ├── simulation/
│   │   └── benchmarks/
│   └── tests/
└── docs/
    ├── architecture.md
    ├── api.md
    └── plans/
        └── thermacache-ai-implementation-plan.md
```

---

## 📈 Next Steps After Setup

1. **Read the Implementation Plan** - `docs/plans/thermacache-ai-implementation-plan.md` for detailed task breakdown
2. **Run Simulation Benchmarks** - `python -m thermacache_python.benchmarks.run_benchmarks --mode simulation`
3. **Explore Dashboard** - Check GPU thermal cards, cache registry, scheduling decisions
4. **Check Grafana** - Import pre-built dashboards for thermal/performance visualization
5. **Review API Docs** - `docs/api.md` for gRPC/REST API reference

---

## 📝 License

MIT License - see [LICENSE](LICENSE) for details.

---

*Generated for ThermaCache AI v0.1.0 • Happy optimizing! 🚀*