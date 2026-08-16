# ThermaCache AI Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** Build a working prototype of ThermaCache AI — a thermal-aware zero-copy context engine that combines KV-cache deduplication with thermal-aware GPU scheduling for LLM inference optimization.

**Architecture:** Multi-language system with Rust scheduler (sub-millisecond decisions), Python telemetry/integration layer, and clean APIs for vLLM/SGLang integration. Simulation environment for hardware-free testing.

**Tech Stack:**
- **Rust:** Scheduler core, cache registry, thermal scoring (tokio, async, nvml-wrapper)
- **Python:** NVML telemetry, vLLM/SGLang adapters, dashboard (FastAPI, pynvml, prometheus-client)
- **Infrastructure:** Docker, Prometheus/Grafana, Kubernetes-ready
- **Simulation:** Pure Python/Rust simulator for CI/testing

---

## Phase 1: Foundation & Repository Structure

### Task 1.1: Initialize Repository Structure

**Objective:** Create the complete monorepo structure with Cargo workspace and Python packages.

**Files:**
- Create: `Cargo.toml` (workspace root)
- Create: `thermacache-scheduler/Cargo.toml`
- Create: `thermacache-scheduler/src/main.rs`
- Create: `thermacache-scheduler/src/lib.rs`
- Create: `thermacache-scheduler/src/scheduler.rs`
- Create: `thermacache-scheduler/src/cache_registry.rs`
- Create: `thermacache-scheduler/src/thermal_model.rs`
- Create: `thermacache-scheduler/src/telemetry.rs`
- Create: `thermacache-scheduler/src/api.rs`
- Create: `thermacache-scheduler/src/config.rs`
- Create: `thermacache-telemetry/Cargo.toml`
- Create: `thermacache-telemetry/src/lib.rs`
- Create: `thermacache-telemetry/src/nvml_wrapper.rs`
- Create: `thermacache-telemetry/src/ebpf.rs`
- Create: `pyproject.toml` (Python workspace)
- Create: `thermacache_python/telemetry/__init__.py`
- Create: `thermacache_python/telemetry/nvml_collector.py`
- Create: `thermacache_python/telemetry/collector.py`
- Create: `thermacache_python/adapters/__init__.py`
- Create: `thermacache_python/adapters/vllm_adapter.py`
- Create: `thermacache_python/adapters/sglang_adapter.py`
- Create: `thermacache_python/adapters/base.py`
- Create: `thermacache_python/scheduler_client/__init__.py`
- Create: `thermacache_python/scheduler_client/client.py`
- Create: `thermacache_python/dashboard/__init__.py`
- Create: `thermacache_python/dashboard/app.py`
- Create: `thermacache_python/dashboard/metrics.py`
- Create: `thermacache_python/simulation/__init__.py`
- Create: `thermacache_python/simulation/gpu_simulator.py`
- Create: `thermacache_python/simulation/workload_generator.py`
- Create: `thermacache_python/simulation/thermal_simulator.py`
- Create: `thermacache_python/benchmarks/__init__.py`
- Create: `thermacache_python/benchmarks/run_benchmarks.py`
- Create: `thermacache_python/benchmarks/metrics_collector.py`
- Create: `docker-compose.yml`
- Create: `Dockerfile.scheduler`
- Create: `Dockerfile.telemetry`
- Create: `Dockerfile.dashboard`
- Create: `README.md`
- Create: `docs/architecture.md`
- Create: `docs/api.md`
- Create: `tests/integration/test_scheduler.py`
- Create: `tests/integration/test_telemetry.py`
- Create: `tests/unit/test_cache_registry.rs`
- Create: `tests/unit/test_scheduler.rs`
- Create: `.github/workflows/ci.yml`

**Step 1: Write failing test for Cargo workspace**

```rust
// tests/unit/test_workspace.rs
#[test]
fn test_workspace_compiles() {
    // This test will fail until workspace is set up
    assert!(true); // Placeholder - real test after structure exists
}
```

**Step 2: Run test to verify failure**
```bash
cargo test --workspace 2>&1 | head -50
# Expected: Compilation errors due to missing files
```

**Step 3: Create all files with minimal implementations**

**Step 4: Run test to verify pass**
```bash
cargo test --workspace
cargo build --workspace --release
```

**Step 5: Commit**
```bash
git add -A && git commit -m "chore: initialize ThermaCache AI monorepo structure"
```

---

### Task 1.2: Configure Python Workspace and Dependencies

**Objective:** Set up pyproject.toml with all dependencies and workspace configuration.

**Files:**
- Modify: `pyproject.toml` (complete configuration)

**Step 1: Write failing test**
```python
# tests/unit/test_python_imports.py
import pytest

def test_thermacache_imports():
    import thermacache_python.telemetry
    import thermacache_python.adapters
    import thermacache_python.scheduler_client
    import thermacache_python.dashboard
    import thermacache_python.simulation
    import thermacache_python.benchmarks
```

**Step 2: Run test to verify failure**
```bash
cd thermacache_python && pip install -e . && python -m pytest tests/unit/test_python_imports.py -v
# Expected: ModuleNotFoundError
```

**Step 3: Write complete pyproject.toml with all dependencies**

**Step 4: Run test to verify pass**

**Step 5: Commit**

---

### Task 1.3: Define Core Data Structures and Protobuf/gRPC API

**Objective:** Create shared types for scheduler-telemetry-adapter communication.

**Files:**
- Create: `proto/thermacache.proto`
- Create: `thermacache-scheduler/src/types.rs`
- Create: `thermacache-telemetry/src/types.rs`
- Create: `thermacache_python/shared/types.py` (generated from proto)

**Step 1: Write failing test for proto compilation**
```bash
# tests/unit/test_proto.sh
protoc --rust_out=. --python_out=. proto/thermacache.proto
```

**Step 2: Define complete protobuf schema with all message types**

**Step 3: Generate code and verify**

**Step 4: Commit**

---

## Phase 2: Context Registry (Component A)

### Task 2.1: Implement Content Hashing and Block Identification

**Objective:** Create robust content-addressable hashing for context blocks.

**Files:**
- Create: `thermacache-scheduler/src/content_hash.rs`
- Create: `thermacache-scheduler/src/block_id.rs`
- Create: `tests/unit/test_content_hash.rs`

**Step 1: Write failing test**
```rust
// tests/unit/test_content_hash.rs
#[test]
fn test_content_hash_deterministic() {
    let hash1 = ContentHash::compute(b"identical context");
    let hash2 = ContentHash::compute(b"identical context");
    assert_eq!(hash1, hash2);
}

#[test]
fn test_content_hash_different() {
    let hash1 = ContentHash::compute(b"context A");
    let hash2 = ContentHash::compute(b"context B");
    assert_ne!(hash1, hash2);
}

#[test]
fn test_block_hash_with_parent() {
    let parent = ContentHash::compute(b"parent");
    let block = BlockHash::new(parent, b"child tokens", None);
    assert!(block.verify(b"child tokens", parent));
}
```

**Step 2: Run test to verify failure**

**Step 3: Implement SHA256-based content hashing with parent-block chaining (matching vLLM's approach)**

**Step 4: Run test to verify pass**

**Step 5: Commit**

---

### Task 2.2: Implement KV Block Registry

**Objective:** Build the shared block registry with reference counting and location tracking.

**Files:**
- Modify: `thermacache-scheduler/src/cache_registry.rs`
- Create: `tests/unit/test_cache_registry.rs`

**Step 1: Write failing test**
```rust
// tests/unit/test_cache_registry.rs
#[test]
fn test_register_and_lookup_block() {
    let mut registry = CacheRegistry::new();
    let hash = ContentHash::compute(b"test context");
    let block_id = registry.register(hash, GpuLocation::new(0, 0), 1024).unwrap();
    
    let found = registry.lookup(hash).unwrap();
    assert_eq!(found.block_id, block_id);
    assert_eq!(found.ref_count, 1);
}

#[test]
fn test_reference_counting() {
    let mut registry = CacheRegistry::new();
    let hash = ContentHash::compute(b"shared context");
    let block_id = registry.register(hash, GpuLocation::new(0, 0), 1024).unwrap();
    
    registry.retain(block_id).unwrap();
    assert_eq!(registry.lookup(hash).unwrap().ref_count, 2);
    
    registry.release(block_id).unwrap();
    assert_eq!(registry.lookup(hash).unwrap().ref_count, 1);
}

#[test]
fn test_eviction_lru() {
    let mut registry = CacheRegistry::with_capacity(2);
    // Fill beyond capacity and verify LRU eviction
}
```

**Step 2: Run test to verify failure**

**Step 3: Implement registry with:**
- HashMap<ContentHash, BlockMetadata>
- BlockMetadata: block_id, location, ref_count, size, last_access, thermal_affinity
- LRU free queue using doubly-linked list (matching vLLM design)
- Thread-safe with RwLock

**Step 4: Run test to verify pass**

**Step 5: Commit**

---

### Task 2.3: Implement Zero-Copy Block Sharing Mechanisms

**Objective:** Create abstraction for CUDA IPC, shared memory, and vLLM block sharing.

**Files:**
- Create: `thermacache-scheduler/src/zero_copy.rs`
- Create: `thermacache-telemetry/src/cuda_ipc.rs`
- Create: `tests/unit/test_zero_copy.rs`

**Step 1: Write failing test**
```rust
// tests/unit/test_zero_copy.rs
#[test]
fn test_cuda_ipc_handle_creation() {
    // Test that we can create and transfer CUDA IPC handles
    // This requires GPU - mark as #[ignore] for CI
}

#[test]
fn test_block_sharing_same_process() {
    // Test in-process block reference sharing
}

#[test]
fn test_block_sharing_cross_process() {
    // Test cross-process via CUDA IPC
}
```

**Step 2: Implement zero-copy abstractions:**
- `ZeroCopyHandle` enum: CudaIpc, SharedMemory, InProcess, CrossNode
- CUDA IPC memory handle creation/transfer
- vLLM block manager integration points
- Fallback to copy when zero-copy unavailable

**Step 3: Run tests (GPU tests marked ignore for CI)**

**Step 4: Commit**

---

## Phase 3: GPU Telemetry (Component B)

### Task 3.1: Implement NVML Telemetry Collector (Rust)

**Objective:** Build high-performance NVML wrapper for real-time GPU metrics.

**Files:**
- Modify: `thermacache-telemetry/src/nvml_wrapper.rs`
- Create: `tests/unit/test_nvml_wrapper.rs`

**Step 1: Write failing test**
```rust
// tests/unit/test_nvml_wrapper.rs
#[test]
fn test_nvml_initialization() {
    let nvml = NvmlWrapper::new().unwrap();
    let count = nvml.device_count().unwrap();
    assert!(count > 0);
}

#[test]
fn test_gpu_telemetry_collection() {
    let nvml = NvmlWrapper::new().unwrap();
    let device = nvml.device_by_index(0).unwrap();
    
    let telemetry = device.collect_telemetry().unwrap();
    assert!(telemetry.temperature_celsius > 0.0);
    assert!(telemetry.power_watts >= 0.0);
    assert!(telemetry.utilization_gpu <= 100.0);
    assert!(telemetry.memory_used_bytes <= telemetry.memory_total_bytes);
}
```

**Step 2: Run test to verify failure**

**Step 3: Implement comprehensive NVML wrapper:**
- Device enumeration
- Temperature, power, utilization, memory, clocks
- Throttle state detection
- Fan speed (where available)
- PCIe info
- Thermal settings
- Field value queries for advanced metrics

**Step 4: Run test to verify pass (requires GPU)**

**Step 5: Commit**

---

### Task 3.2: Implement Python NVML Collector for Integration

**Objective:** Python telemetry collector that feeds the scheduler via gRPC.

**Files:**
- Modify: `thermacache_python/telemetry/nvml_collector.py`
- Create: `thermacache_python/telemetry/collector.py`
- Create: `tests/integration/test_telemetry.py`

**Step 1: Write failing test**
```python
# tests/integration/test_telemetry.py
import pytest
from thermacache_python.telemetry import NvmlCollector

def test_collector_initialization():
    collector = NvmlCollector()
    assert collector.is_available()

def test_telemetry_collection():
    collector = NvmlCollector()
    metrics = collector.collect_all()
    assert len(metrics) > 0
    for gpu in metrics:
        assert 'temperature_celsius' in gpu
        assert 'power_watts' in gpu
        assert 'utilization_gpu' in gpu
        assert 'memory_used_bytes' in gpu
```

**Step 2: Run test to verify failure**

**Step 3: Implement Python collector with:**
- pynvml bindings
- Async collection loop
- gRPC client to push to scheduler
- Configurable collection interval
- Health checks and reconnection logic

**Step 4: Run test to verify pass**

**Step 5: Commit**

---

### Task 3.3: Implement eBPF Telemetry (Optional/Advanced)

**Objective:** Add kernel-level telemetry for CPU scheduling, memory pressure, network.

**Files:**
- Create: `thermacache-telemetry/src/ebpf.rs`
- Create: `thermacache-telemetry/src/bpf_programs/*.bpf.c`

**Step 1: Write failing test for eBPF compilation**

**Step 2: Implement eBPF programs for:**
- CPU scheduler latency
- Memory pressure events
- Network I/O
- Process-level resource tracking

**Step 3: Test on Linux with appropriate permissions**

**Step 4: Commit**

---

## Phase 4: Thermal-Aware Scheduler (Component C)

### Task 4.1: Implement Thermal Model and Scoring

**Objective:** Create the core thermal scoring algorithm with configurable weights.

**Files:**
- Modify: `thermacache-scheduler/src/thermal_model.rs`
- Create: `thermacache-scheduler/src/scoring.rs`
- Create: `tests/unit/test_thermal_model.rs`
- Create: `tests/unit/test_scoring.rs`

**Step 1: Write failing test**
```rust
// tests/unit/test_thermal_model.rs
#[test]
fn test_thermal_headroom_calculation() {
    let gpu = GpuState {
        temperature_celsius: 61.0,
        thermal_limit_celsius: 83.0,
        ..Default::default()
    };
    let headroom = calculate_thermal_headroom(&gpu);
    // (83 - 61) / (83 - 30) ≈ 0.415
    assert!((headroom - 0.415).abs() < 0.01);
}

#[test]
fn test_thermal_headroom_low() {
    let gpu = GpuState {
        temperature_celsius: 81.0,
        thermal_limit_celsius: 83.0,
        ..Default::default()
    };
    let headroom = calculate_thermal_headroom(&gpu);
    assert!(headroom < 0.1);
}

#[test]
fn test_temperature_trend() {
    let history = vec![60.0, 62.0, 65.0, 68.0, 70.0];
    let trend = calculate_temperature_trend(&history);
    assert!(trend > 0.0); // Rising
}
```

**Step 2: Run test to verify failure**

**Step 3: Implement thermal model:**
- `ThermalHeadroom` calculation: (limit - current) / (limit - idle)
- `TemperatureTrend` via linear regression on recent samples
- `PredictedTemperature` using RC thermal model: C*dT/dt = P_in - P_out
- Configurable thermal time constant per GPU type

**Step 4: Run test to verify pass**

**Step 5: Commit**

---

### Task 4.2: Implement Multi-Dimensional Scheduling Score

**Objective:** Build the complete scoring function with all dimensions.

**Files:**
- Modify: `thermacache-scheduler/src/scoring.rs`
- Create: `tests/unit/test_scoring.rs`

**Step 1: Write failing test**
```rust
// tests/unit/test_scoring.rs
#[test]
fn test_cache_locality_score() {
    let request = SchedulingRequest {
        required_context_hashes: vec![hash_a, hash_b],
        ..Default::default()
    };
    
    // GPU has both contexts
    let gpu = GpuState {
        resident_contexts: vec![hash_a, hash_b, hash_c],
        ..Default::default()
    };
    let score = calculate_cache_locality(&request, &gpu);
    assert_eq!(score, 1.0); // Perfect locality
    
    // GPU has neither
    let gpu2 = GpuState {
        resident_contexts: vec![hash_c, hash_d],
        ..Default::default()
    };
    let score2 = calculate_cache_locality(&request, &gpu2);
    assert_eq!(score2, 0.0); // No locality
}

#[test]
fn test_combined_scheduling_score() {
    let weights = SchedulingWeights {
        alpha_cache_locality: 0.3,
        beta_thermal_headroom: 0.3,
        gamma_memory: 0.2,
        delta_compute: 0.1,
        epsilon_migration: 0.1,
    };
    
    // Warm GPU with cache vs cool GPU without
    let warm_with_cache = GpuState {
        temperature_celsius: 70.0,
        resident_contexts: vec![hash_a],
        memory_free_percent: 0.3,
        compute_free_percent: 0.4,
        ..Default::default()
    };
    
    let cool_without_cache = GpuState {
        temperature_celsius: 50.0,
        resident_contexts: vec![],
        memory_free_percent: 0.8,
        compute_free_percent: 0.9,
        ..Default::default()
    };
    
    let request = SchedulingRequest {
        required_context_hashes: vec![hash_a],
        estimated_tokens: 1000,
        ..Default::default()
    };
    
    let score_warm = calculate_score(&request, &warm_with_cache, &weights);
    let score_cool = calculate_score(&request, &cool_without_cache, &weights);
    
    // With cache locality weight 0.3, warm GPU might still win
    // depending on migration cost
}
```

**Step 2: Run test to verify failure**

**Step 3: Implement scoring with:**
- `CacheLocality`: Jaccard similarity of required vs resident contexts
- `ThermalHeadroom`: Normalized headroom (0-1)
- `MemoryAvailability`: Free VRAM fraction
- `ComputeAvailability`: Free compute fraction
- `MigrationCost`: Estimated copy time for missing blocks
- `QueueLength`: Current pending requests
- `CommunicationCost`: NVLink/PCIe topology distance

**Step 4: Run test to verify pass**

**Step 5: Commit**

---

### Task 4.3: Implement Scheduler Core Loop

**Objective:** Build the async scheduler that receives requests and returns placement decisions.

**Files:**
- Modify: `thermacache-scheduler/src/scheduler.rs`
- Modify: `thermacache-scheduler/src/api.rs`
- Create: `tests/integration/test_scheduler.rs`

**Step 1: Write failing test**
```rust
// tests/integration/test_scheduler.rs
#[tokio::test]
async fn test_scheduler_basic_routing() {
    let scheduler = ThermalScheduler::new(test_config()).await;
    
    let request = SchedulingRequest {
        request_id: "test-1".into(),
        context_hashes: vec![hash_a],
        estimated_tokens: 500,
        priority: Priority::Normal,
    };
    
    let decision = scheduler.schedule(request).await.unwrap();
    assert!(decision.gpu_id < 4); // Assuming 4 GPUs
    assert!(!decision.reasoning.is_empty());
}

#[tokio::test]
async fn test_scheduler_prefers_cache_locality() {
    let scheduler = ThermalScheduler::new(test_config()).await;
    
    // Pre-populate GPU 0 with context
    scheduler.cache_registry.register(hash_a, GpuLocation::new(0, 0), 1024).unwrap();
    
    let request = SchedulingRequest {
        request_id: "test-2".into(),
        context_hashes: vec![hash_a],
        estimated_tokens: 500,
        priority: Priority::Normal,
    };
    
    let decision = scheduler.schedule(request).await.unwrap();
    assert_eq!(decision.gpu_id, 0); // Should prefer GPU with cache
    assert!(decision.cache_hit);
}
```

**Step 2: Run test to verify failure**

**Step 3: Implement scheduler:**
- gRPC server for `/schedule` endpoint
- Maintains GPU state cache (updated by telemetry)
- Queries cache registry for locality
- Computes scores for all GPUs
- Returns decision with reasoning
- Sub-millisecond target latency

**Step 4: Run test to verify pass**

**Step 5: Commit**

---

### Task 4.4: Implement Thermodynamic Cost Profiler (Next-Gen)

**Objective:** Add predictive thermal modeling before execution.

**Files:**
- Create: `thermacache-scheduler/src/thermodynamic_profiler.rs`
- Create: `tests/unit/test_thermodynamic_profiler.rs`

**Step 1: Write failing test**
```rust
// tests/unit/test_thermodynamic_profiler.rs
#[test]
fn test_prefill_energy_estimation() {
    let profiler = ThermodynamicProfiler::new(ModelConfig::llama_7b_q4());
    
    let estimate = profiler.estimate_workload(WorkloadProfile {
        prefill_tokens: 2048,
        decode_tokens: 512,
        cache_hit_ratio: 0.8,
        batch_size: 1,
    });
    
    assert!(estimate.energy_joules > 0.0);
    assert!(estimate.peak_power_watts > 0.0);
    assert!(estimate.thermal_trajectory.len() > 0);
}

#[test]
fn test_decode_energy_estimation() {
    let profiler = ThermodynamicProfiler::new(ModelConfig::llama_7b_q4());
    
    // Decode should use less peak power but sustained
    let prefill = profiler.estimate_workload(WorkloadProfile {
        prefill_tokens: 2048,
        decode_tokens: 0,
        cache_hit_ratio: 0.0,
        batch_size: 1,
    });
    
    let decode = profiler.estimate_workload(WorkloadProfile {
        prefill_tokens: 0,
        decode_tokens: 512,
        cache_hit_ratio: 1.0,
        batch_size: 1,
    });
    
    assert!(prefill.peak_power_watts > decode.peak_power_watts);
}
```

**Step 2: Implement profiler with:**
- Model architecture parameters (layers, heads, hidden size)
- Quantization-aware FLOPs calculation
- Memory traffic estimation (KV cache reads/writes)
- Power model: static + dynamic components
- Thermal RC model for trajectory prediction
- Calibration from real GPU measurements

**Step 3: Run test to verify pass**

**Step 4: Commit**

---

## Phase 5: Inference Adapter (Component D)

### Task 5.1: Implement vLLM Adapter

**Objective:** Create integration layer for vLLM's prefix caching and block manager.

**Files:**
- Modify: `thermacache_python/adapters/vllm_adapter.py`
- Create: `thermacache_python/adapters/vllm_block_manager.py`
- Create: `tests/integration/test_vllm_adapter.py`

**Step 1: Write failing test**
```python
# tests/integration/test_vllm_adapter.py
import pytest
from thermacache_python.adapters import VllmAdapter

def test_vllm_adapter_initialization():
    adapter = VllmAdapter(scheduler_url="http://localhost:8080")
    assert adapter.is_healthy()

def test_vllm_context_registration():
    adapter = VllmAdapter(scheduler_url="http://localhost:8080")
    context_hash = adapter.register_context(
        tokens=[1, 2, 3, 4, 5],
        metadata={"type": "system_prompt"}
    )
    assert context_hash is not None

def test_vllm_schedule_request():
    adapter = VllmAdapter(scheduler_url="http://localhost:8080")
    decision = adapter.schedule_request(
        prompt_tokens=[1, 2, 3, 4, 5, 6, 7, 8],
        estimated_decode_tokens=100,
    )
    assert decision.gpu_id >= 0
    assert decision.cache_hit is not None
```

**Step 2: Run test to verify failure**

**Step 3: Implement vLLM adapter:**
- Hook into vLLM's `KVCacheManager` via `--kv-connector` or custom prefix caching
- Implement `register_context()`: hash prompt, register with scheduler
- Implement `schedule_request()`: call scheduler `/schedule` endpoint
- Implement block sharing via vLLM's block manager (reference existing blocks)
- Handle `cache_salt` for multi-tenancy
- Support vLLM v1 block manager API

**Step 4: Run test to verify pass (requires vLLM install)**

**Step 5: Commit**

---

### Task 5.2: Implement SGLang Adapter

**Objective:** Create integration layer for SGLang's radix cache and scheduler.

**Files:**
- Modify: `thermacache_python/adapters/sglang_adapter.py`
- Create: `tests/integration/test_sglang_adapter.py`

**Step 1: Write failing test**

**Step 2: Implement SGLang adapter:**
- Hook into SGLang's `RadixCache` and `TokenToKVPoolAllocator`
- Implement context registration via SGLang's prefix caching
- Implement scheduling via SGLang's `Scheduler` class
- Support SGLang's disaggregated prefill if available

**Step 3: Run test to verify pass**

**Step 4: Commit**

---

### Task 5.3: Implement Base Adapter Interface

**Objective:** Define clean interface for inference engine integration.

**Files:**
- Modify: `thermacache_python/adapters/base.py`

**Step 1: Write failing test for interface compliance**

**Step 2: Define abstract base class:**
```python
class InferenceAdapter(ABC):
    @abstractmethod
    def register_context(self, tokens: List[int], metadata: Dict) -> str:
        pass
    
    @abstractmethod
    def lookup_context(self, context_hash: str) -> Optional[ContextInfo]:
        pass
    
    @abstractmethod
    def schedule_request(self, request: SchedulingRequest) -> SchedulingDecision:
        pass
    
    @abstractmethod
    def acquire_blocks(self, block_ids: List[int]) -> BlockHandles:
        pass
    
    @abstractmethod
    def release_blocks(self, block_ids: List[int]) -> None:
        pass
    
    @abstractmethod
    def get_gpu_state(self) -> List[GpuState]:
        pass
```

**Step 3: Verify both adapters implement interface**

**Step 4: Commit**

---

## Phase 6: Dashboard (Component E)

### Task 6.1: Implement Metrics Collection and Export

**Objective:** Prometheus metrics endpoint for all components.

**Files:**
- Modify: `thermacache_python/dashboard/metrics.py`
- Create: `tests/unit/test_metrics.py`

**Step 1: Write failing test**
```python
# tests/unit/test_metrics.py
from thermacache_python.dashboard.metrics import MetricsCollector

def test_metrics_collection():
    collector = MetricsCollector()
    collector.record_scheduling_decision(
        gpu_id=0,
        cache_hit=True,
        score=0.85,
        latency_ms=0.5
    )
    
    metrics_text = collector.generate_prometheus()
    assert 'thermacache_scheduling_decisions_total' in metrics_text
    assert 'gpu_id="0"' in metrics_text
```

**Step 2: Implement metrics:**
- Scheduling decisions (count, latency, cache hit rate)
- GPU state (temp, power, util, memory)
- Cache registry (size, hit rate, deduplication ratio)
- Thermal scores and headroom
- Energy estimates

**Step 3: Run test to verify pass**

**Step 4: Commit**

---

### Task 6.2: Implement Web Dashboard

**Objective:** Real-time monitoring UI with GPU thermal view, cache status, scheduling decisions.

**Files:**
- Modify: `thermacache_python/dashboard/app.py`
- Create: `thermacache_python/dashboard/templates/index.html`
- Create: `thermacache_python/dashboard/static/*.js`
- Create: `thermacache_python/dashboard/static/*.css`

**Step 1: Write failing test for endpoint**
```python
# tests/integration/test_dashboard.py
def test_dashboard_endpoints():
    from thermacache_python.dashboard.app import create_app
    from fastapi.testclient import TestClient
    
    app = create_app()
    client = TestClient(app)
    
    response = client.get("/")
    assert response.status_code == 200
    
    response = client.get("/api/gpus")
    assert response.status_code == 200
    assert isinstance(response.json(), list)
```

**Step 2: Implement FastAPI dashboard with:**
- Real-time GPU cards (temperature, power, utilization, memory, KV contexts)
- Cache registry view (blocks, hit rate, deduplication)
- Scheduling decision log with reasoning
- Thermal hotspot visualization
- Historical charts (WebSocket updates)

**Step 3: Run test to verify pass**

**Step 4: Commit**

---

## Phase 7: Simulation Environment

### Task 7.1: Implement GPU Simulator

**Objective:** Pure Python/Rust simulator for testing without hardware.

**Files:**
- Modify: `thermacache_python/simulation/gpu_simulator.py`
- Create: `thermacache_python/simulation/thermal_simulator.py`
- Create: `tests/unit/test_simulation.py`

**Step 1: Write failing test**
```python
# tests/unit/test_simulation.py
from thermacache_python.simulation import GpuSimulator, ThermalSimulator

def test_gpu_simulator_basic():
    gpu = GpuSimulator(gpu_id=0, model="A100", memory_gb=80)
    
    # Simulate workload
    gpu.run_workload(Workload(prefill_tokens=1000, decode_tokens=200))
    
    assert gpu.temperature_celsius > 30.0  # Should heat up
    assert gpu.utilization_gpu > 0.0

def test_thermal_simulator_rc_model():
    thermal = ThermalSimulator(
        thermal_capacity=100.0,  # J/K
        thermal_resistance=0.1,  # K/W
        ambient_temp=25.0
    )
    
    # Apply constant power
    for _ in range(100):
        thermal.step(power_watts=300.0, dt=0.1)
    
    # Should approach steady state: T = ambient + P * R = 25 + 300 * 0.1 = 55°C
    assert abs(thermal.temperature - 55.0) < 1.0
```

**Step 2: Implement simulators:**
- `GpuSimulator`: Temperature, power, utilization, memory state machine
- `ThermalSimulator`: RC thermal model (C*dT/dt = P - (T-T_amb)/R)
- `WorkloadGenerator`: Synthetic request traces with configurable sharing
- `ClusterSimulator`: Multi-GPU with NVLink topology

**Step 3: Run test to verify pass**

**Step 4: Commit**

---

### Task 7.2: Implement Workload Generator

**Objective:** Generate realistic request traces for benchmarking.

**Files:**
- Modify: `thermacache_python/simulation/workload_generator.py`

**Step 1: Write failing test**

**Step 2: Implement:**
- Zipfian context popularity distribution
- Configurable sharing ratios (0%, 10%, 25%, 50%, 75%, 90%)
- Variable context lengths (512, 1k, 4k, 8k, 16k, 32k, 128k)
- Multi-tenant with cache_salt isolation
- Burst and steady-state patterns

**Step 3: Run test to verify pass**

**Step 4: Commit**

---

## Phase 8: Benchmark Suite

### Task 8.1: Implement Benchmark Runner

**Objective:** Automated benchmarking against baselines.

**Files:**
- Modify: `thermacache_python/benchmarks/run_benchmarks.py`
- Modify: `thermacache_python/benchmarks/metrics_collector.py`
- Create: `tests/integration/test_benchmarks.py`

**Step 1: Write failing test**
```python
# tests/integration/test_benchmarks.py
from thermacache_python.benchmarks import BenchmarkRunner

def test_benchmark_baseline_vs_thermacache():
    runner = BenchmarkRunner(simulation_mode=True)
    
    # Run baseline
    baseline = runner.run_experiment(
        name="baseline",
        config=ExperimentConfig(
            scheduler="round_robin",
            sharing_ratios=[0.0, 0.1, 0.25, 0.5, 0.75, 0.9],
            context_lengths=[1024, 4096, 16384],
            num_requests=1000,
        )
    )
    
    # Run ThermaCache
    thermacache = runner.run_experiment(
        name="thermacache",
        config=ExperimentConfig(
            scheduler="thermacache",
            sharing_ratios=[0.0, 0.1, 0.25, 0.5, 0.75, 0.9],
            context_lengths=[1024, 4096, 16384],
            num_requests=1000,
        )
    )
    
    # Compare
    comparison = runner.compare(baseline, thermacache)
    assert comparison.vram_reduction_pct > 0  # Should show improvement
```

**Step 2: Implement benchmark runner with:**
- Experiment configuration (scheduler, sharing, context lengths, concurrency)
- Metrics collection: VRAM, KV cache, bandwidth, TTFT, TPOT, throughput, temp, power, throttling
- Statistical analysis (confidence intervals, significance testing)
- Report generation (JSON, HTML, plots)

**Step 3: Run test to verify pass**

**Step 4: Commit**

---

### Task 8.2: Implement Baseline Schedulers for Comparison

**Objective:** Implement comparison baselines per the spec.

**Files:**
- Create: `thermacache_python/benchmarks/baselines.py`

**Step 1: Write failing test**

**Step 2: Implement baselines:**
- **Baseline**: Round-robin / default vLLM scheduler
- **Experiment 1**: Context deduplication only (no thermal)
- **Experiment 2**: Thermal scheduling only (no deduplication)
- **Experiment 3**: ThermaCache combined

**Step 3: Run test to verify pass**

**Step 4: Commit**

---

## Phase 9: Integration Testing & Validation

### Task 9.1: End-to-End Integration Test

**Objective:** Full pipeline test with simulated workload.

**Files:**
- Create: `tests/integration/test_e2e.py`

**Step 1: Write failing test**
```python
# tests/integration/test_e2e.py
@pytest.mark.integration
def test_full_pipeline_simulation():
    # Start all components in simulation mode
    with SimulationCluster(num_gpus=4) as cluster:
        # Submit workload
        results = cluster.run_workload(
            requests=generate_requests(sharing_ratio=0.5, num=100)
        )
        
        # Verify improvements
        assert results.cache_hit_rate > 0.3
        assert results.avg_ttft < baseline_ttft * 0.9
        assert results.peak_temp < baseline_peak_temp
```

**Step 2: Run full integration test**

**Step 3: Commit**

---

### Task 9.2: Real GPU Integration Test (Manual)

**Objective:** Validate on real hardware.

**Files:**
- Create: `scripts/test_real_gpu.sh`

**Step 1: Create test script for manual execution on GPU machine**

**Step 2: Document hardware requirements and expected results**

**Step 3: Commit**

---

## Phase 10: Documentation & Deployment

### Task 10.1: Write Architecture Documentation

**Files:**
- Modify: `docs/architecture.md`
- Create: `docs/api.md`
- Create: `docs/deployment.md`
- Create: `docs/benchmarking.md`

### Task 10.2: Create Deployment Configurations

**Files:**
- Modify: `docker-compose.yml`
- Create: `k8s/thermacache-scheduler.yaml`
- Create: `k8s/thermacache-telemetry.yaml`
- Create: `k8s/thermacache-dashboard.yaml`
- Create: `helm/thermacache/Chart.yaml`

---

## Verification Checklist

Before marking complete, verify:

- [ ] All unit tests pass (`cargo test --workspace` && `pytest tests/unit`)
- [ ] Integration tests pass (`pytest tests/integration`)
- [ ] Benchmarks run and produce valid comparisons
- [ ] Dashboard accessible and shows real data
- [ ] Simulation mode works without GPU
- [ ] Real GPU mode works with NVML
- [ ] vLLM adapter integrates without modifying vLLM source
- [ ] SGLang adapter integrates without modifying SGLang source
- [ ] All hypotheses (H1-H10) have testable experiments
- [ ] Failure modes documented and handled
- [ ] Security model implemented (cache_salt, tenant isolation)
- [ ] API documentation complete
- [ ] Deployment instructions work

---

## Next-Generation Extensions (Post-MVP)

These are tracked but not in initial MVP:
- [ ] Thermic Tensor Deferral (phase-aware scheduling)
- [ ] Cross-tenant semantic deduplication
- [ ] Layer-wise activation reuse (research)
- [ ] Carbon-aware scheduling
- [ ] Rack-density optimization simulation
- [ ] Predictive DVFS control
- [ ] Multi-node KV cache sharing (RDMA/GPUDirect)

---

## Risk Mitigation

| Risk | Mitigation |
|------|------------|
| Zero-copy across nodes impossible | Design minimal-copy fallback; document limitations |
| vLLM/SGLang API changes | Abstract adapters; test against multiple versions |
| Thermal prediction inaccurate | Start with reactive; add predictive as enhancement |
| NVML not available on all platforms | Graceful degradation to simulation mode |
| Hash collisions | Use SHA256 + cache_salt; monitor collision rate |
| Scheduler latency too high | Target <1ms; profile and optimize hot paths |
| Multi-tenancy security | Mandatory cache_salt; isolate registries per tenant |

---

## Success Criteria

**MVP Complete When:**
1. ✅ Context registry deduplicates identical prefixes (measured hit rate > 30% at 50% sharing)
2. ✅ Thermal scheduler reduces peak GPU temp vs round-robin (measured)
3. ✅ Combined system improves throughput at same thermal envelope (measured)
4. ✅ Sub-millisecond scheduling decisions (p99 < 1ms)
5. ✅ Runs in simulation mode for CI/CD
6. ✅ Integrates with vLLM and SGLang via adapters
7. ✅ Dashboard shows real-time thermal + cache state
8. ✅ Benchmark suite validates/rejects all hypotheses H1-H10