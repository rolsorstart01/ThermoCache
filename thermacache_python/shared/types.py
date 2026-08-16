"""
ThermaCache AI - Shared Python types (mirrors Rust types)
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum
import hashlib
import time


@dataclass
class ContentHash:
    """SHA256 content hash (32 bytes)."""
    value: bytes

    def __post_init__(self):
        if isinstance(self.value, str):
            self.value = bytes.fromhex(self.value)
        assert len(self.value) == 32, "ContentHash must be 32 bytes"

    @classmethod
    def compute(cls, content: bytes) -> "ContentHash":
        """Compute SHA256 hash of content."""
        return cls(hashlib.sha256(content).digest())

    @classmethod
    def from_hex(cls, hex_str: str) -> "ContentHash":
        """Create from hex string."""
        return cls(bytes.fromhex(hex_str))

    def to_hex(self) -> str:
        """Convert to hex string."""
        return self.value.hex()

    def to_prefixed_hex(self) -> str:
        """Prefix for display: sha256:abc123..."""
        return f"sha256:{self.to_hex()[:16]}"

    def __eq__(self, other):
        if isinstance(other, ContentHash):
            return self.value == other.value
        return False

    def __hash__(self):
        return hash(self.value)

    def __str__(self):
        return self.to_prefixed_hex()

    def __repr__(self):
        return f"ContentHash({self.to_prefixed_hex()})"


@dataclass
class BlockHash:
    """Block hash with parent chain (matching vLLM's approach)."""
    parent_hash: Optional[ContentHash]
    block_tokens: List[int]  # Token IDs
    extra_hash: Optional[bytes]  # LoRA ID, multimodal hash, cache_salt
    computed_hash: ContentHash

    @classmethod
    def new(
        cls,
        parent_hash: Optional[ContentHash],
        block_tokens: List[int],
        extra_hash: Optional[bytes] = None,
    ) -> "BlockHash":
        """Create new block hash."""
        hasher = hashlib.sha256()

        # Hash parent
        if parent_hash:
            hasher.update(parent_hash.value)
        else:
            hasher.update(b"ROOT")

        # Hash block tokens (simplified - in production use CBOR)
        for token in block_tokens:
            hasher.update(token.to_bytes(4, "little"))

        # Hash extra data
        if extra_hash:
            hasher.update(extra_hash)

        computed = ContentHash.compute(hasher.digest())

        return cls(
            parent_hash=parent_hash,
            block_tokens=block_tokens,
            extra_hash=extra_hash,
            computed_hash=computed,
        )

    def verify(self, block_tokens: List[int], parent_hash: Optional[ContentHash]) -> bool:
        """Verify block hash matches expected content."""
        expected = self.new(parent_hash, block_tokens, self.extra_hash)
        return self.computed_hash == expected.computed_hash

    def content_hash(self) -> ContentHash:
        """Get the computed hash as ContentHash."""
        return self.computed_hash


@dataclass
class BlockId:
    """Unique block identifier."""
    value: int

    def __str__(self):
        return f"block-{self.value}"

    def __repr__(self):
        return f"BlockId({self.value})"


@dataclass
class GpuLocation:
    """GPU location for block placement."""
    node_id: int
    gpu_id: int
    memory_offset: Optional[int] = None

    @classmethod
    def new(cls, node_id: int, gpu_id: int) -> "GpuLocation":
        return cls(node_id=node_id, gpu_id=gpu_id)

    @classmethod
    def with_offset(cls, node_id: int, gpu_id: int, offset: int) -> "GpuLocation":
        return cls(node_id=node_id, gpu_id=gpu_id, memory_offset=offset)


@dataclass
class BlockMetadata:
    """Metadata for a cached KV block."""
    block_id: BlockId
    content_hash: ContentHash
    location: GpuLocation
    ref_count: int
    size_bytes: int
    last_access_ns: int
    thermal_affinity: float
    block_hash: BlockHash


class Priority(Enum):
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


@dataclass
class SchedulingRequest:
    """Request for scheduling a workload."""
    request_id: str
    context_hashes: List[ContentHash]
    estimated_prefill_tokens: int
    estimated_decode_tokens: int
    priority: Priority = Priority.NORMAL
    cache_salt: str = ""
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass
class SchedulingDecision:
    """Scheduling decision from the thermal scheduler."""
    request_id: str
    gpu_id: int
    node_id: int
    cache_hit: bool
    matched_contexts: List[ContentHash]
    cache_location: ContentHash
    thermal_score: float
    cache_locality_score: float
    thermal_headroom_score: float
    routing_reason: str
    predicted_temp_celsius: float
    predicted_energy_joules: float
    decision_latency_ns: int


@dataclass
class GpuState:
    """Current state of a GPU."""
    gpu_id: int
    node_id: int
    temperature_celsius: float
    thermal_limit_celsius: float
    power_watts: float
    utilization_gpu: float
    utilization_memory: float
    memory_used_bytes: int
    memory_total_bytes: int
    clock_mhz: int
    max_clock_mhz: int
    is_throttled: bool
    throttle_reason: str
    fan_speed_percent: float
    resident_contexts: List[ContentHash] = field(default_factory=list)
    thermal_headroom: float = 0.0
    temperature_trend: float = 0.0
    timestamp_ns: int = field(default_factory=lambda: int(time.time() * 1e9))

    @property
    def memory_free_percent(self) -> float:
        if self.memory_total_bytes == 0:
            return 0.0
        return 1.0 - (self.memory_used_bytes / self.memory_total_bytes)

    @property
    def compute_free_percent(self) -> float:
        return 1.0 - self.utilization_gpu


@dataclass
class SchedulingWeights:
    """Configurable scheduling weights."""
    cache_locality: float = 0.3
    thermal_headroom: float = 0.3
    memory_availability: float = 0.2
    compute_availability: float = 0.1
    migration_cost: float = 0.1

    def validate(self) -> bool:
        total = (
            self.cache_locality
            + self.thermal_headroom
            + self.memory_availability
            + self.compute_availability
            + self.migration_cost
        )
        return abs(total - 1.0) < 0.001


@dataclass
class CacheStats:
    """Cache registry statistics."""
    total_blocks: int
    cached_blocks: int
    free_blocks: int
    hit_rate: float
    deduplication_ratio: float
    total_size_bytes: int


@dataclass
class ThermodynamicEstimate:
    """Thermodynamic cost estimate for a workload."""
    energy_joules: float
    peak_power_watts: float
    avg_power_watts: float
    thermal_trajectory: List[float]
    prefill_energy_joules: float
    decode_energy_joules: float
    memory_traffic_gb: float
    flops: float
    estimated_latency_ms: int


@dataclass
class ModelConfig:
    """Model configuration for thermodynamic profiling."""
    model_name: str
    num_layers: int
    hidden_size: int
    num_heads: int
    head_dim: int
    quantization: str
    vocab_size: int
    max_seq_len: int

    @classmethod
    def llama_7b_q4(cls) -> "ModelConfig":
        return cls(
            model_name="Llama-7B-Q4",
            num_layers=32,
            hidden_size=4096,
            num_heads=32,
            head_dim=128,
            quantization="Q4_K_M",
            vocab_size=32000,
            max_seq_len=4096,
        )


@dataclass
class WorkloadProfile:
    """Workload profile for thermodynamic profiling."""
    prefill_tokens: int
    decode_tokens: int
    cache_hit_ratio: float
    batch_size: int
    use_flash_attention: bool = True