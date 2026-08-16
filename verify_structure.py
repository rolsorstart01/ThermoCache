#!/usr/bin/env python3
"""
Quick verification script for ThermCache AI structure.
Run this to verify all components are importable.
"""

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

def test_imports():
    """Test that all Python modules can be imported."""
    print("Testing Python imports...")
    
    # Test shared types
    try:
        from thermacache_python.shared.types import (
            ContentHash, BlockHash, GpuLocation, BlockId,
            GpuState, SchedulingRequest, SchedulingDecision,
            SchedulingWeights, ThermodynamicEstimate, ModelConfig,
            WorkloadProfile, Priority, CacheStats
        )
        print("✓ thermacache_python.shared.types")
    except ImportError as e:
        print(f"✗ thermacache_python.shared.types: {e}")
        return False
    
    # Test telemetry
    try:
        from thermacache_python.telemetry.collector import NvmlCollector, TelemetryConfig
        print("✓ thermacache_python.telemetry.collector")
    except ImportError as e:
        print(f"✗ thermacache_python.telemetry.collector: {e}")
        return False
    
    # Test ContentHash functionality
    try:
        hash1 = ContentHash.compute(b"test content")
        hash2 = ContentHash.compute(b"test content")
        hash3 = ContentHash.compute(b"different content")
        
        assert hash1 == hash2, "Deterministic hashing failed"
        assert hash1 != hash3, "Different content should have different hash"
        assert len(hash1.value) == 32, "Hash should be 32 bytes"
        print("✓ ContentHash basic functionality")
    except Exception as e:
        print(f"✗ ContentHash functionality: {e}")
        return False
    
    # Test BlockHash functionality
    try:
        parent = ContentHash.compute(b"parent")
        block = BlockHash.new(parent, [1, 2, 3, 4], None)
        assert block.verify([1, 2, 3, 4], parent), "BlockHash verification failed"
        assert not block.verify([1, 2, 3, 5], parent), "BlockHash should reject different tokens"
        print("✓ BlockHash basic functionality")
    except Exception as e:
        print(f"✗ BlockHash functionality: {e}")
        return False
    
    # Test GpuState
    try:
        gpu = GpuState(
            gpu_id=0,
            node_id=0,
            temperature_celsius=65.0,
            thermal_limit_celsius=83.0,
            power_watts=250.0,
            utilization_gpu=0.7,
            utilization_memory=0.5,
            memory_used_bytes=40_000_000_000,
            memory_total_bytes=80_000_000_000,
            clock_mhz=1500,
            max_clock_mhz=2000,
            is_throttled=False,
            throttle_reason="",
            fan_speed_percent=60.0,
        )
        assert abs(gpu.memory_free_percent - 0.5) < 1e-10
        assert abs(gpu.compute_free_percent - 0.3) < 1e-10
        print("✓ GpuState basic functionality")
    except Exception as e:
        print(f"✗ GpuState functionality: {e}")
        return False
    
    # Test SchedulingWeights
    try:
        weights = SchedulingWeights(
            cache_locality=0.3,
            thermal_headroom=0.3,
            memory_availability=0.2,
            compute_availability=0.1,
            migration_cost=0.1,
        )
        assert weights.validate(), "Weights should sum to 1.0"
        
        bad_weights = SchedulingWeights(
            cache_locality=0.5,
            thermal_headroom=0.5,
            memory_availability=0.5,
            compute_availability=0.5,
            migration_cost=0.5,
        )
        assert not bad_weights.validate(), "Weights should not validate if sum != 1.0"
        print("✓ SchedulingWeights validation")
    except Exception as e:
        print(f"✗ SchedulingWeights validation: {e}")
        return False
    
    print("\n✅ All Python imports and basic functionality tests passed!")
    return True


def test_rust_structure():
    """Verify Rust project structure exists."""
    print("\nChecking Rust project structure...")
    
    rust_files = [
        "Cargo.toml",
        "thermacache-types/Cargo.toml",
        "thermacache-types/src/lib.rs",
        "thermacache-types/build.rs",
        "thermacache-scheduler/Cargo.toml",
        "thermacache-scheduler/src/lib.rs",
        "thermacache-scheduler/src/cache_registry.rs",
        "thermacache-scheduler/src/config.rs",
        "thermacache-scheduler/src/thermal_model.rs",
        "thermacache-telemetry/Cargo.toml",
    ]
    
    for f in rust_files:
        path = os.path.join(project_root, f)
        if os.path.exists(path):
            print(f"✓ {f}")
        else:
            print(f"✗ {f} (missing)")
            return False
    
    print("✅ Rust project structure verified!")
    return True


def main():
    print("=" * 60)
    print("ThermaCache AI - Structure Verification")
    print("=" * 60)
    
    success = True
    success &= test_rust_structure()
    success &= test_imports()
    
    print("\n" + "=" * 60)
    if success:
        print("✅ ALL CHECKS PASSED")
        print("=" * 60)
        return 0
    else:
        print("❌ SOME CHECKS FAILED")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    sys.exit(main())