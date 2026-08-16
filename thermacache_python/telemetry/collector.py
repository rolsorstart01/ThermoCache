#!/usr/bin/env python3
"""
ThermaCache AI - NVML Telemetry Collector

Collects real-time GPU metrics using NVIDIA NVML and pushes to scheduler.
"""

import asyncio
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional

import grpc
import pynvml

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thermacache_python.shared.types import GpuState, ContentHash

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TelemetryConfig:
    collection_interval_ms: int = 100
    nvml_enabled: bool = True
    scheduler_endpoint: str = "http://localhost:50051"
    gpu_ids: Optional[List[int]] = None


class NvmlCollector:
    """Collects GPU telemetry via NVML."""

    def __init__(self, config: TelemetryConfig):
        self.config = config
        self._initialized = False
        self._device_handles = []

    def initialize(self) -> bool:
        """Initialize NVML and enumerate GPUs."""
        try:
            pynvml.nvmlInit()
            self._initialized = True

            device_count = pynvml.nvmlDeviceGetCount()
            logger.info(f"Found {device_count} GPU(s)")

            if self.config.gpu_ids:
                target_ids = self.config.gpu_ids
            else:
                target_ids = list(range(device_count))

            for gpu_id in target_ids:
                if gpu_id < device_count:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
                    self._device_handles.append((gpu_id, handle))
                    name = pynvml.nvmlDeviceGetName(handle)
                    logger.info(f"  GPU {gpu_id}: {name}")
                else:
                    logger.warning(f"GPU {gpu_id} not found (only {device_count} GPUs)")

            return True
        except pynvml.NVMLError as e:
            logger.error(f"Failed to initialize NVML: {e}")
            return False

    def is_available(self) -> bool:
        """Check if NVML is available and initialized."""
        return self._initialized and len(self._device_handles) > 0

    def collect_all(self) -> List[GpuState]:
        """Collect telemetry from all GPUs."""
        if not self.is_available():
            return []

        gpu_states = []
        for gpu_id, handle in self._device_handles:
            try:
                state = self._collect_gpu(gpu_id, handle)
                gpu_states.append(state)
            except Exception as e:
                logger.error(f"Error collecting GPU {gpu_id}: {e}")

        return gpu_states

    def _collect_gpu(self, gpu_id: int, handle) -> GpuState:
        """Collect telemetry for a single GPU."""
        # Temperature
        try:
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        except pynvml.NVMLError:
            temp = 0

        # Power
        try:
            power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
            power_watts = power_mw / 1000.0
        except pynvml.NVMLError:
            power_watts = 0.0

        # Utilization
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpu_util = util.gpu / 100.0
            mem_util = util.memory / 100.0
        except pynvml.NVMLError:
            gpu_util = 0.0
            mem_util = 0.0

        # Memory
        try:
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            mem_used = mem_info.used
            mem_total = mem_info.total
        except pynvml.NVMLError:
            mem_used = 0
            mem_total = 0

        # Clocks
        try:
            clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS)
            max_clock = pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS)
        except pynvml.NVMLError:
            clock = 0
            max_clock = 0

        # Throttle state
        try:
            throttle = pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
            is_throttled = throttle != 0
            throttle_reason = str(throttle)
        except pynvml.NVMLError:
            is_throttled = False
            throttle_reason = ""

        # Fan speed
        try:
            fan_speed = pynvml.nvmlDeviceGetFanSpeed(handle)
        except pynvml.NVMLError:
            fan_speed = 0.0

        # Thermal limit
        try:
            thermal_limit = pynvml.nvmlDeviceGetTemperatureThreshold(handle, pynvml.NVML_TEMPERATURE_THRESHOLD_SHUTDOWN)
        except pynvml.NVMLError:
            thermal_limit = 83.0  # Default for most GPUs

        return GpuState(
            gpu_id=gpu_id,
            node_id=0,  # Single node for now
            temperature_celsius=float(temp),
            thermal_limit_celsius=float(thermal_limit),
            power_watts=power_watts,
            utilization_gpu=gpu_util,
            utilization_memory=mem_util,
            memory_used_bytes=mem_used,
            memory_total_bytes=mem_total,
            clock_mhz=clock,
            max_clock_mhz=max_clock,
            is_throttled=is_throttled,
            throttle_reason=throttle_reason,
            fan_speed_percent=float(fan_speed),
            resident_contexts=[],  # Filled by scheduler
            thermal_headroom=0.0,  # Computed by scheduler
            temperature_trend=0.0,  # Computed by scheduler
            timestamp_ns=int(time.time() * 1e9),
        )

    def shutdown(self):
        """Clean up NVML."""
        if self._initialized:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass
            self._initialized = False


async def run_collector(config: TelemetryConfig):
    """Main collector loop."""
    collector = NvmlCollector(config)

    if not collector.initialize():
        logger.error("Failed to initialize collector, exiting")
        return

    logger.info(f"Starting telemetry collection every {config.collection_interval_ms}ms")

    try:
        while True:
            start = time.time()
            gpu_states = collector.collect_all()

            # TODO: Push to scheduler via gRPC
            for gpu in gpu_states:
                logger.info(
                    f"GPU {gpu.gpu_id}: {gpu.temperature_celsius:.1f}°C, "
                    f"{gpu.power_watts:.1f}W, {gpu.utilization_gpu*100:.1f}% util, "
                    f"{gpu.memory_used_bytes/1e9:.1f}/{gpu.memory_total_bytes/1e9:.1f}GB"
                )

            elapsed = time.time() - start
            sleep_time = max(0, config.collection_interval_ms / 1000.0 - elapsed)
            await asyncio.sleep(sleep_time)
    except KeyboardInterrupt:
        logger.info("Shutting down collector")
    finally:
        collector.shutdown()


def main():
    config = TelemetryConfig(
        collection_interval_ms=int(os.getenv("THERMACACHE_TELEMETRY__COLLECTION_INTERVAL_MS", "100")),
        scheduler_endpoint=os.getenv("THERMACACHE_TELEMETRY__SCHEDULER_ENDPOINT", "http://localhost:50051"),
    )

    # Parse GPU IDs
    gpu_ids_str = os.getenv("THERMACACHE_TELEMETRY__GPU_IDS", "")
    if gpu_ids_str:
        config.gpu_ids = [int(x.strip()) for x in gpu_ids_str.split(",")]

    asyncio.run(run_collector(config))


if __name__ == "__main__":
    main()