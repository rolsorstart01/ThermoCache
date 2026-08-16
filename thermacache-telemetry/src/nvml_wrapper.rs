//! NVML wrapper for GPU telemetry

use nvml_wrapper::Nvml;
use thermacache_types::GpuState;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct NvmlCollector {
    nvml: Nvml,
    device_indices: Vec<u32>,
}

impl NvmlCollector {
    pub fn new(device_indices: Option<Vec<u32>>) -> Result<Self, nvml_wrapper::error::NvmlError> {
        let nvml = Nvml::init()?;
        let device_count = nvml.device_count()?;
        
        let device_indices = device_indices.unwrap_or_else(|| (0..device_count).collect());
        
        // Validate indices
        for &idx in &device_indices {
            if idx >= device_count {
                return Err(nvml_wrapper::error::NvmlError::InvalidArgument);
            }
        }
        
        Ok(Self { nvml, device_indices })
    }
    
    pub fn collect_all(&self) -> Vec<GpuState> {
        let mut states = Vec::new();
        
        for &gpu_id in &self.device_indices {
            if let Ok(state) = self.collect_gpu(gpu_id) {
                states.push(state);
            }
        }
        
        states
    }
    
    fn collect_gpu(&self, gpu_id: u32) -> Result<GpuState, nvml_wrapper::error::NvmlError> {
        let device = self.nvml.device_by_index(gpu_id)?;
        
        // Temperature
        let temperature = device.temperature(nvml_wrapper::enum_wrappers::device::TemperatureSensor::Gpu)
            .unwrap_or(0) as f64;
        
        // Power
        let power = device.power_usage().unwrap_or(0) as f64 / 1000.0;
        
        // Utilization
        let utilization = device.utilization_rates().unwrap_or_default();
        let gpu_util = utilization.gpu as f64 / 100.0;
        let mem_util = utilization.memory as f64 / 100.0;
        
        // Memory
        let memory = device.memory_info().unwrap_or_default();
        let mem_used = memory.used;
        let mem_total = memory.total;
        
        // Clocks
        let clock = device.clock_info(nvml_wrapper::enum_wrappers::device::Clock::Graphics).unwrap_or(0);
        let max_clock = device.max_clock_info(nvml_wrapper::enum_wrappers::device::Clock::Graphics).unwrap_or(0);
        
        // Throttle
        let throttle_reasons = device.current_clocks_throttle_reasons().unwrap_or_default();
        let is_throttled = !throttle_reasons.is_empty();
        let throttle_reason = format!("{:?}", throttle_reasons);
        
        // Fan speed
        let fan_speed = device.fan_speed().unwrap_or(0) as f64;
        
        // Thermal limit
        let thermal_limit = device.temperature_threshold(nvml_wrapper::enum_wrappers::device::TemperatureThreshold::Shutdown)
            .unwrap_or(83) as f64;
        
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos() as i64;
        
        Ok(GpuState {
            gpu_id,
            node_id: 0,
            temperature_celsius: temperature,
            thermal_limit_celsius: thermal_limit,
            power_watts: power,
            utilization_gpu: gpu_util,
            utilization_memory: mem_util,
            memory_used_bytes: mem_used,
            memory_total_bytes: mem_total,
            clock_mhz: clock,
            max_clock_mhz: max_clock,
            is_throttled,
            throttle_reason,
            fan_speed_percent: fan_speed,
            resident_contexts: Vec::new(),
            thermal_headroom: 0.0,
            temperature_trend: 0.0,
            timestamp_ns: timestamp,
        })
    }
}