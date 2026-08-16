//! Configuration management for ThermaCache

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    pub weights: SchedulingWeights,
    pub decision_timeout_ms: u64,
    pub bind_address: String,
    pub grpc_port: u16,
    pub http_port: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulingWeights {
    pub cache_locality: f64,
    pub thermal_headroom: f64,
    pub memory_availability: f64,
    pub compute_availability: f64,
    pub migration_cost: f64,
}

impl Default for SchedulingWeights {
    fn default() -> Self {
        Self {
            cache_locality: 0.3,
            thermal_headroom: 0.3,
            memory_availability: 0.2,
            compute_availability: 0.1,
            migration_cost: 0.1,
        }
    }
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            weights: SchedulingWeights::default(),
            decision_timeout_ms: 1,
            bind_address: "0.0.0.0".to_string(),
            grpc_port: 50051,
            http_port: 8080,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryConfig {
    pub collection_interval_ms: u64,
    pub nvml_enabled: bool,
    pub ebpf_enabled: bool,
    pub gpu_ids: Option<Vec<u32>>,
    pub scheduler_endpoint: String,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            collection_interval_ms: 100,
            nvml_enabled: true,
            ebpf_enabled: false,
            gpu_ids: None,
            scheduler_endpoint: "http://localhost:50051".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheConfig {
    pub max_blocks_per_gpu: usize,
    pub eviction_policy: EvictionPolicy,
    pub zero_copy_enabled: bool,
    pub cache_salt_required: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EvictionPolicy {
    Lru,
    Lfu,
    ThermalAware,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            max_blocks_per_gpu: 10000,
            eviction_policy: EvictionPolicy::Lru,
            zero_copy_enabled: true,
            cache_salt_required: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationConfig {
    pub enabled: bool,
    pub gpu_count: usize,
    pub gpu_model: String,
    pub thermal_capacity: f64,
    pub thermal_resistance: f64,
    pub ambient_temp_celsius: f64,
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            gpu_count: 4,
            gpu_model: "A100".to_string(),
            thermal_capacity: 100.0,
            thermal_resistance: 0.1,
            ambient_temp_celsius: 25.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThermacacheConfig {
    pub scheduler: SchedulerConfig,
    pub telemetry: TelemetryConfig,
    pub cache: CacheConfig,
    pub simulation: SimulationConfig,
    pub log_level: String,
}

impl Default for ThermacacheConfig {
    fn default() -> Self {
        Self {
            scheduler: SchedulerConfig::default(),
            telemetry: TelemetryConfig::default(),
            cache: CacheConfig::default(),
            simulation: SimulationConfig::default(),
            log_level: "info".to_string(),
        }
    }
}

impl ThermacacheConfig {
    pub fn load_from_file(path: &PathBuf) -> Result<Self, config::ConfigError> {
        let mut builder = config::Config::builder();
        builder = builder.add_source(config::File::from(path.clone()));
        builder = builder.add_source(config::Environment::with_prefix("THERMACACHE"));
        builder.build()?.try_deserialize()
    }
}