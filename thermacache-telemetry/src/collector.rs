//! Telemetry collector service

use crate::nvml_wrapper::NvmlCollector;
use thermacache_types::GpuState;
use std::time::Duration;
use tokio::time::interval;
use tracing::{info, error, warn};

pub struct TelemetryService {
    collector: NvmlCollector,
    collection_interval: Duration,
    scheduler_endpoint: String,
}

impl TelemetryService {
    pub fn new(
        device_indices: Option<Vec<u32>>,
        collection_interval_ms: u64,
        scheduler_endpoint: String,
    ) -> Result<Self, nvml_wrapper::error::NvmlError> {
        let collector = NvmlCollector::new(device_indices)?;
        Ok(Self {
            collector,
            collection_interval: Duration::from_millis(collection_interval_ms),
            scheduler_endpoint,
        })
    }
    
    pub async fn run(&self) -> Result<(), Box<dyn std::error::Error>> {
        info!("Starting telemetry collection every {:?}", self.collection_interval);
        
        let mut interval = interval(self.collection_interval);
        
        loop {
            interval.tick().await;
            
            let gpu_states = self.collector.collect_all();
            
            for gpu in &gpu_states {
                info!(
                    "GPU {}: {:.1}°C, {:.1}W, {:.1}% util, {:.1}/{:.1}GB",
                    gpu.gpu_id,
                    gpu.temperature_celsius,
                    gpu.power_watts,
                    gpu.utilization_gpu * 100.0,
                    gpu.memory_used_bytes as f64 / 1e9,
                    gpu.memory_total_bytes as f64 / 1e9
                );
            }
            
            // TODO: Push to scheduler via gRPC
            // self.push_to_scheduler(&gpu_states).await?;
        }
    }
    
    async fn push_to_scheduler(&self, _states: &[GpuState]) -> Result<(), Box<dyn std::error::Error>> {
        // Placeholder for gRPC push
        Ok(())
    }
}