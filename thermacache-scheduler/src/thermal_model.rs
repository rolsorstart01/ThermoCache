//! Thermal model and scoring for GPU scheduling

use thermacache_types::{ContentHash, GpuState, SchedulingWeights};
use statrs::statistics::Statistics;

/// Calculate thermal headroom (0.0 = no headroom, 1.0 = maximum headroom)
pub fn calculate_thermal_headroom(gpu: &GpuState, ambient_temp: f64) -> f64 {
    let limit = gpu.thermal_limit_celsius;
    let current = gpu.temperature_celsius;
    
    if limit <= ambient_temp {
        return 0.0;
    }
    
    let headroom = (limit - current) / (limit - ambient_temp);
    headroom.clamp(0.0, 1.0)
}

/// Calculate temperature trend (degrees C per second) using linear regression
pub fn calculate_temperature_trend(history: &[f64], time_step_sec: f64) -> f64 {
    if history.len() < 2 {
        return 0.0;
    }
    
    let n = history.len() as f64;
    let x_sum: f64 = (0..history.len()).map(|i| i as f64 * time_step_sec).sum();
    let y_sum: f64 = history.iter().sum();
    let xy_sum: f64 = history.iter()
        .enumerate()
        .map(|(i, &y)| i as f64 * time_step_sec * y)
        .sum();
    let x2_sum: f64 = (0..history.len()).map(|i| (i as f64 * time_step_sec).powi(2)).sum();
    
    let slope = (n * xy_sum - x_sum * y_sum) / (n * x2_sum - x_sum.powi(2));
    slope
}

/// Predict temperature after running workload using RC thermal model
/// C * dT/dt = P_in - (T - T_ambient) / R
pub fn predict_temperature_trajectory(
    current_temp: f64,
    power_watts: f64,
    thermal_capacity: f64,  // J/K
    thermal_resistance: f64, // K/W
    ambient_temp: f64,
    duration_sec: f64,
    time_step: f64,
) -> Vec<f64> {
    let mut trajectory = Vec::new();
    let mut temp = current_temp;
    let mut time = 0.0;
    
    while time < duration_sec {
        trajectory.push(temp);
        
        // RC model: dT/dt = (P_in - (T - T_amb)/R) / C
        let heat_out = (temp - ambient_temp) / thermal_resistance;
        let net_power = power_watts - heat_out;
        let dtemp_dt = net_power / thermal_capacity;
        
        temp += dtemp_dt * time_step;
        time += time_step;
    }
    
    trajectory
}

/// Estimate energy consumption for a workload
pub fn estimate_workload_energy(
    prefill_tokens: u32,
    decode_tokens: u32,
    cache_hit_ratio: f64,
    model_flops_per_token: f64,
    model_memory_bytes_per_token: f64,
    gpu_power_idle: f64,
    gpu_power_peak: f64,
    gpu_utilization_prefill: f64,
    gpu_utilization_decode: f64,
) -> f64 {
    // Prefill energy
    let prefill_flops = prefill_tokens as f64 * model_flops_per_token;
    let prefill_memory_gb = prefill_tokens as f64 * model_memory_bytes_per_token * (1.0 - cache_hit_ratio) / 1e9;
    let prefill_time_sec = prefill_flops / (gpu_utilization_prefill * 1e12); // Assume 1 TFLOPs baseline
    let prefill_power = gpu_power_idle + (gpu_power_peak - gpu_power_idle) * gpu_utilization_prefill;
    let prefill_energy = prefill_power * prefill_time_sec;
    
    // Decode energy (memory bound)
    let decode_memory_gb = decode_tokens as f64 * model_memory_bytes_per_token / 1e9;
    let decode_time_sec = decode_memory_gb / (gpu_utilization_decode * 1000.0); // Assume 1 TB/s bandwidth
    let decode_power = gpu_power_idle + (gpu_power_peak - gpu_power_idle) * gpu_utilization_decode;
    let decode_energy = decode_power * decode_time_sec;
    
    prefill_energy + decode_energy
}

/// Calculate cache locality score (Jaccard similarity)
pub fn calculate_cache_locality(
    required_hashes: &[ContentHash],
    resident_hashes: &[ContentHash],
) -> f64 {
    if required_hashes.is_empty() {
        return 0.0;
    }
    
    let required_set: std::collections::HashSet<_> = required_hashes.iter().collect();
    let resident_set: std::collections::HashSet<_> = resident_hashes.iter().collect();
    
    let intersection = required_set.intersection(&resident_set).count();
    let union = required_set.union(&resident_set).count();
    
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

/// Calculate migration cost (estimated time to copy missing blocks)
pub fn calculate_migration_cost(
    required_hashes: &[ContentHash],
    resident_hashes: &[ContentHash],
    block_size_bytes: u64,
    memory_bandwidth_gbps: f64,
) -> f64 {
    let required_set: std::collections::HashSet<_> = required_hashes.iter().collect();
    let resident_set: std::collections::HashSet<_> = resident_hashes.iter().collect();
    
    let missing = required_set.difference(&resident_set).count();
    let bytes_to_copy = missing as u64 * block_size_bytes;
    let bandwidth_bytes_per_sec = memory_bandwidth_gbps * 1e9;
    
    bytes_to_copy as f64 / bandwidth_bytes_per_sec
}

/// Compute combined scheduling score
pub fn calculate_scheduling_score(
    request_hashes: &[ContentHash],
    gpu: &GpuState,
    weights: &SchedulingWeights,
    block_size_bytes: u64,
    memory_bandwidth_gbps: f64,
    ambient_temp: f64,
) -> f64 {
    // Cache locality
    let cache_locality = calculate_cache_locality(request_hashes, &gpu.resident_contexts);
    
    // Thermal headroom
    let thermal_headroom = calculate_thermal_headroom(gpu, ambient_temp);
    
    // Memory availability
    let memory_availability = if gpu.memory_total_bytes > 0 {
        1.0 - (gpu.memory_used_bytes as f64 / gpu.memory_total_bytes as f64)
    } else {
        0.0
    };
    
    // Compute availability
    let compute_availability = 1.0 - gpu.utilization_gpu;
    
    // Migration cost (negative contribution)
    let migration_cost = calculate_migration_cost(
        request_hashes,
        &gpu.resident_contexts,
        block_size_bytes,
        memory_bandwidth_gbps,
    );
    // Normalize migration cost (assume max 100ms is worst case)
    let migration_score = (1.0 - (migration_cost / 0.1)).clamp(0.0, 1.0);
    
    // Weighted sum
    weights.cache_locality * cache_locality
        + weights.thermal_headroom * thermal_headroom
        + weights.memory_availability * memory_availability
        + weights.compute_availability * compute_availability
        - weights.migration_cost * (1.0 - migration_score)
}

#[cfg(test)]
mod tests {
    use super::*;
    use thermacache_types::{ContentHash, GpuState};

    #[test]
    fn test_thermal_headroom_calculation() {
        let gpu = GpuState {
            temperature_celsius: 61.0,
            thermal_limit_celsius: 83.0,
            ..Default::default()
        };
        let headroom = calculate_thermal_headroom(&gpu, 25.0);
        // (83 - 61) / (83 - 25) = 22/58 ≈ 0.379
        assert!((headroom - 0.379).abs() < 0.01);
    }

    #[test]
    fn test_thermal_headroom_low() {
        let gpu = GpuState {
            temperature_celsius: 81.0,
            thermal_limit_celsius: 83.0,
            ..Default::default()
        };
        let headroom = calculate_thermal_headroom(&gpu, 25.0);
        assert!(headroom < 0.05);
    }

    #[test]
    fn test_temperature_trend() {
        let history = vec![60.0, 62.0, 65.0, 68.0, 70.0];
        let trend = calculate_temperature_trend(&history, 1.0);
        assert!(trend > 0.0); // Rising
    }

    #[test]
    fn test_temperature_trend_falling() {
        let history = vec![70.0, 68.0, 65.0, 62.0, 60.0];
        let trend = calculate_temperature_trend(&history, 1.0);
        assert!(trend < 0.0); // Falling
    }

    #[test]
    fn test_cache_locality_perfect() {
        let hash_a = ContentHash::compute(b"A");
        let hash_b = ContentHash::compute(b"B");
        
        let required = vec![hash_a, hash_b];
        let resident = vec![hash_a, hash_b, ContentHash::compute(b"C")];
        
        let score = calculate_cache_locality(&required, &resident);
        assert_eq!(score, 1.0);
    }

    #[test]
    fn test_cache_locality_none() {
        let hash_a = ContentHash::compute(b"A");
        let hash_b = ContentHash::compute(b"B");
        let hash_c = ContentHash::compute(b"C");
        
        let required = vec![hash_a, hash_b];
        let resident = vec![hash_c];
        
        let score = calculate_cache_locality(&required, &resident);
        assert_eq!(score, 0.0);
    }

    #[test]
    fn test_cache_locality_partial() {
        let hash_a = ContentHash::compute(b"A");
        let hash_b = ContentHash::compute(b"B");
        let hash_c = ContentHash::compute(b"C");
        
        let required = vec![hash_a, hash_b];
        let resident = vec![hash_a, hash_c];
        
        let score = calculate_cache_locality(&required, &resident);
        assert!((score - 0.333).abs() < 0.01); // 1/3
    }

    #[test]
    fn test_predict_temperature_trajectory() {
        let trajectory = predict_temperature_trajectory(
            50.0,    // current temp
            300.0,   // power watts
            100.0,   // thermal capacity J/K
            0.1,     // thermal resistance K/W
            25.0,    // ambient
            10.0,    // duration
            1.0,     // time step
        );
        
        assert_eq!(trajectory.len(), 10);
        // Should approach steady state: T = 25 + 300 * 0.1 = 55°C
        assert!((trajectory.last().unwrap() - 55.0).abs() < 2.0);
    }
}