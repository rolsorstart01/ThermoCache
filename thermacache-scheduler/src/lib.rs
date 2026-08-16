//! ThermCache AI - Core scheduler library

pub mod cache_registry;
pub mod config;
pub mod scheduler;
pub mod thermal_model;
pub mod api;
pub mod zero_copy;

#[cfg(test)]
mod tests;