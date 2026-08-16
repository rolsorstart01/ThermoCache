//! ThermCache AI - Shared types and protobuf-generated code

// Include the generated protobuf code
include!(concat!(env!("OUT_DIR"), "/thermacache.rs"));

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use thermacache::*;

/// Wrapper for SHA256 content hash (32 bytes)
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContentHash([u8; 32]);

impl ContentHash {
    /// Compute SHA256 hash of content
    pub fn compute(content: &[u8]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(content);
        let result = hasher.finalize();
        let mut hash = [0u8; 32];
        hash.copy_from_slice(&result);
        Self(hash)
    }

    /// Compute hash with CBOR serialization for reproducible hashing
    pub fn compute_cbor<T: serde::Serialize>(
        value: &T,
    ) -> Result<Self, ciborium::ser::Error<std::io::Error>> {
        let mut buf = Vec::new();
        ciborium::into_writer(value, &mut buf)?;
        Ok(Self::compute(&buf))
    }

    /// Get raw bytes
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Convert to hex string
    pub fn to_hex(&self) -> String {
        hex::encode(self.0)
    }

    /// Create from hex string
    pub fn from_hex(hex_str: &str) -> Result<Self, hex::FromHexError> {
        let bytes = hex::decode(hex_str)?;
        if bytes.len() != 32 {
            return Err(hex::FromHexError::InvalidStringLength);
        }
        let mut hash = [0u8; 32];
        hash.copy_from_slice(&bytes);
        Ok(Self(hash))
    }

    /// Prefix for display: sha256:abc123...
    pub fn to_prefixed_hex(&self) -> String {
        format!("sha256:{}", &self.to_hex()[..16])
    }
}

impl fmt::Debug for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ContentHash({})", self.to_prefixed_hex())
    }
}

impl fmt::Display for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_prefixed_hex())
    }
}

impl From<ContentHash> for thermacache::ContentHash {
    fn from(hash: ContentHash) -> Self {
        thermacache::ContentHash {
            value: hash.0.to_vec(),
        }
    }
}

impl From<thermacache::ContentHash> for ContentHash {
    fn from(hash: thermacache::ContentHash) -> Self {
        let mut bytes = [0u8; 32];
        bytes.copy_from_slice(&hash.value);
        Self(bytes)
    }
}

/// Block hash with parent chain (matching vLLM's approach)
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockHash {
    pub parent_hash: Option<ContentHash>,
    pub block_tokens: Vec<u32>,      // Token IDs
    pub extra_hash: Option<Vec<u8>>, // LoRA ID, multimodal hash, cache_salt
    pub computed_hash: ContentHash,
}

impl BlockHash {
    /// Create new block hash
    pub fn new(
        parent_hash: Option<ContentHash>,
        block_tokens: &[u32],
        extra_hash: Option<&[u8]>,
    ) -> Self {
        let mut hasher = Sha256::new();

        // Hash parent
        if let Some(parent) = &parent_hash {
            hasher.update(parent.as_bytes());
        } else {
            hasher.update(b"ROOT");
        }

        // Hash block tokens (CBOR encoded for reproducibility)
        let tokens_cbor = ciborium::to_vec(block_tokens).unwrap_or_default();
        hasher.update(&tokens_cbor);

        // Hash extra data
        if let Some(extra) = extra_hash {
            hasher.update(extra);
        }

        let computed = ContentHash::compute(&hasher.finalize());

        Self {
            parent_hash,
            block_tokens: block_tokens.to_vec(),
            extra_hash: extra_hash.map(|e| e.to_vec()),
            computed_hash: computed,
        }
    }

    /// Verify block hash matches expected content
    pub fn verify(&self, block_tokens: &[u32], parent_hash: Option<ContentHash>) -> bool {
        let expected = Self::new(parent_hash, block_tokens, self.extra_hash.as_deref());
        self.computed_hash == expected.computed_hash
    }

    /// Get the computed hash as ContentHash
    pub fn content_hash(&self) -> ContentHash {
        self.computed_hash
    }
}

/// Unique block identifier
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Debug)]
pub struct BlockId(pub u64);

impl BlockId {
    pub fn new(id: u64) -> Self {
        Self(id)
    }

    pub fn next(&self) -> Self {
        Self(self.0 + 1)
    }
}

impl fmt::Display for BlockId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "block-{}", self.0)
    }
}

/// GPU location for block placement
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuLocation {
    pub node_id: u32,
    pub gpu_id: u32,
    pub memory_offset: Option<u64>,
}

impl GpuLocation {
    pub fn new(node_id: u32, gpu_id: u32) -> Self {
        Self {
            node_id,
            gpu_id,
            memory_offset: None,
        }
    }

    pub fn with_offset(node_id: u32, gpu_id: u32, offset: u64) -> Self {
        Self {
            node_id,
            gpu_id,
            memory_offset: Some(offset),
        }
    }
}

/// Scheduling weights (configurable)
#[derive(Clone, Debug, Serialize, Deserialize)]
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

impl SchedulingWeights {
    pub fn validate(&self) -> Result<(), String> {
        let sum = self.cache_locality
            + self.thermal_headroom
            + self.memory_availability
            + self.compute_availability
            + self.migration_cost;
        if (sum - 1.0).abs() > 0.001 {
            return Err(format!("Weights must sum to 1.0, got {}", sum));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn test_content_hash_hex() {
        let hash = ContentHash::compute(b"test");
        let hex = hash.to_hex();
        assert_eq!(hex.len(), 64); // 32 bytes = 64 hex chars

        let parsed = ContentHash::from_hex(&hex).unwrap();
        assert_eq!(hash, parsed);
    }

    #[test]
    fn test_block_hash_with_parent() {
        let parent = ContentHash::compute(b"parent");
        let block = BlockHash::new(Some(parent), &[1, 2, 3, 4], None);
        assert!(block.verify(&[1, 2, 3, 4], Some(parent)));
        assert!(!block.verify(&[1, 2, 3, 5], Some(parent)));
    }

    #[test]
    fn test_block_hash_root() {
        let block = BlockHash::new(None, &[1, 2, 3, 4], None);
        assert!(block.verify(&[1, 2, 3, 4], None));
    }

    #[test]
    fn test_block_hash_with_extra() {
        let parent = ContentHash::compute(b"parent");
        let extra = b"cache_salt_123";
        let block = BlockHash::new(Some(parent), &[1, 2, 3, 4], Some(extra));
        assert!(block.verify(&[1, 2, 3, 4], Some(parent)));
    }

    #[test]
    fn test_scheduling_weights_default() {
        let weights = SchedulingWeights::default();
        weights.validate().unwrap();
    }

    #[test]
    fn test_scheduling_weights_invalid() {
        let weights = SchedulingWeights {
            cache_locality: 0.5,
            thermal_headroom: 0.5,
            memory_availability: 0.5,
            compute_availability: 0.5,
            migration_cost: 0.5,
        };
        assert!(weights.validate().is_err());
    }
}