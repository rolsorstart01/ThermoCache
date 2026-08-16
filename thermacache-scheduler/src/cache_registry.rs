//! Cache registry for KV-cache block deduplication

use thermacache_types::{BlockHash, BlockId, BlockMetadata, ContentHash, GpuLocation, SchedulingWeights};
use parking_lot::RwLock;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// LRU entry for free queue
#[derive(Debug, Clone)]
struct FreeQueueEntry {
    block_id: BlockId,
    hash: ContentHash,
    prev: Option<BlockId>,
    next: Option<BlockId>,
}

/// Cache registry for managing KV-cache blocks with deduplication
#[derive(Debug)]
pub struct CacheRegistry {
    /// Map from content hash to block metadata
    blocks: RwLock<HashMap<ContentHash, BlockMetadata>>,
    /// Block ID to content hash reverse lookup
    block_to_hash: RwLock<HashMap<BlockId, ContentHash>>,
    /// LRU free queue (doubly linked list via BlockId)
    free_queue: RwLock<HashMap<BlockId, FreeQueueEntry>>,
    /// Head of free queue (LRU)
    free_head: RwLock<Option<BlockId>>,
    /// Tail of free queue (MRU)
    free_tail: RwLock<Option<BlockId>>,
    /// Next block ID
    next_block_id: RwLock<u64>,
    /// Maximum blocks per GPU
    max_blocks_per_gpu: usize,
    /// Current block count per GPU
    gpu_block_counts: RwLock<HashMap<(u32, u32), usize>>,
}

impl CacheRegistry {
    pub fn new(max_blocks_per_gpu: usize) -> Self {
        Self {
            blocks: RwLock::new(HashMap::new()),
            block_to_hash: RwLock::new(HashMap::new()),
            free_queue: RwLock::new(HashMap::new()),
            free_head: RwLock::new(None),
            free_tail: RwLock::new(None),
            next_block_id: RwLock::new(1),
            max_blocks_per_gpu,
            gpu_block_counts: RwLock::new(HashMap::new()),
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(10000)
    }

    /// Register a new context block or return existing
    pub fn register(
        &self,
        content_hash: ContentHash,
        location: GpuLocation,
        size_bytes: u64,
        thermal_affinity: f64,
        block_hash: BlockHash,
    ) -> Result<BlockId, CacheError> {
        let mut blocks = self.blocks.write();
        
        // Check if already exists
        if let Some(existing) = blocks.get(&content_hash) {
            // Increment ref count
            let mut metadata = existing.clone();
            metadata.ref_count += 1;
            blocks.insert(content_hash, metadata);
            return Ok(existing.block_id);
        }

        // Create new block
        let block_id = {
            let mut next_id = self.next_block_id.write();
            let id = BlockId(*next_id);
            *next_id += 1;
            id
        };

        let now_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos() as i64;

        let metadata = BlockMetadata {
            block_id,
            content_hash,
            location: location.clone(),
            ref_count: 1,
            size_bytes,
            last_access_ns: now_ns,
            thermal_affinity,
            block_hash,
        };

        // Update GPU block count
        let gpu_key = (location.node_id, location.gpu_id);
        {
            let mut counts = self.gpu_block_counts.write();
            *counts.entry(gpu_key).or_insert(0) += 1;
        }

        // Check capacity
        let counts = self.gpu_block_counts.read();
        if counts.get(&gpu_key).copied().unwrap_or(0) > self.max_blocks_per_gpu {
            // Need to evict
            drop(counts);
            self.evict_lru(location.node_id, location.gpu_id)?;
        }

        // Insert into registry
        blocks.insert(content_hash, metadata.clone());
        self.block_to_hash.write().insert(block_id, content_hash);

        Ok(block_id)
    }

    /// Lookup block by content hash
    pub fn lookup(&self, content_hash: ContentHash) -> Option<BlockMetadata> {
        let blocks = self.blocks.read();
        blocks.get(&content_hash).cloned()
    }

    /// Retain (increment ref count) a block
    pub fn retain(&self, block_id: BlockId) -> Result<u32, CacheError> {
        let mut blocks = self.blocks.write();
        let block_to_hash = self.block_to_hash.read();
        
        let content_hash = block_to_hash.get(&block_id)
            .ok_or(CacheError::BlockNotFound)?;
        
        let metadata = blocks.get_mut(content_hash)
            .ok_or(CacheError::BlockNotFound)?;
        
        metadata.ref_count += 1;
        metadata.last_access_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos() as i64;
        
        // Remove from free queue if present
        self.remove_from_free_queue(block_id);
        
        Ok(metadata.ref_count)
    }

    /// Release (decrement ref count) a block
    pub fn release(&self, block_id: BlockId) -> Result<u32, CacheError> {
        let mut blocks = self.blocks.write();
        let block_to_hash = self.block_to_hash.read();
        
        let content_hash = block_to_hash.get(&block_id)
            .ok_or(CacheError::BlockNotFound)?;
        
        let metadata = blocks.get_mut(content_hash)
            .ok_or(CacheError::BlockNotFound)?;
        
        if metadata.ref_count == 0 {
            return Err(CacheError::InvalidRefCount);
        }
        
        metadata.ref_count -= 1;
        
        if metadata.ref_count == 0 {
            // Add to free queue (MRU position - tail)
            self.add_to_free_queue(block_id, *content_hash);
        }
        
        Ok(metadata.ref_count)
    }

    /// Evict a specific block
    pub fn evict(&self, block_id: BlockId) -> Result<bool, CacheError> {
        let mut blocks = self.blocks.write();
        let mut block_to_hash = self.block_to_hash.write();
        
        let content_hash = block_to_hash.get(&block_id)
            .ok_or(CacheError::BlockNotFound)?;
        
        let metadata = blocks.get(content_hash)
            .ok_or(CacheError::BlockNotFound)?;
        
        if metadata.ref_count > 0 {
            return Err(CacheError::BlockInUse);
        }
        
        // Remove from free queue
        self.remove_from_free_queue(block_id);
        
        // Update GPU block count
        let gpu_key = (metadata.location.node_id, metadata.location.gpu_id);
        {
            let mut counts = self.gpu_block_counts.write();
            if let Some(count) = counts.get_mut(&gpu_key) {
                *count = count.saturating_sub(1);
            }
        }
        
        // Remove from registry
        blocks.remove(content_hash);
        block_to_hash.remove(&block_id);
        
        Ok(true)
    }

    /// Evict LRU block from a specific GPU
    fn evict_lru(&self, node_id: u32, gpu_id: u32) -> Result<(), CacheError> {
        let free_queue = self.free_queue.read();
        let free_head = self.free_head.read();
        
        // Find first block on this GPU
        let mut current = *free_head;
        while let Some(block_id) = current {
            let entry = free_queue.get(&block_id);
            if let Some(entry) = entry {
                let blocks = self.blocks.read();
                if let Some(metadata) = blocks.get(&entry.hash) {
                    if metadata.location.node_id == node_id && metadata.location.gpu_id == gpu_id {
                        drop(blocks);
                        drop(free_queue);
                        drop(free_head);
                        self.evict(block_id)?;
                        return Ok(());
                    }
                }
                current = entry.next;
            } else {
                break;
            }
        }
        
        Err(CacheError::NoEvictableBlocks)
    }

    /// Add block to free queue (tail = MRU)
    fn add_to_free_queue(&self, block_id: BlockId, hash: ContentHash) {
        let mut free_queue = self.free_queue.write();
        let mut free_tail = self.free_tail.write();
        let mut free_head = self.free_head.write();
        
        let entry = FreeQueueEntry {
            block_id,
            hash,
            prev: *free_tail,
            next: None,
        };
        
        if let Some(tail_id) = *free_tail {
            if let Some(tail_entry) = free_queue.get_mut(&tail_id) {
                tail_entry.next = Some(block_id);
            }
        } else {
            // Queue was empty
            *free_head = Some(block_id);
        }
        
        *free_tail = Some(block_id);
        free_queue.insert(block_id, entry);
    }

    /// Remove block from free queue
    fn remove_from_free_queue(&self, block_id: BlockId) {
        let mut free_queue = self.free_queue.write();
        let mut free_head = self.free_head.write();
        let mut free_tail = self.free_tail.write();
        
        if let Some(entry) = free_queue.remove(&block_id) {
            // Update adjacent entries
            if let Some(prev_id) = entry.prev {
                if let Some(prev_entry) = free_queue.get_mut(&prev_id) {
                    prev_entry.next = entry.next;
                }
            } else {
                // Was head
                *free_head = entry.next;
            }
            
            if let Some(next_id) = entry.next {
                if let Some(next_entry) = free_queue.get_mut(&next_id) {
                    next_entry.prev = entry.prev;
                }
            } else {
                // Was tail
                *free_tail = entry.prev;
            }
        }
    }

    /// Get registry statistics
    pub fn stats(&self) -> CacheStats {
        let blocks = self.blocks.read();
        let free_queue = self.free_queue.read();
        
        let total_blocks = blocks.len() as u64;
        let cached_blocks = blocks.values().filter(|m| m.ref_count > 0).count() as u64;
        let free_blocks = free_queue.len() as u64;
        let total_size_bytes: u64 = blocks.values().map(|m| m.size_bytes).sum();
        
        CacheStats {
            total_blocks,
            cached_blocks,
            free_blocks,
            hit_rate: 0.0, // Would need access tracking
            deduplication_ratio: 0.0, // Would need request tracking
            total_size_bytes,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CacheError {
    #[error("Block not found")]
    BlockNotFound,
    #[error("Block is in use (ref_count > 0)")]
    BlockInUse,
    #[error("Invalid reference count")]
    InvalidRefCount,
    #[error("No evictable blocks available")]
    NoEvictableBlocks,
    #[error("Capacity exceeded")]
    CapacityExceeded,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CacheStats {
    pub total_blocks: u64,
    pub cached_blocks: u64,
    pub free_blocks: u64,
    pub hit_rate: f64,
    pub deduplication_ratio: f64,
    pub total_size_bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use thermacache_types::{ContentHash, GpuLocation, BlockHash};

    #[test]
    fn test_register_and_lookup() {
        let registry = CacheRegistry::with_defaults();
        let hash = ContentHash::compute(b"test context");
        let location = GpuLocation::new(0, 0);
        let block_hash = BlockHash::new(None, &[1, 2, 3, 4], None);
        
        let block_id = registry.register(hash, location, 1024, 0.5, block_hash).unwrap();
        let found = registry.lookup(hash).unwrap();
        
        assert_eq!(found.block_id, block_id);
        assert_eq!(found.ref_count, 1);
    }

    #[test]
    fn test_reference_counting() {
        let registry = CacheRegistry::with_defaults();
        let hash = ContentHash::compute(b"shared context");
        let location = GpuLocation::new(0, 0);
        let block_hash = BlockHash::new(None, &[1, 2, 3, 4], None);
        
        let block_id = registry.register(hash, location, 1024, 0.5, block_hash).unwrap();
        
        registry.retain(block_id).unwrap();
        assert_eq!(registry.lookup(hash).unwrap().ref_count, 2);
        
        registry.release(block_id).unwrap();
        assert_eq!(registry.lookup(hash).unwrap().ref_count, 1);
    }

    #[test]
    fn test_eviction_lru() {
        let registry = CacheRegistry::new(2); // Very small capacity
        let location = GpuLocation::new(0, 0);
        
        // Register 3 blocks (exceeds capacity of 2)
        for i in 0..3 {
            let hash = ContentHash::compute(format!("context {}", i).as_bytes());
            let block_hash = BlockHash::new(None, &[i as u32], None);
            registry.register(hash, location, 1024, 0.5, block_hash).unwrap();
        }
        
        // Should have evicted LRU
        let stats = registry.stats();
        assert!(stats.total_blocks <= 2);
    }
}