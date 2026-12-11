#pragma once
#include "storage_arena.h"
#include "codec.h"
#include <cstring>
#include <map>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace nse {
// Content-addressed, reference-counted immutable compressed page store backed
// by a fixed StorageArena. Enables O(K_dirty) page-granular Copy-on-Write,
// cross-version/cross-object compressed page deduplication, and O(|R|)
// synchronized arena defragmentation via StorageArena::compact().
//
// Integrity rule: hashes (size, CRC-32, FNV-1a-64) are strictly a candidate
// index; two pages share an arena extent ONLY after exact full-byte equality.
// Zero-length compressed payloads (e.g., exact zero-residual coordinate pages)
// consume zero arena bytes.
class PagePool : public std::enable_shared_from_this<PagePool> {
public:
    struct Key {
        uint32_t size=0,crc=0;
        uint64_t fnv1a=0;
        bool operator<(const Key& o) const noexcept{
            return std::tie(size,crc,fnv1a)<std::tie(o.size,o.crc,o.fnv1a);
        }
    };
    struct Block {
        std::shared_ptr<StorageArena> arena;
        std::weak_ptr<PagePool> pool;
        StorageArena::Extent extent{};
        Key key{};
        bool registered=false;
        ~Block(){
            const uint64_t tok=extent.token;
            if(tok&&arena)arena->release(extent);
            if(registered){
                if(auto p=pool.lock())p->on_block_destroy(key,tok);
            }
        }
        const uint8_t* data() const {
            return extent.token?arena->data(extent):nullptr;
        }
        uint32_t size() const noexcept{return key.size;}
    };
    using BlockPtr=std::shared_ptr<const Block>;

private:
    std::shared_ptr<StorageArena> arena_;
    std::map<Key,std::vector<std::weak_ptr<Block>>> index_;
    std::unordered_map<uint64_t,std::weak_ptr<Block>> by_token_;
    uint64_t unique_blocks_=0;
    BlockPtr empty_block_;
    bool auto_compact_=true;
    uint64_t compactions_=0;
    uint64_t compacted_chunks_=0;
    uint64_t compacted_bytes_=0;

    static uint64_t fnv1a_64(const uint8_t* data,size_t n) noexcept{
        uint64_t h=UINT64_C(14695981039346656037);
        for(size_t i=0;i<n;++i){h^=data[i];h*=UINT64_C(1099511628211);}
        return h;
    }
    static Key make_key(const uint8_t* data,uint32_t n) noexcept{
        if(!n)return {0,0,0};
        return {n,crc32(data,n),fnv1a_64(data,n)};
    }
    void on_block_destroy(const Key& key,uint64_t token) noexcept{
        if(!key.size)return;
        if(token)by_token_.erase(token);
        if(unique_blocks_)--unique_blocks_;
        auto it=index_.find(key);
        if(it==index_.end())return;
        auto& bucket=it->second;
        for(size_t i=0;i<bucket.size();){
            if(bucket[i].expired()){
                bucket[i]=std::move(bucket.back());
                bucket.pop_back();
            }else ++i;
        }
        if(bucket.empty())index_.erase(it);
    }

public:
    explicit PagePool(std::shared_ptr<StorageArena> arena,bool auto_compact=true)
        :arena_(std::move(arena)),empty_block_(std::make_shared<Block>()),auto_compact_(auto_compact){}
    PagePool(const PagePool&)=delete;
    PagePool& operator=(const PagePool&)=delete;

    BlockPtr intern(const uint8_t* data,uint32_t size){
        if(!size)return empty_block_;
        if(!data)throw std::invalid_argument("null compressed page payload");
        const Key key=make_key(data,size);
        auto it=index_.find(key);
        if(it!=index_.end()){
            auto& bucket=it->second;
            for(size_t i=0;i<bucket.size();){
                if(auto existing=bucket[i].lock()){
                    // Exact full-byte equality check: hash match alone never merges.
                    if(existing->size()==size&&std::memcmp(existing->data(),data,size)==0)
                        return existing;
                    ++i;
                }else{
                    bucket[i]=std::move(bucket.back());
                    bucket.pop_back();
                }
            }
            if(bucket.empty())index_.erase(it);
        }
        // Copy payload before any compaction so callers passing pointers derived
        // from the arena itself cannot suffer aliasing invalidation.
        std::vector<uint8_t> copy(data,data+size);
        if(auto_compact_&&uint64_t(size)<=arena_->capacity()-arena_->used_bytes()&&
           arena_->stats().largest_free_extent<uint64_t(size)){
            (void)compact();
        }
        auto block=std::make_shared<Block>();
        block->arena=arena_;
        block->pool=weak_from_this();
        block->key=key;
        block->extent=arena_->allocate(copy);
        auto& bucket=index_[key];
        bucket.push_back(block);
        try{
            by_token_.emplace(block->extent.token,block);
        }catch(...){
            bucket.pop_back();
            if(bucket.empty())index_.erase(key);
            throw;
        }
        // Mark registered only after arena allocation and both index insertions
        // succeed so an allocation failure never decrements unique_blocks_.
        block->registered=true;
        ++unique_blocks_;
        return block;
    }

    // Compact the backing StorageArena and update every relocated live Block's
    // Extent::offset in O(|R|) time. Strong exception safety: if arena_->compact()
    // throws before commit, both the arena and all live Blocks remain untouched;
    // the post-commit relocation loop performs no allocations and never throws.
    StorageArena::CompactionResult compact(){
        auto res=arena_->compact();
        for(const auto& rel:res.relocations){
            auto it=by_token_.find(rel.token);
            if(it!=by_token_.end()){
                if(auto b=it->second.lock()){
                    b->extent.offset=rel.new_offset;
                }
            }
        }
        if(res.moved_chunks){
            ++compactions_;
            compacted_chunks_+=res.moved_chunks;
            compacted_bytes_+=res.moved_bytes;
        }
        return res;
    }

    // Proactive threshold compaction: compacts only when external fragmentation
    // ratio 1 - L_max / (C - U) strictly exceeds max_fragmentation_ratio.
    StorageArena::CompactionResult compact_if_fragmented(double max_fragmentation_ratio){
        if(arena_->stats().external_fragmentation_ratio()>max_fragmentation_ratio)
            return compact();
        return {};
    }

    void set_auto_compact(bool enabled) noexcept{auto_compact_=enabled;}
    bool auto_compact() const noexcept{return auto_compact_;}
    StorageArena::FragmentationStats arena_stats() const noexcept{return arena_->stats();}
    uint64_t compactions() const noexcept{return compactions_;}
    uint64_t compacted_chunks() const noexcept{return compacted_chunks_;}
    uint64_t compacted_bytes() const noexcept{return compacted_bytes_;}
    uint64_t unique_blocks() const noexcept{return unique_blocks_;}
    uint64_t arena_used_bytes() const noexcept{return arena_->used_bytes();}
};
}
