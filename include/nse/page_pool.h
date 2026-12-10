#pragma once
#include "storage_arena.h"
#include "codec.h"
#include <cstring>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

namespace nse {
// Content-addressed, reference-counted immutable compressed page store backed
// by a fixed StorageArena. Enables O(K_dirty) page-granular Copy-on-Write and
// cross-version/cross-object compressed page deduplication.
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
            if(extent.token&&arena)arena->release(extent);
            if(registered){
                if(auto p=pool.lock())p->on_block_destroy(key);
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
    std::map<Key,std::vector<std::weak_ptr<const Block>>> index_;
    uint64_t unique_blocks_=0;
    BlockPtr empty_block_;

    static uint64_t fnv1a_64(const uint8_t* data,size_t n) noexcept{
        uint64_t h=UINT64_C(14695981039346656037);
        for(size_t i=0;i<n;++i){h^=data[i];h*=UINT64_C(1099511628211);}
        return h;
    }
    static Key make_key(const uint8_t* data,uint32_t n) noexcept{
        if(!n)return {0,0,0};
        return {n,crc32(data,n),fnv1a_64(data,n)};
    }
    void on_block_destroy(const Key& key) noexcept{
        if(!key.size)return;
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
    explicit PagePool(std::shared_ptr<StorageArena> arena)
        :arena_(std::move(arena)),empty_block_(std::make_shared<Block>()){}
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
        std::vector<uint8_t> copy(data,data+size);
        auto block=std::make_shared<Block>();
        block->arena=arena_;
        block->pool=weak_from_this();
        block->key=key;
        block->extent=arena_->allocate(copy);
        index_[key].push_back(block);
        // Mark registered only after both arena allocation and index insertion
        // succeed so an allocation failure never decrements unique_blocks_.
        block->registered=true;
        ++unique_blocks_;
        return block;
    }
    uint64_t unique_blocks() const noexcept{return unique_blocks_;}
    uint64_t arena_used_bytes() const noexcept{return arena_->used_bytes();}
};
}
