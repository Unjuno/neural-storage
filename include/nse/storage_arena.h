#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace nse {
// Fixed backing bytes for the single-thread CPU storage simulator. Allocator
// metadata is host control-plane memory, not part of the byte-capacity budget.
// A token names one allocation lifetime; it is not an authentication secret.
class StorageArena {
public:
    struct Extent { uint64_t token,offset,length; };
    static_assert(sizeof(Extent)==24,"arena extent ABI");

    enum class AllocationPolicy : uint8_t { FirstFit = 0, BestFit = 1 };

    struct FragmentationStats {
        uint64_t capacity_bytes = 0;
        uint64_t used_bytes = 0;
        uint64_t free_bytes = 0;
        uint64_t largest_free_extent = 0;
        uint64_t free_chunk_count = 0;
        uint64_t live_chunk_count = 0;
        double external_fragmentation_ratio() const noexcept {
            if(!free_bytes) return 0.0;
            return 1.0 - double(largest_free_extent) / double(free_bytes);
        }
    };

    struct Relocation {
        uint64_t token;
        uint64_t old_offset;
        uint64_t new_offset;
        uint64_t length;
    };
    static_assert(sizeof(Relocation)==32,"arena relocation ABI");

    struct CompactionResult {
        uint64_t moved_chunks = 0;
        uint64_t moved_bytes = 0;
        uint64_t reclaimed_free_chunks = 0;
        std::vector<Relocation> relocations;
    };

private:
    struct Chunk { uint64_t length,token; }; // token zero means free
    std::vector<uint8_t> bytes_;
    // Chunks partition the whole backing vector in increasing offset order.
    // Keeping allocated nodes means valid release never needs an allocation.
    std::map<uint64_t,Chunk> chunks_;
    uint64_t used_=0;
    AllocationPolicy policy_=AllocationPolicy::FirstFit;

    static uint64_t fresh_token(){
        // Unique across live arena instances in this process. Consumed tokens
        // are never reused, even if a subsequent metadata allocation fails.
        static std::atomic<uint64_t> next{1};
        uint64_t candidate=next.load(std::memory_order_relaxed);
        for(;;){
            if(candidate==UINT64_MAX)throw std::overflow_error("arena token space exhausted");
            if(next.compare_exchange_weak(candidate,candidate+1,std::memory_order_relaxed))return candidate;
        }
    }
    std::map<uint64_t,Chunk>::const_iterator checked(Extent e) const {
        const auto found=chunks_.find(e.offset);
        if(!e.token||!e.length||found==chunks_.end()||found->second.token!=e.token||
           found->second.length!=e.length)
            throw std::invalid_argument("invalid or expired arena extent");
        return found;
    }
public:
    explicit StorageArena(uint64_t capacity,AllocationPolicy policy=AllocationPolicy::FirstFit)
        :policy_(policy){
        if(capacity>SIZE_MAX||capacity>bytes_.max_size())
            throw std::overflow_error("arena capacity exceeds addressable size");
        bytes_.resize(size_t(capacity));
        if(capacity)chunks_.emplace(0,Chunk{capacity,0});
    }
    StorageArena(const StorageArena&)=delete;
    StorageArena& operator=(const StorageArena&)=delete;
    StorageArena(StorageArena&&)=delete;
    StorageArena& operator=(StorageArena&&)=delete;

    Extent allocate(const std::vector<uint8_t>& bytes){
        const uint64_t n=bytes.size();
        if(!n)throw std::invalid_argument("zero-length arena allocation");
        if(n>capacity()-used_)throw std::runtime_error("arena capacity exhausted");
        auto found=chunks_.end();
        if(policy_==AllocationPolicy::FirstFit){
            found=chunks_.begin();
            while(found!=chunks_.end()&&(found->second.token||found->second.length<n))++found;
        }else{
            for(auto it=chunks_.begin();it!=chunks_.end();++it){
                if(it->second.token||it->second.length<n)continue;
                if(found==chunks_.end()||it->second.length<found->second.length){
                    found=it;
                    if(it->second.length==n)break;
                }
            }
        }
        if(found==chunks_.end())throw std::runtime_error("arena fragmented: no contiguous extent");
        const Extent extent{fresh_token(),found->first,n};
        const uint64_t remainder=found->second.length-n;
        // This is the only operation below that can allocate/throw. The source
        // free chunk and backing bytes stay unchanged until it succeeds.
        if(remainder)chunks_.emplace(extent.offset+n,Chunk{remainder,0});
        found->second={n,extent.token};
        std::memcpy(bytes_.data()+size_t(extent.offset),bytes.data(),size_t(n));
        used_+=n;
        return extent;
    }
    const uint8_t* data(Extent e) const {
        (void)checked(e);
        return bytes_.data()+size_t(e.offset);
    }
    std::vector<uint8_t> read(Extent e) const {
        const auto* begin=data(e);
        return std::vector<uint8_t>(begin,begin+size_t(e.length));
    }
    // For a valid extent this uses no allocation and does not throw. Invalid
    // handles fail before mutation. RAII owners must retain the exact extent.
    void release(Extent e){
        (void)checked(e);
        auto current=chunks_.find(e.offset);
        current->second.token=0;
        if(current!=chunks_.begin()){
            auto previous=std::prev(current);
            if(!previous->second.token){
                previous->second.length+=current->second.length;
                chunks_.erase(current);current=previous;
            }
        }
        const auto next=std::next(current);
        if(next!=chunks_.end()&&!next->second.token){
            current->second.length+=next->second.length;chunks_.erase(next);
        }
        used_-=e.length;
    }
    FragmentationStats stats() const noexcept {
        FragmentationStats out{};
        out.capacity_bytes=bytes_.size();
        out.used_bytes=used_;
        out.free_bytes=bytes_.size()-used_;
        for(const auto& entry:chunks_){
            if(entry.second.token){
                ++out.live_chunk_count;
            }else{
                ++out.free_chunk_count;
                if(entry.second.length>out.largest_free_extent)
                    out.largest_free_extent=entry.second.length;
            }
        }
        return out;
    }
    // Slide all live extents toward offset 0 in increasing offset order so all
    // free space coalesces into one contiguous tail chunk [used_, capacity_).
    // Strong exception safety: metadata is built before any byte is moved.
    // Callers MUST update their Extent::offset using the returned relocations;
    // unmoved extents keep their original offset and pointer stability.
    CompactionResult compact(){
        CompactionResult result{};
        if(chunks_.empty()||!used_||used_==bytes_.size())return result;
        uint64_t before_free_chunks=0;
        uint64_t next_offset=0;
        bool needs_move=false;
        for(const auto& entry:chunks_){
            if(!entry.second.token){++before_free_chunks;continue;}
            if(entry.first!=next_offset)needs_move=true;
            next_offset+=entry.second.length;
        }
        if(!needs_move)return result;

        std::map<uint64_t,Chunk> compacted;
        std::vector<Relocation> relocations;
        next_offset=0;
        for(const auto& entry:chunks_){
            if(!entry.second.token)continue;
            const uint64_t old_offset=entry.first;
            const uint64_t len=entry.second.length;
            const uint64_t tok=entry.second.token;
            compacted.emplace(next_offset,Chunk{len,tok});
            if(old_offset!=next_offset){
                relocations.push_back(Relocation{tok,old_offset,next_offset,len});
                ++result.moved_chunks;
                result.moved_bytes+=len;
            }
            next_offset+=len;
        }
        const uint64_t tail_free=uint64_t(bytes_.size())-next_offset;
        uint64_t after_free_chunks=0;
        if(tail_free){
            compacted.emplace(next_offset,Chunk{tail_free,0});
            after_free_chunks=1;
        }
        result.reclaimed_free_chunks=before_free_chunks>after_free_chunks
            ?(before_free_chunks-after_free_chunks):0;

        // No-throw commit phase: new_offset < old_offset in increasing order
        // ensures destination ranges never overwrite unmoved live chunks.
        for(const auto& rel:relocations){
            std::memmove(bytes_.data()+size_t(rel.new_offset),
                         bytes_.data()+size_t(rel.old_offset),
                         size_t(rel.length));
        }
        chunks_.swap(compacted);
        result.relocations=std::move(relocations);
        return result;
    }
    AllocationPolicy policy() const noexcept{return policy_;}
    uint64_t used_bytes() const noexcept{return used_;}
    uint64_t capacity() const noexcept{return bytes_.size();}
};
}
