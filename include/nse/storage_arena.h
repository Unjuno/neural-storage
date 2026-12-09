#pragma once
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
private:
    struct Chunk { uint64_t length,token; }; // token zero means free
    std::vector<uint8_t> bytes_;
    // Chunks partition the whole backing vector in increasing offset order.
    // Keeping allocated nodes means valid release never needs an allocation.
    std::map<uint64_t,Chunk> chunks_;
    uint64_t used_=0;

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
    explicit StorageArena(uint64_t capacity){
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
        auto found=chunks_.begin();
        while(found!=chunks_.end()&&(found->second.token||found->second.length<n))++found;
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
    uint64_t used_bytes() const noexcept{return used_;}
    uint64_t capacity() const noexcept{return bytes_.size();}
};
}
