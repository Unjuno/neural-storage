#include "nse/storage.h"
#include "nse/storage_arena.h"
#include "nse/storage_image.h"
#include "nse/page_pool.h"
#include "nse/journal.h"
#include "nse/train.h"
#include <atomic>
#include <cmath>
#include <fstream>
#include <cstring>
#include <list>
#include <map>
#include <set>
#include <unordered_map>

namespace nse { namespace storage_detail {
struct Version {
    std::shared_ptr<StorageArena> arena;
    StorageArena::Extent extent{};
    // Used when enable_page_cow_dedup is true: each page's compressed payload
    // is stored as a content-addressed, reference-counted immutable block.
    std::vector<PagePool::BlockPtr> page_blocks;
    bool paged_mode=false;
    PackedMatrix metadata; // payload is kept only in the arena image or page_blocks
    uint64_t payload_offset=0,payload_bytes=0,stored_image_bytes=0,number=0;
    uint32_t rows=0,cols=0;
    ~Version(){if(extent.token)arena->release(extent);}
    PackedView view() const {
        if(paged_mode)throw std::logic_error("contiguous view unavailable in paged CoW mode");
        const auto* base=arena->data(extent);
        return {payload_bytes?base+payload_offset:nullptr,metadata.pages.data(),metadata.models.data(),
                metadata.types.data(),payload_bytes,metadata.logical_bytes,metadata.pages.size(),
                uint32_t(metadata.models.size())};
    }
    bool page_access(uint64_t page,TileAccess& out) const {
        if(page>=metadata.pages.size())return false;
        const auto& desc=metadata.pages[size_t(page)];
        const uint64_t address=page*kPageSize;
        const uint32_t length=uint32_t(std::min<uint64_t>(kPageSize,metadata.logical_bytes-address));
        const uint8_t* payload_ptr=nullptr;
        if(desc.size){
            if(paged_mode){
                if(page>=page_blocks.size()||!page_blocks[size_t(page)]||
                   page_blocks[size_t(page)]->size()!=desc.size)return false;
                payload_ptr=page_blocks[size_t(page)]->data();
            }else{
                payload_ptr=arena->data(extent)+payload_offset+desc.offset;
            }
        }
        const bool is_neural=desc.selector!=0;
        if(is_neural&&desc.selector>metadata.models.size())return false;
        out={payload_ptr,is_neural?&metadata.models[desc.selector-1]:nullptr,
             {desc.size,is_neural?kNeural:kRaw,desc.crc},address,length,
             is_neural?metadata.types[desc.selector-1]:uint8_t(0)};
        return true;
    }
    PackedMatrix packed() const {
        PackedMatrix out=metadata;
        if(!paged_mode){
            const auto v=view();
            if(payload_bytes)out.payload.assign(v.payload,v.payload+payload_bytes);
            return out;
        }
        out.payload.reserve(size_t(payload_bytes));
        for(size_t i=0;i<out.pages.size();++i){
            out.pages[i].offset=out.payload.size();
            const uint32_t sz=out.pages[i].size;
            if(sz){
                const uint8_t* p=page_blocks[i]->data();
                out.payload.insert(out.payload.end(),p,p+sz);
            }
        }
        return out;
    }
    std::vector<uint8_t> image_bytes() const {
        if(!paged_mode)return arena->read(extent);
        return encode_packed_image(packed(),rows,cols);
    }
    uint64_t stored_bytes() const noexcept{
        return paged_mode?stored_image_bytes:extent.length;
    }
    uint64_t arena_offset() const noexcept{
        if(!paged_mode)return extent.offset;
        for(const auto& b:page_blocks)if(b&&b->extent.token)return b->extent.offset;
        return 0;
    }
};
struct Access { uint64_t epoch=1;uint32_t rights=0; };
struct Slot {
    uint32_t generation=0,owner=0;
    bool live=false,retired=false;
    std::map<uint32_t,Access> access;
    std::shared_ptr<const Version> current;
    StorageStats stats{};
};
struct State { std::vector<Slot> slots;uint64_t next_content=1; };
bool same_structured_options(const StructuredDispatchOptions& a,const StructuredDispatchOptions& b) noexcept {
    return a.max_working_bytes==b.max_working_bytes &&
           a.batch_cols==b.batch_cols &&
           a.max_rank==b.max_rank &&
           a.allow_lowrank==b.allow_lowrank &&
           a.allow_sparse==b.allow_sparse &&
           a.allow_byte_plane==b.allow_byte_plane &&
           a.allow_direct==b.allow_direct &&
           a.allow_dictionary==b.allow_dictionary;
}
bool same_legacy_options(const DispatchOptions& a,const DispatchOptions& b) noexcept {
    return a.max_working_bytes==b.max_working_bytes &&
           a.batch_cols==b.batch_cols &&
           a.allow_page_fused==b.allow_page_fused &&
           a.page_fused_min_rho_permille==b.page_fused_min_rho_permille;
}
struct CacheEntry {
    uint64_t handle=0;
    bool structured=false;
    std::weak_ptr<const Version> version;
    DispatchOptions legacy_options{};
    StructuredDispatchOptions structured_options{};
    std::shared_ptr<const PreparedDispatch> legacy_plan;
    std::shared_ptr<StructuredDispatch> structured_plan;
    uint64_t charge_bytes=0;
};
struct Control {
    using CacheList=std::list<CacheEntry>;
    using CacheIter=CacheList::iterator;
    StorageOptions options;
    std::shared_ptr<StorageArena> arena;
    std::shared_ptr<PagePool> page_pool;
    std::unique_ptr<SnapshotJournal> journal;
    State state;
    uint64_t session=0;
    bool alive=true,poisoned=false;
    CacheList plan_cache; // MRU at front, LRU at back
    std::unordered_map<uint64_t,std::vector<CacheIter>> cache_by_handle;
    uint64_t plan_cache_bytes=0;
    uint64_t incremental_patches=0;
    uint64_t incremental_fallbacks=0;
    CacheIter erase_cache_iter(CacheIter it) noexcept {
        plan_cache_bytes-=it->charge_bytes;
        auto map_it=cache_by_handle.find(it->handle);
        if(map_it!=cache_by_handle.end()){
            auto& vec=map_it->second;
            for(size_t i=0;i<vec.size();++i){
                if(vec[i]==it){
                    vec[i]=vec.back();
                    vec.pop_back();
                    break;
                }
            }
            if(vec.empty())cache_by_handle.erase(map_it);
        }
        return plan_cache.erase(it);
    }
    void prune_expired_cache() noexcept {
        for(auto it=plan_cache.begin();it!=plan_cache.end();){
            if(it->version.expired()){
                it=erase_cache_iter(it);
            }else{
                ++it;
            }
        }
    }
    void clear_cache() noexcept {plan_cache.clear();cache_by_handle.clear();plan_cache_bytes=0;}
    void invalidate_handle(uint64_t h) noexcept {
        if(!options.selective_cache_invalidation){clear_cache();return;}
        auto map_it=cache_by_handle.find(h);
        if(map_it==cache_by_handle.end())return;
        for(CacheIter it:map_it->second){
            plan_cache_bytes-=it->charge_bytes;
            plan_cache.erase(it);
        }
        cache_by_handle.erase(map_it);
    }
    bool has_patchable_cached_plan(uint64_t h,const std::shared_ptr<const Version>& old_v) const noexcept {
        auto map_it=cache_by_handle.find(h);
        if(map_it==cache_by_handle.end())return false;
        for(CacheIter it:map_it->second){
            if(it->structured&&it->version.lock()==old_v&&it->structured_plan&&
               it->structured_plan->can_patch_plan()){
                return true;
            }
        }
        return false;
    }
    void update_cache_after_write(uint64_t h,const std::shared_ptr<const Version>& old_v,
                                  const std::shared_ptr<const Version>& new_v,
                                  const std::vector<PatchEntry>& diffs,bool diff_eligible){
        if(!options.selective_cache_invalidation){clear_cache();return;}
        prune_expired_cache();
        auto map_it=cache_by_handle.find(h);
        if(map_it==cache_by_handle.end())return;
        if(!options.incremental_plan_patching||!diff_eligible||
           !old_v||!new_v||old_v->rows!=new_v->rows||old_v->cols!=new_v->cols){
            for(CacheIter it:map_it->second){
                if(it->structured&&options.incremental_plan_patching)++incremental_fallbacks;
            }
            invalidate_handle(h);
            return;
        }
        std::vector<CacheIter> iters=map_it->second;
        for(CacheIter it:iters){
            if(!it->structured||it->version.lock()!=old_v||!it->structured_plan||
               !it->structured_plan->can_patch_plan()){
                if(it->structured)++incremental_fallbacks;
                (void)erase_cache_iter(it);
                continue;
            }
            std::shared_ptr<StructuredDispatch> target_plan=it->structured_plan;
            const bool need_clone=(target_plan.use_count()>1);
            if(need_clone){
                target_plan=std::make_shared<StructuredDispatch>(it->structured_plan->clone());
            }
            const uint32_t k_hint=it->structured_options.batch_cols?it->structured_options.batch_cols:1u;
            bool ok=false;
            try{
                ok=target_plan->try_patch_entries(diffs,k_hint);
            }catch(...){
                ok=false;
            }
            if(!ok){
                ++incremental_fallbacks;
                (void)erase_cache_iter(it);
                continue;
            }
            const uint64_t new_charge=target_plan->working_bytes();
            if(!options.max_prepared_cache_bytes||new_charge>options.max_prepared_cache_bytes){
                ++incremental_fallbacks;
                (void)erase_cache_iter(it);
                continue;
            }
            plan_cache_bytes=plan_cache_bytes-it->charge_bytes+new_charge;
            it->version=new_v;
            it->structured_plan=std::move(target_plan);
            it->charge_bytes=new_charge;
            plan_cache.splice(plan_cache.begin(),plan_cache,it);
            ++incremental_patches;
        }
        while(!plan_cache.empty()&&plan_cache_bytes>options.max_prepared_cache_bytes){
            (void)erase_cache_iter(std::prev(plan_cache.end()));
        }
    }
    std::shared_ptr<const PreparedDispatch> lookup_legacy(
        uint64_t h,const std::shared_ptr<const Version>& v,const DispatchOptions& opt) noexcept {
        prune_expired_cache();
        auto map_it=cache_by_handle.find(h);
        if(map_it==cache_by_handle.end())return nullptr;
        for(CacheIter it:map_it->second){
            if(!it->structured&&it->version.lock()==v&&same_legacy_options(it->legacy_options,opt)){
                plan_cache.splice(plan_cache.begin(),plan_cache,it);
                return it->legacy_plan;
            }
        }
        return nullptr;
    }
    std::shared_ptr<const StructuredDispatch> lookup_structured(
        uint64_t h,const std::shared_ptr<const Version>& v,
        const StructuredDispatchOptions& opt,uint32_t k_cols){
        prune_expired_cache();
        auto map_it=cache_by_handle.find(h);
        if(map_it==cache_by_handle.end())return nullptr;
        for(CacheIter it:map_it->second){
            if(it->structured&&it->version.lock()==v&&
               same_structured_options(it->structured_options,opt)&&
               it->structured_plan->runtime_working_bytes(k_cols)<=opt.max_working_bytes){
                plan_cache.splice(plan_cache.begin(),plan_cache,it);
                return it->structured_plan;
            }
        }
        return nullptr;
    }
    void admit_cache_entry(CacheEntry entry){
        if(!options.max_prepared_cache_bytes||entry.charge_bytes>options.max_prepared_cache_bytes)return;
        prune_expired_cache();
        // Remove any duplicate key already present for this handle
        const auto target_v=entry.version.lock();
        auto map_it=cache_by_handle.find(entry.handle);
        if(map_it!=cache_by_handle.end()){
            auto& vec=map_it->second;
            for(size_t i=0;i<vec.size();){
                CacheIter it=vec[i];
                const bool dup=(it->structured==entry.structured)&&(it->version.lock()==target_v)&&
                    (entry.structured?same_structured_options(it->structured_options,entry.structured_options)
                                     :same_legacy_options(it->legacy_options,entry.legacy_options));
                if(dup){
                    plan_cache_bytes-=it->charge_bytes;
                    plan_cache.erase(it);
                    vec[i]=vec.back();
                    vec.pop_back();
                }else{
                    ++i;
                }
            }
            if(vec.empty())cache_by_handle.erase(map_it);
        }
        while(!plan_cache.empty()&&entry.charge_bytes>options.max_prepared_cache_bytes-plan_cache_bytes){
            (void)erase_cache_iter(std::prev(plan_cache.end()));
        }
        const uint64_t h=entry.handle;
        const uint64_t charge=entry.charge_bytes;
        plan_cache.push_front(std::move(entry));
        CacheIter inserted=plan_cache.begin();
        try{
            cache_by_handle[h].push_back(inserted);
        }catch(...){
            plan_cache.erase(inserted);
            throw;
        }
        plan_cache_bytes+=charge;
    }
};
struct Job {
    std::weak_ptr<Control> control;
    std::shared_ptr<const Version> version;
    StorageCapability cap{};
    uint32_t caller=0;
    bool structured=false;
    uint32_t k_cols=1;
    DispatchOptions options;
    StructuredDispatchOptions structured_options{};
    std::vector<uint8_t> input;
    std::shared_ptr<const PreparedDispatch> prepared;
    std::shared_ptr<const StructuredDispatch> structured_prepared;
    std::vector<int64_t> staged,result;
    StructuredGemmStats staged_stats{},stats{};
    JobStatus status=JobStatus::Queued;
    ComputeRoute route=ComputeRoute::Dense;
    StructuredRoute structured_route=StructuredRoute::Dense;
    uint64_t working_bytes=0,partials_bytes_saved=0;
    bool has_route=false,reused=false,single_pass_eligible=false;
    std::string error;
    void release() noexcept {
        version.reset();prepared.reset();structured_prepared.reset();
        std::vector<uint8_t>().swap(input);std::vector<int64_t>().swap(staged);
    }
};
uint64_t fresh_session(){
    static std::atomic<uint64_t> next{1};
    uint64_t n=next.load(std::memory_order_relaxed);
    for(;;){
        if(n==UINT64_MAX)throw std::overflow_error("storage session space exhausted");
        if(next.compare_exchange_weak(n,n+1,std::memory_order_relaxed))return n;
    }
}
Control& healthy(const std::shared_ptr<Control>& c){
    if(!c||!c->alive||c->poisoned)throw std::runtime_error("storage closed or requires journal recovery");
    return *c;
}
uint64_t handle(size_t index,const Slot& slot){return (uint64_t(slot.generation)<<32)|uint32_t(index);}
const Slot& resolve(const Control& c,uint64_t h){
    const auto index=uint32_t(h),generation=uint32_t(h>>32);
    if(!generation||index>=c.state.slots.size())throw std::invalid_argument("invalid object handle");
    const auto& slot=c.state.slots[index];
    if(!slot.live||slot.generation!=generation)throw std::invalid_argument("expired object handle");
    return slot;
}
StorageCapability issue(const Control& c,uint64_t h,uint32_t asid){
    const auto& s=resolve(c,h);const auto found=s.access.find(asid);
    if(found==s.access.end()||!found->second.rights)throw std::invalid_argument("ASID has no object access");
    return {c.session,h,s.current->number,found->second.epoch,asid,found->second.rights};
}
const Slot& authorize(Control& c,const StorageCapability& cap,uint32_t caller,uint32_t required,bool pinned=false){
    if(cap.session!=c.session||cap.asid!=caller)throw std::invalid_argument("foreign session or caller ASID");
    const auto& s=resolve(c,cap.handle);const auto found=s.access.find(caller);
    if(found==s.access.end()||found->second.epoch!=cap.access_epoch||!cap.rights||
       (cap.rights&~found->second.rights)||(cap.rights&required)!=required||
       (!pinned&&cap.content_version!=s.current->number))
        throw std::invalid_argument("stale content or revoked object rights");
    return s;
}

struct Writer {
    std::vector<uint8_t> bytes;
    void put(uint64_t value,unsigned n){for(unsigned i=0;i<n;++i)bytes.push_back(uint8_t(value>>(8*i)));}
    void add(const std::vector<uint8_t>& v){bytes.insert(bytes.end(),v.begin(),v.end());}
};
struct Reader {
    const std::vector<uint8_t>& bytes;size_t at=0;
    void need(uint64_t n) const {if(n>bytes.size()-at)throw std::invalid_argument("truncated storage snapshot");}
    uint64_t get(unsigned n){need(n);uint64_t v=0;for(unsigned i=0;i<n;++i)v|=uint64_t(bytes[at++])<<(8*i);return v;}
    std::vector<uint8_t> take(uint64_t n){need(n);std::vector<uint8_t> out(bytes.begin()+at,bytes.begin()+at+size_t(n));at+=size_t(n);return out;}
};
constexpr uint64_t state_magic=UINT64_C(0x32304d495345534e); // NSESIM02, little endian
std::vector<uint8_t> serialize(const State& state){
    // Omit ONLY the trailing never-allocated slots. A dead slot with a
    // nonzero generation, including a permanently retired slot, must survive
    // recovery. The existing reader already expands a shorter slot prefix.
    size_t count=state.slots.size();
    while(count&&!state.slots[count-1].generation)--count;
    Writer w;w.put(state_magic,8);w.put(1,4);w.put(count,4);w.put(state.next_content,8);
    for(size_t index=0;index<count;++index){
        const auto& s=state.slots[index];
        w.put(s.generation,4);w.put(s.live,4);w.put(s.retired,4);w.put(s.live?s.owner:0,4);
        w.put(s.live?s.current->number:0,8);w.put(s.access.size(),4);w.put(0,4);
        const auto image=s.live?s.current->image_bytes():std::vector<uint8_t>{};
        w.put(image.size(),8);
        for(const auto& a:s.access){w.put(a.first,4);w.put(a.second.rights,4);w.put(a.second.epoch,8);}
        w.add(image);
    }
    w.put(storage_image_detail::crc(w.bytes.data(),w.bytes.size()),4);return w.bytes;
}
std::shared_ptr<const Version> make_version_paged(Control& c,const PackedMatrix& packed,
                                                  uint32_t rows,uint32_t cols,uint64_t number){
    const auto plan=plan_upload(packed,rows,cols);
    storage_image_detail::verify_pages(packed,rows,cols);
    auto v=std::make_shared<Version>();
    v->arena=c.arena;v->paged_mode=true;v->number=number;
    v->rows=rows;v->cols=cols;v->payload_bytes=plan.payload_bytes;
    v->stored_image_bytes=storage_image_detail::image_size(
        plan.page_count,uint32_t(packed.models.size()),plan.payload_bytes);
    v->metadata.logical_bytes=packed.logical_bytes;
    v->metadata.models=packed.models;v->metadata.types=packed.types;
    v->metadata.pages=packed.pages;
    v->page_blocks.reserve(packed.pages.size());
    for(const auto& p:packed.pages){
        const uint8_t* ptr=p.size?(packed.payload.data()+p.offset):nullptr;
        v->page_blocks.push_back(c.page_pool->intern(ptr,p.size));
    }
    for(size_t mi=0;mi<packed.models.size()&&mi<packed.types.size();++mi)
        if(packed.types[mi]==kBlockLzModel)c.page_pool->register_blsh_model(packed.models[mi]);
    return v;
}
std::shared_ptr<const Version> make_version(Control& c,const std::vector<uint8_t>& bytes,uint64_t number){
    auto image=decode_packed_image(bytes,c.options.max_logical_bytes);
    if(c.options.enable_page_cow_dedup){
        auto v=std::make_shared<Version>();
        v->arena=c.arena;v->paged_mode=true;v->number=number;
        v->rows=image.rows;v->cols=image.cols;
        v->payload_bytes=image.packed.payload.size();
        v->stored_image_bytes=bytes.size();
        v->page_blocks.reserve(image.packed.pages.size());
        for(const auto& p:image.packed.pages){
            const uint8_t* ptr=p.size?(image.packed.payload.data()+p.offset):nullptr;
            v->page_blocks.push_back(c.page_pool->intern(ptr,p.size));
        }
        for(size_t mi=0;mi<image.packed.models.size()&&mi<image.packed.types.size();++mi)
            if(image.packed.types[mi]==kBlockLzModel)c.page_pool->register_blsh_model(image.packed.models[mi]);
        std::vector<uint8_t>().swap(image.packed.payload);
        v->metadata=std::move(image.packed);
        return v;
    }
    auto v=std::make_shared<Version>();v->arena=c.arena;v->number=number;
    v->rows=image.rows;v->cols=image.cols;v->payload_offset=image.payload_offset;
    v->payload_bytes=image.packed.payload.size();v->stored_image_bytes=bytes.size();
    std::vector<uint8_t>().swap(image.packed.payload);v->metadata=std::move(image.packed);
    v->extent=c.arena->allocate(bytes);return v;
}
State deserialize(Control& c,const std::vector<uint8_t>& bytes){
    if(bytes.size()<28||storage_image_detail::get(bytes.data()+bytes.size()-4,4)!=
       storage_image_detail::crc(bytes.data(),bytes.size()-4))throw std::invalid_argument("storage snapshot CRC rejected");
    Reader r{bytes};
    if(r.get(8)!=state_magic||r.get(4)!=1)throw std::invalid_argument("unsupported storage snapshot");
    const auto count=r.get(4);State out;out.next_content=r.get(8);
    if(!out.next_content||count>c.options.max_objects)throw std::invalid_argument("storage snapshot limits rejected");
    r.need(count*40+4);out.slots.resize(c.options.max_objects);std::set<uint64_t> versions;
    for(size_t i=0;i<count;++i){
        auto& s=out.slots[i];s.generation=uint32_t(r.get(4));
        const auto live=r.get(4),retired=r.get(4);s.live=live;s.retired=retired;s.owner=uint32_t(r.get(4));
        const auto version=r.get(8),grants=r.get(4),reserved=r.get(4),length=r.get(8);
        if(live>1||retired>1||reserved||grants>c.options.max_grants||length>c.options.arena_bytes||
           (s.retired&&s.generation!=UINT32_MAX)||(!s.live&&(version||grants||length||s.owner))||
           (!s.live&&(s.retired!=(s.generation==UINT32_MAX)))||
           (s.live&&(!s.generation||s.retired||!version||version>=out.next_content||!length)))
            throw std::invalid_argument("invalid storage slot");
        uint32_t previous=0;
        for(uint64_t j=0;j<grants;++j){
            const auto asid=uint32_t(r.get(4)),rights=uint32_t(r.get(4));const auto epoch=r.get(8);
            if(!epoch||(rights&~uint32_t(AllRights))||(j&&asid<=previous)||
               (asid!=s.owner&&(rights&Manage)))throw std::invalid_argument("invalid storage access record");
            previous=asid;s.access.emplace(asid,Access{epoch,rights});
        }
        if(s.live){
            const auto owner=s.access.find(s.owner);
            if(owner==s.access.end()||owner->second.rights!=AllRights||!versions.insert(version).second)
                throw std::invalid_argument("invalid owner or content version");
            s.current=make_version(c,r.take(length),version);
        }
    }
    if(r.at!=bytes.size()-4)throw std::invalid_argument("storage snapshot trailing bytes");
    return out;
}
void commit_state_only(Control& c,State&& next){
    if(c.journal){
        const auto bytes=serialize(next);
        try{c.journal->append(bytes);}catch(...){if(c.journal->poisoned())c.poisoned=true;throw;}
    }
    c.state=std::move(next); // no allocation or fallible operation after fsync
}
void commit(Control& c,State&& next,uint64_t affected_handle){
    commit_state_only(c,std::move(next));
    // Selective per-handle invalidation on successful mutation (or full flush if disabled).
    // In-flight jobs own their admitted plan and version independently.
    c.invalidate_handle(affected_handle);
}
uint32_t version_content_crc32(const Version& v){
    std::vector<uint8_t> digest;
    digest.reserve(20+v.metadata.pages.size()*4);
    abi_detail::put_u32(digest,v.rows);
    abi_detail::put_u32(digest,v.cols);
    abi_detail::put_u64(digest,v.metadata.logical_bytes);
    abi_detail::put_u32(digest,uint32_t(v.metadata.pages.size()));
    for(const auto& pg:v.metadata.pages)abi_detail::put_u32(digest,pg.crc);
    return crc32(digest.data(),digest.size());
}
constexpr uint64_t kPlanCacheMagic=UINT64_C(0x3130434c5045534e); // NSEPLC01, little-endian
constexpr uint32_t kPlanCacheVersion=1;
constexpr size_t kPlanCacheHeaderBytes=32;
constexpr size_t kPlanEntryHeaderBytes=56;
uint8_t encode_opt_flags(const StructuredDispatchOptions& opt) noexcept {
    uint8_t f=0;
    if(opt.allow_lowrank)f|=1u<<0;
    if(opt.allow_sparse)f|=1u<<1;
    if(opt.allow_byte_plane)f|=1u<<2;
    if(opt.allow_direct)f|=1u<<3;
    if(opt.allow_dictionary)f|=1u<<4;
    return f;
}
void decode_opt_flags(uint8_t f,StructuredDispatchOptions& opt) noexcept {
    opt.allow_lowrank=(f&(1u<<0))!=0;
    opt.allow_sparse=(f&(1u<<1))!=0;
    opt.allow_byte_plane=(f&(1u<<2))!=0;
    opt.allow_direct=(f&(1u<<3))!=0;
    opt.allow_dictionary=(f&(1u<<4))!=0;
}
uint64_t version_number(State& state){
    if(state.next_content==UINT64_MAX)throw std::overflow_error("content version space exhausted");
    return state.next_content++;
}
std::vector<uint8_t> read_version(const Version& version,uint64_t offset,uint64_t length){
    if(offset>version.metadata.logical_bytes||length>version.metadata.logical_bytes-offset||length>SIZE_MAX)
        throw std::invalid_argument("object read range rejected");
    std::vector<uint8_t> out(size_t(length),0);uint8_t tile[kPageSize];uint64_t copied=0;
    while(copied<length){
        const uint64_t address=offset+copied;TileAccess a{};
        if(!version.page_access(address/kPageSize,a)||!decode_tile_fast_cpu(a,tile))
            throw std::runtime_error("stored page failed CRC");
        const uint64_t begin=address-a.address,n=std::min<uint64_t>(a.length-begin,length-copied);
        std::copy_n(tile+begin,size_t(n),out.data()+copied);copied+=n;
    }
    return out;
}
bool same_model(const Model& a,const Model& b){
    return std::memcmp(&a,&b,sizeof(Model))==0;
}
// Exact bounded hybrid multi-codec selector:
// Evaluates Raw, leading-page Coordinate, interior-sampled Coordinate (when >=2
// pages), and leading-page Integer Neural Entropy (rANS). Selects the exact
// subset S minimizing 401*|S| + sum_p min(raw_p, min_{m in S} coded_size(p,m)).
// Guaranteed never larger than Raw or single-coordinate v0.2 on any input.
inline uint64_t codec_page_cost(uint32_t coded_size,uint32_t raw_size,bool is_direct_coded,uint32_t bonus_permille){
    return uint64_t(coded_size)*1000ull+(is_direct_coded?0ull:uint64_t(bonus_permille)*raw_size);
}
inline uint32_t effective_bonus_permille(const Control& c,const Slot& s) noexcept {
    uint32_t bonus=c.options.direct_compute_bonus_permille;
    if(c.options.adaptive_compute_col_threshold&&
       s.stats.compute_cols>=c.options.adaptive_compute_col_threshold&&
       c.options.adaptive_compute_bonus_permille>bonus){
        bonus=c.options.adaptive_compute_bonus_permille;
    }
    return bonus;
}
uint64_t packed_pareto_cost(const PackedMatrix& pm,uint32_t bonus_permille){
    uint64_t cost=uint64_t(pm.models.size())*401ull*1000ull;
    for(uint64_t p=0;p<pm.pages.size();++p){
        const uint64_t at=p*kPageSize;
        const auto n=uint32_t(std::min<uint64_t>(kPageSize,pm.logical_bytes-at));
        const auto& desc=pm.pages[size_t(p)];
        const bool is_direct=desc.selector>0&&desc.selector<=pm.types.size()&&
                             pm.types[desc.selector-1]==kCoordinateModel&&desc.size<n;
        cost+=codec_page_cost(desc.size,n,is_direct,bonus_permille);
    }
    return cost;
}
PackedMatrix encode_bytes(const std::vector<uint8_t>& bytes,uint32_t rows,uint32_t cols,
                          bool enable_entropy=false,uint32_t bonus_permille=0,
                          const PagePool* page_pool=nullptr,uint32_t blsh_reuse_tolerance_permille=0){
    if(!rows||!cols||uint64_t(rows)*cols!=bytes.size())throw std::invalid_argument("object byte shape mismatch");
    PackedMatrix raw;raw.logical_bytes=bytes.size();raw.payload=bytes;
    const uint64_t page_count=bytes.size()/kPageSize+(bytes.size()%kPageSize!=0);
    raw.pages.reserve(size_t(page_count));
    for(uint64_t at=0;at<bytes.size();at+=kPageSize){
        const auto n=uint32_t(std::min<uint64_t>(kPageSize,bytes.size()-at));
        raw.pages.push_back({at,n,0,crc32(bytes.data()+at,n),0});
    }
    if(bytes.size()<=401)return raw;
    struct Candidate { Model model; uint8_t type; };
    std::vector<Candidate> candidates;
    // 1) Leading-page coordinate model (matches v0.2 baseline candidate).
    {
        CoordinateTrainer trainer;
        trainer.add(0,bytes.data(),uint32_t(std::min<uint64_t>(kPageSize,bytes.size())));
        candidates.push_back({trainer.fit(),kCoordinateModel});
    }
    // 2) Interior-sampled coordinate model for mixed objects whose page 0 is
    // unstructured (e.g., header/random page followed by structured pages).
    if(page_count>=2){
        CoordinateTrainer trainer;
        const uint64_t limit=std::min<uint64_t>(page_count,4);
        for(uint64_t p=1;p<limit;++p){
            const uint64_t at=p*kPageSize;
            const auto n=uint32_t(std::min<uint64_t>(kPageSize,bytes.size()-at));
            trainer.add(at,bytes.data()+at,n);
        }
        const Model sampled=trainer.fit();
        if(!same_model(sampled,candidates[0].model))
            candidates.push_back({sampled,kCoordinateModel});
    }
    // 3) Page-local Transform + fast LZ77 block codec (zero training cost,
    // handles text, docs, OS metadata, FP16/BF16/INT8 tensors).
    {
        Model blsh{};
        if(page_count>=2){
            SharedHuffTrainStats stats{};
            blsh=train_block_lz_shared_model_with_stats(bytes.data(),bytes.size(),&stats);
            if(page_pool&&blsh_reuse_tolerance_permille>0&&stats.valid_mask)
                blsh=page_pool->match_blsh_model(blsh,stats,blsh_reuse_tolerance_permille);
        }
        candidates.push_back({blsh,kBlockLzModel});
    }
    // 4) Optional integer neural entropy (rANS) model trained on up to 4 leading pages.
    if(enable_entropy){
        Model entropy{};
        const uint64_t limit=std::min<uint64_t>(page_count,4);
        for(uint64_t p=0;p<limit;++p){
            const uint64_t at=p*kPageSize;
            const auto n=uint32_t(std::min<uint64_t>(kPageSize,bytes.size()-at));
            train_page(entropy,bytes.data()+at,n);
        }
        candidates.push_back({entropy,kEntropyModel});
    }
    const size_t M=candidates.size(); // at most 4
    std::vector<std::array<uint32_t,5>> sizes(static_cast<size_t>(page_count));
    for(uint64_t p=0;p<page_count;++p){
        const uint64_t at=p*kPageSize;
        const auto n=uint32_t(std::min<uint64_t>(kPageSize,bytes.size()-at));
        sizes[size_t(p)][0]=n;
        for(size_t m=0;m<M;++m){
            if(candidates[m].type==kCoordinateModel)
                sizes[size_t(p)][m+1]=score_coordinate(candidates[m].model,at,bytes.data()+at,n);
            else if(candidates[m].type==kBlockLzModel)
                sizes[size_t(p)][m+1]=score_block_lz(bytes.data()+at,n,&candidates[m].model);
            else
                sizes[size_t(p)][m+1]=score_page(candidates[m].model,bytes.data()+at,n);
        }
    }
    uint64_t best_cost=uint64_t(bytes.size())*(1000ull+bonus_permille);
    uint32_t best_mask=0,best_models=0;
    for(uint32_t mask=1;mask<(1u<<M);++mask){
        uint32_t kcount=0;
        for(size_t m=0;m<M;++m)if(mask&(1u<<m))++kcount;
        uint64_t cost=uint64_t(kcount)*401ull*1000ull;
        for(uint64_t p=0;p<page_count;++p){
            const uint32_t raw_n=sizes[size_t(p)][0];
            uint64_t best_p=codec_page_cost(raw_n,raw_n,false,bonus_permille);
            for(size_t m=0;m<M;++m){
                if(!(mask&(1u<<m)))continue;
                const uint32_t s_pm=sizes[size_t(p)][m+1];
                const bool is_direct=(candidates[m].type==kCoordinateModel)&&(s_pm<raw_n);
                const uint64_t c_pm=codec_page_cost(s_pm,raw_n,is_direct,bonus_permille);
                if(c_pm<best_p)best_p=c_pm;
            }
            cost+=best_p;
        }
        if(cost<best_cost||(cost==best_cost&&kcount<best_models)){
            best_cost=cost;best_mask=mask;best_models=kcount;
        }
    }
    if(!best_mask)return raw;
    PackedMatrix chosen;chosen.logical_bytes=bytes.size();
    chosen.pages.reserve(size_t(page_count));
    for(size_t m=0;m<M;++m)if(best_mask&(1u<<m)){
        chosen.models.push_back(candidates[m].model);
        chosen.types.push_back(candidates[m].type);
    }
    uint8_t coded[kPageSize],best_buf[kPageSize];
    for(uint64_t p=0;p<page_count;++p){
        const uint64_t at=p*kPageSize;
        const auto n=uint32_t(std::min<uint64_t>(kPageSize,bytes.size()-at));
        const uint8_t* src=bytes.data()+at;
        PageMeta best_meta{n,kRaw,raw.pages[size_t(p)].crc};
        uint64_t best_p_cost=codec_page_cost(n,n,false,bonus_permille);
        uint32_t best_sel=0;
        for(size_t m=0;m<chosen.models.size();++m){
            const auto meta=chosen.types[m]==kCoordinateModel
                ?encode_coordinate(chosen.models[m],at,src,n,coded)
                :(chosen.types[m]==kBlockLzModel
                    ?encode_block_lz(src,n,coded,&chosen.models[m])
                    :encode_page(chosen.models[m],src,n,coded));
            const bool is_direct=(chosen.types[m]==kCoordinateModel)&&(meta.mode==kNeural);
            const uint64_t c_pm=codec_page_cost(meta.size,n,is_direct,bonus_permille);
            if(c_pm<best_p_cost){
                best_p_cost=c_pm;best_meta=meta;best_sel=uint32_t(m)+1;
                if(meta.size)std::copy_n(coded,meta.size,best_buf);
            }
        }
        chosen.pages.push_back({chosen.payload.size(),best_meta.size,best_sel,best_meta.crc,0});
        if(best_sel){
            if(best_meta.size)chosen.payload.insert(chosen.payload.end(),best_buf,best_buf+best_meta.size);
        }else{
            chosen.payload.insert(chosen.payload.end(),src,src+n);
        }
    }
    return chosen;
}
StorageCapability replace(Control& c,const StorageCapability& cap,uint32_t caller,const PackedMatrix& packed){
    const auto& current=authorize(c,cap,caller,Write);
    State next=c.state;const auto id=version_number(next);
    if(c.options.enable_page_cow_dedup){
        next.slots[uint32_t(cap.handle)].current=
            make_version_paged(c,packed,current.current->rows,current.current->cols,id);
    }else{
        auto image=encode_packed_image(packed,current.current->rows,current.current->cols);
        next.slots[uint32_t(cap.handle)].current=make_version(c,image,id);
    }
    commit(c,std::move(next),cap.handle);return issue(c,cap.handle,caller);
}
} // storage_detail

using namespace storage_detail;
StorageService::StorageService(StorageOptions options,const std::filesystem::path& path){
    if(!options.arena_bytes||options.arena_bytes>1024ull*1024*1024||!options.max_logical_bytes||
       options.max_logical_bytes>1024ull*1024*1024||!options.max_objects||options.max_objects>4096||
       !options.max_grants||options.max_grants>256||options.direct_compute_bonus_permille>1000||
       options.adaptive_compute_bonus_permille>1000||options.blsh_reuse_tolerance_permille>1000)throw std::invalid_argument("unsupported storage simulation limits");
    auto c=std::make_shared<Control>();c->options=options;c->session=fresh_session();
    c->arena=std::make_shared<StorageArena>(options.arena_bytes);
    if(options.enable_page_cow_dedup)c->page_pool=std::make_shared<PagePool>(c->arena);
    c->state.slots.resize(options.max_objects);
    if(!path.empty()){
        const uint64_t metadata=64+uint64_t(options.max_objects)*(40+uint64_t(options.max_grants)*16);
        c->journal=std::make_unique<SnapshotJournal>(path,checked_byte_add(options.arena_bytes,metadata));
        if(c->journal->sequence())c->state=deserialize(*c,c->journal->recover());
    }
    control_=std::move(c);
}
StorageService::~StorageService(){if(control_)control_->alive=false;}
StorageService::StorageService(StorageService&& other) noexcept:control_(std::move(other.control_)){}
StorageService& StorageService::operator=(StorageService&& other) noexcept{
    if(this!=&other){if(control_)control_->alive=false;control_=std::move(other.control_);}return *this;
}
StorageCapability StorageService::create(const PackedMatrix& packed,uint32_t rows,uint32_t cols,uint32_t owner){
    auto& c=healthy(control_);
    if(uint64_t(rows)*cols>c.options.max_logical_bytes)throw std::invalid_argument("object exceeds logical limit");
    size_t index=0;for(;index<c.state.slots.size();++index)if(!c.state.slots[index].live&&!c.state.slots[index].retired)break;
    if(index==c.state.slots.size())throw std::runtime_error("object table full");
    State next=c.state;auto& s=next.slots[index];
    if(s.generation==UINT32_MAX)throw std::overflow_error("object generation exhausted");
    ++s.generation;s.live=true;s.owner=owner;s.access={{owner,{1,AllRights}}};s.stats={};
    const auto version=version_number(next);
    if(c.options.enable_page_cow_dedup)
        s.current=make_version_paged(c,packed,rows,cols,version);
    else
        s.current=make_version(c,encode_packed_image(packed,rows,cols),version);
    const auto h=handle(index,s);commit(c,std::move(next),h);return issue(c,h,owner);
}
StorageCapability StorageService::create_bytes(const std::vector<uint8_t>& bytes,uint32_t rows,uint32_t cols,uint32_t owner){
    auto& c=healthy(control_);
    if(bytes.size()>c.options.max_logical_bytes)throw std::invalid_argument("object exceeds logical limit");
    return create(encode_bytes(bytes,rows,cols,c.options.enable_entropy_codec,c.options.direct_compute_bonus_permille,
                               c.page_pool.get(),c.options.blsh_reuse_tolerance_permille),rows,cols,owner);
}
StorageCapability StorageService::capability(uint64_t h,uint32_t caller) const{return issue(healthy(control_),h,caller);}
std::vector<StorageCapability> StorageService::list(uint32_t caller) const{
    const auto& c=healthy(control_);std::vector<StorageCapability> out;
    for(size_t i=0;i<c.state.slots.size();++i){const auto& s=c.state.slots[i];const auto a=s.access.find(caller);
        if(s.live&&a!=s.access.end()&&a->second.rights)out.push_back(issue(c,handle(i,s),caller));}
    return out;
}
StorageInfo StorageService::info(const StorageCapability& cap,uint32_t caller) const{
    auto& c=healthy(control_);const auto& s=authorize(c,cap,caller,0);const auto& v=*s.current;
    return {cap.handle,v.number,v.metadata.logical_bytes,v.stored_bytes(),v.arena_offset(),v.rows,v.cols,s.owner,0};
}
StorageStats StorageService::object_stats(const StorageCapability& cap,uint32_t caller) const{
    auto& c=healthy(control_);return authorize(c,cap,caller,0).stats;
}
std::vector<uint8_t> StorageService::read(const StorageCapability& cap,uint32_t caller,uint64_t offset,uint64_t length) const{
    auto& c=healthy(control_);const auto& s=authorize(c,cap,caller,Read);
    auto out=read_version(*s.current,offset,length);
    ++c.state.slots[uint32_t(cap.handle)].stats.read_ops;
    return out;
}
StorageCapability StorageService::patch_region(const StorageCapability& cap,uint32_t caller,uint64_t offset,const uint8_t* data,size_t len){
    auto& c=healthy(control_);
    const auto& slot=authorize(c,cap,caller,Write);
    const auto old_version_ptr=slot.current;
    const auto& version=*old_version_ptr;
    const uint32_t eff_bonus=effective_bonus_permille(c,slot);
    const uint64_t logical=version.metadata.logical_bytes;
    if(len&&!data)throw std::invalid_argument("null patch buffer");
    if(offset>logical||len>logical-offset)throw std::invalid_argument("object write range rejected");
    if(!len)return issue(c,cap.handle,caller);
    const uint64_t stop=offset+len;
    const uint64_t page_count=version.metadata.pages.size();
    const uint32_t model_count=uint32_t(version.metadata.models.size());
    uint8_t plain[kPageSize],coded[kPageSize],best[kPageSize];

    if(c.options.enable_page_cow_dedup){
        // O(K_dirty) page-granular Copy-on-Write: clean pages are shared by
        // refcount without arena allocation, byte copy, or redundant re-decode.
        State next=c.state;const auto id=version_number(next);
        auto v=std::make_shared<Version>();
        v->arena=c.arena;v->paged_mode=true;v->number=id;
        v->rows=version.rows;v->cols=version.cols;
        v->metadata.logical_bytes=logical;
        v->metadata.models=version.metadata.models;
        v->metadata.types=version.metadata.types;
        v->metadata.pages.reserve(size_t(page_count));
        v->page_blocks.reserve(size_t(page_count));
        uint64_t payload_bytes=0;
        for(uint64_t page=0;page<page_count;++page){
            const uint64_t addr=page*kPageSize;
            const uint32_t plen=uint32_t(std::min<uint64_t>(kPageSize,logical-addr));
            if(addr<stop&&offset<addr+plen){
                TileAccess a{};
                if(!version.page_access(page,a)||!decode_tile_fast_cpu(a,plain))
                    throw std::runtime_error("stored page failed CRC");
                const auto lo=std::max(offset,a.address),hi=std::min(stop,a.address+a.length);
                std::copy_n(data+lo-offset,size_t(hi-lo),plain+lo-a.address);
                PageMeta chosen{a.length,kRaw,crc32(plain,a.length)};uint32_t selector=0;
                uint64_t best_p_cost=codec_page_cost(a.length,a.length,false,eff_bonus);
                std::copy_n(plain,a.length,best);
                for(uint32_t model=0;model<model_count;++model){
                    const auto candidate=version.metadata.types[model]==kCoordinateModel?
                        encode_coordinate(version.metadata.models[model],a.address,plain,a.length,coded):
                        (version.metadata.types[model]==kBlockLzModel?
                            encode_block_lz(plain,a.length,coded,&version.metadata.models[model]):
                            encode_page(version.metadata.models[model],plain,a.length,coded));
                    const bool is_direct=(version.metadata.types[model]==kCoordinateModel)&&(candidate.mode==kNeural);
                    const uint64_t c_pm=codec_page_cost(candidate.size,a.length,is_direct,eff_bonus);
                    if(c_pm<best_p_cost){best_p_cost=c_pm;chosen=candidate;selector=model+1;std::copy_n(coded,chosen.size,best);}
                }
                v->metadata.pages.push_back({payload_bytes,chosen.size,selector,chosen.crc,0});
                v->page_blocks.push_back(c.page_pool->intern(chosen.size?best:nullptr,chosen.size));
                payload_bytes+=chosen.size;
            }else{
                const auto& old=version.metadata.pages[size_t(page)];
                v->metadata.pages.push_back({payload_bytes,old.size,old.selector,old.crc,0});
                v->page_blocks.push_back(version.page_blocks[size_t(page)]);
                payload_bytes+=old.size;
            }
        }
        v->payload_bytes=payload_bytes;
        v->stored_image_bytes=storage_image_detail::image_size(page_count,model_count,payload_bytes);
        next.slots[uint32_t(cap.handle)].current=std::move(v);
        ++next.slots[uint32_t(cap.handle)].stats.write_ops;
        commit(c,std::move(next),cap.handle);return issue(c,cap.handle,caller);
    }

    const auto view=version.view();
    const bool want_patch=c.options.selective_cache_invalidation&&
                          c.options.incremental_plan_patching&&
                          c.options.incremental_patch_max_fraction>0.0&&
                          c.has_patchable_cached_plan(cap.handle,old_version_ptr);
    uint64_t max_diffs=0;
    if(want_patch){
        const double raw_lim=std::floor(double(view.logical_bytes)*c.options.incremental_patch_max_fraction);
        max_diffs=(raw_lim>=1.0)?uint64_t(raw_lim):1ull;
    }
    bool diff_eligible=want_patch;
    std::vector<PatchEntry> diffs;
    if(diff_eligible)diffs.reserve(size_t(std::min<uint64_t>(len,max_diffs)));

    PackedMatrix updated=version.metadata;updated.pages.clear();
    const uint32_t cols=version.cols;
    for(uint64_t page=0;page<view.page_count;++page){
        TileAccess a{};if(!access_tile(view,page,a))throw std::logic_error("stored descriptor invalid");
        if(a.address<stop&&offset<a.address+a.length){
            if(!decode_tile_fast_cpu(a,plain))throw std::runtime_error("stored page failed CRC");
            const auto lo=std::max(offset,a.address),hi=std::min(stop,a.address+a.length);
            const size_t seg_len=size_t(hi-lo);
            const uint8_t* src_seg=data+(lo-offset);
            uint8_t* dst_seg=plain+(lo-a.address);
            if(diff_eligible){
                for(size_t k=0;k<seg_len;++k){
                    if(dst_seg[k]!=src_seg[k]){
                        if(diffs.size()>=max_diffs){
                            diff_eligible=false;
                            diffs.clear();
                            break;
                        }
                        const uint64_t addr=lo+k;
                        diffs.push_back({uint32_t(addr/cols),uint32_t(addr%cols),dst_seg[k],src_seg[k]});
                    }
                }
            }
            std::copy_n(src_seg,seg_len,dst_seg);
            PageMeta chosen{a.length,kRaw,crc32(plain,a.length)};uint32_t selector=0;
            uint64_t best_p_cost=codec_page_cost(a.length,a.length,false,eff_bonus);
            std::copy_n(plain,a.length,best);
            for(uint32_t model=0;model<view.model_count;++model){
                const auto candidate=view.types[model]==kCoordinateModel?
                    encode_coordinate(view.models[model],a.address,plain,a.length,coded):
                    (view.types[model]==kBlockLzModel?
                        encode_block_lz(plain,a.length,coded,&view.models[model]):
                        encode_page(view.models[model],plain,a.length,coded));
                const bool is_direct=(view.types[model]==kCoordinateModel)&&(candidate.mode==kNeural);
                const uint64_t c_pm=codec_page_cost(candidate.size,a.length,is_direct,eff_bonus);
                if(c_pm<best_p_cost){best_p_cost=c_pm;chosen=candidate;selector=model+1;std::copy_n(coded,chosen.size,best);}
            }
            updated.pages.push_back({updated.payload.size(),chosen.size,selector,chosen.crc,0});
            if(chosen.size)updated.payload.insert(updated.payload.end(),best,best+chosen.size);
        }else{
            const auto& old=version.metadata.pages[size_t(page)];
            updated.pages.push_back({updated.payload.size(),old.size,old.selector,old.crc,0});
            if(old.size)updated.payload.insert(updated.payload.end(),a.payload,a.payload+old.size);
        }
    }
    State next=c.state;const auto id=version_number(next);
    auto image=encode_packed_image(updated,version.rows,version.cols);
    auto new_version_ptr=make_version(c,image,id);
    next.slots[uint32_t(cap.handle)].current=new_version_ptr;
    ++next.slots[uint32_t(cap.handle)].stats.write_ops;
    commit_state_only(c,std::move(next));
    c.update_cache_after_write(cap.handle,old_version_ptr,new_version_ptr,diffs,diff_eligible);
    return issue(c,cap.handle,caller);
}
StorageCapability StorageService::write(const StorageCapability& cap,uint32_t caller,uint64_t offset,const std::vector<uint8_t>& bytes){
    return patch_region(cap,caller,offset,bytes.data(),bytes.size());
}
StorageCapability StorageService::optimize(const StorageCapability& cap,uint32_t caller){
    auto& c=healthy(control_);const auto& slot=authorize(c,cap,caller,Write);const auto& v=*slot.current;
    const uint32_t eff_bonus=effective_bonus_permille(c,slot);
    const auto bytes=read_version(v,0,v.metadata.logical_bytes);
    const auto packed=encode_bytes(bytes,v.rows,v.cols,c.options.enable_entropy_codec,eff_bonus,
                                   c.page_pool.get(),c.options.blsh_reuse_tolerance_permille);
    if(eff_bonus==0){
        const auto old=plan_matvec(v.rows,v.cols,v.payload_bytes,uint32_t(v.metadata.models.size()));
        if(plan_upload(packed,v.rows,v.cols).packed_bytes>=old.packed_bytes)return issue(c,cap.handle,caller);
    }else{
        if(packed_pareto_cost(packed,eff_bonus)>=packed_pareto_cost(v.metadata,eff_bonus))
            return issue(c,cap.handle,caller);
    }
    return replace(c,cap,caller,packed);
}
StorageCapability StorageService::grant(const StorageCapability& cap,uint32_t caller,uint32_t target,uint32_t rights){
    auto& c=healthy(control_);const auto& old=authorize(c,cap,caller,Manage);
    if(!rights||(rights&~uint32_t(Read|Write|Compute))||target==old.owner)throw std::invalid_argument("invalid grant rights or owner target");
    State next=c.state;auto& s=next.slots[uint32_t(cap.handle)];auto found=s.access.find(target);
    if(found==s.access.end()){
        if(s.access.size()>=c.options.max_grants)throw std::runtime_error("object access table full");
        found=s.access.emplace(target,Access{}).first;
    }else{
        if(found->second.epoch==UINT64_MAX)throw std::overflow_error("access epoch exhausted");
        ++found->second.epoch;
    }
    found->second.rights=rights;commit(c,std::move(next),cap.handle);return issue(c,cap.handle,target);
}
void StorageService::revoke(const StorageCapability& cap,uint32_t caller,uint32_t target){
    auto& c=healthy(control_);const auto& old=authorize(c,cap,caller,Manage);
    if(target==old.owner)throw std::invalid_argument("owner access cannot be revoked");
    const auto found=old.access.find(target);if(found==old.access.end())return;
    if(found->second.epoch==UINT64_MAX)throw std::overflow_error("access epoch exhausted");
    State next=c.state;auto& access=next.slots[uint32_t(cap.handle)].access.at(target);++access.epoch;access.rights=0;
    commit(c,std::move(next),cap.handle);
}
void StorageService::erase(const StorageCapability& cap,uint32_t caller){
    auto& c=healthy(control_);(void)authorize(c,cap,caller,Manage);
    State next=c.state;auto& slot=next.slots[uint32_t(cap.handle)];
    slot.live=false;slot.owner=0;slot.current.reset();slot.access.clear();slot.stats={};slot.retired=slot.generation==UINT32_MAX;
    commit(c,std::move(next),cap.handle);
}
std::shared_ptr<ComputeJob> StorageService::submit(const StorageCapability& cap,uint32_t caller,const std::vector<uint8_t>& x,DispatchOptions options){
    return submit_gemm(cap,caller,x,1,options);
}
std::shared_ptr<ComputeJob> StorageService::submit_gemm(const StorageCapability& cap,uint32_t caller,
                                                        const std::vector<uint8_t>& x,uint32_t batch_cols,
                                                        DispatchOptions options){
    auto& c=healthy(control_);const auto& v=authorize(c,cap,caller,Compute).current;
    if(!batch_cols||x.size()!=uint64_t(v->cols)*batch_cols)throw std::invalid_argument("compute input shape mismatch");
    options.batch_cols=batch_cols;
    if(c.options.enable_page_fused_compute)options.allow_page_fused=true;
    if(c.options.page_fused_min_rho_permille&&!options.page_fused_min_rho_permille)
        options.page_fused_min_rho_permille=c.options.page_fused_min_rho_permille;
    auto& st=c.state.slots[uint32_t(cap.handle)].stats;
    ++st.compute_jobs;st.compute_cols+=batch_cols;
    auto job=std::make_shared<Job>();job->control=control_;job->version=v;job->cap=cap;
    job->caller=caller;job->k_cols=batch_cols;job->input=x;job->options=options;
    return std::shared_ptr<ComputeJob>(new ComputeJob(std::move(job)));
}
std::shared_ptr<ComputeJob> StorageService::submit_gemm(
    const StorageCapability& cap,uint32_t caller,const std::vector<uint8_t>& x,
    uint32_t k_cols,StructuredDispatchOptions options){
    auto& c=healthy(control_);const auto& v=authorize(c,cap,caller,Compute).current;
    if(!k_cols||!options.batch_cols)throw std::invalid_argument("structured GEMM batch_cols must be positive");
    const uint64_t expected_input=struct_detail::checked_mul64(v->cols,k_cols);
    if(x.size()!=expected_input)throw std::invalid_argument("structured GEMM input shape mismatch");
    if(options.batch_cols<k_cols)options.batch_cols=k_cols;
    auto& st=c.state.slots[uint32_t(cap.handle)].stats;
    ++st.compute_jobs;st.compute_cols+=k_cols;
    auto job=std::make_shared<Job>();
    job->control=control_;job->version=v;job->cap=cap;job->caller=caller;
    job->structured=true;job->k_cols=k_cols;job->structured_options=options;job->input=x;
    return std::shared_ptr<ComputeJob>(new ComputeJob(std::move(job)));
}
std::shared_ptr<ComputeJob> StorageService::submit_gemm(
    const StorageCapability& cap,uint32_t caller,const std::vector<uint8_t>& x,uint32_t k_cols){
    const auto& opt=healthy(control_).options;
    const bool use_legacy=opt.enable_page_cow_dedup||
                          opt.enable_page_fused_compute||
                          opt.direct_compute_bonus_permille!=0||
                          opt.adaptive_compute_col_threshold!=0||
                          opt.page_fused_min_rho_permille!=0;
    if(use_legacy)return submit_gemm(cap,caller,x,k_cols,DispatchOptions{});
    return submit_gemm(cap,caller,x,k_cols,StructuredDispatchOptions{});
}
uint64_t StorageService::arena_used_bytes() const{return healthy(control_).arena->used_bytes();}
uint64_t StorageService::current_object_bytes() const{
    uint64_t bytes=0;for(const auto& slot:healthy(control_).state.slots)if(slot.live)bytes+=slot.current->stored_bytes();return bytes;
}
uint64_t StorageService::dedup_saved_bytes() const{
    const auto& c=healthy(control_);
    if(!c.options.enable_page_cow_dedup)return 0;
    uint64_t referenced=0,unique_bytes=0;
    std::set<const PagePool::Block*> seen;
    for(const auto& slot:c.state.slots){
        if(!slot.live)continue;
        for(const auto& b:slot.current->page_blocks){
            if(!b||!b->size())continue;
            referenced+=b->size();
            if(seen.insert(b.get()).second)unique_bytes+=b->size();
        }
    }
    return referenced>unique_bytes?referenced-unique_bytes:0;
}
uint64_t StorageService::unique_page_blocks() const{
    const auto& c=healthy(control_);
    return c.page_pool?c.page_pool->unique_blocks():0;
}
uint64_t StorageService::prepared_cache_charge() const{
    auto& c=healthy(control_);
    c.prune_expired_cache();
    return c.plan_cache_bytes;
}
uint64_t StorageService::prepared_cache_bytes() const{
    return prepared_cache_charge();
}
size_t StorageService::prepared_cache_entries() const{
    auto& c=healthy(control_);
    c.prune_expired_cache();
    return c.plan_cache.size();
}
uint64_t StorageService::incremental_plan_patches() const{
    return healthy(control_).incremental_patches;
}
uint64_t StorageService::incremental_plan_fallbacks() const{
    return healthy(control_).incremental_fallbacks;
}
std::vector<uint8_t> StorageService::serialize_plan_cache() const{
    auto& c=healthy(control_);
    c.prune_expired_cache();
    std::vector<uint8_t> payload;
    uint32_t count=0;
    // Serialize in LRU -> MRU order so sequential admission on load restores MRU order.
    for(auto rit=c.plan_cache.rbegin();rit!=c.plan_cache.rend();++rit){
        const auto& e=*rit;
        if(!e.structured||!e.structured_plan||!e.structured_plan->can_serialize_plan())continue;
        auto v=e.version.lock();
        if(!v)continue;
        // Only persist plans belonging to currently live handles at their current version.
        const auto idx=uint32_t(e.handle),gen=uint32_t(e.handle>>32);
        if(!gen||idx>=c.state.slots.size())continue;
        const auto& slot=c.state.slots[idx];
        if(!slot.live||slot.generation!=gen||slot.current!=v)continue;

        const std::vector<uint8_t> blob=e.structured_plan->serialize_plan();
        if(blob.size()>UINT32_MAX)continue;
        const uint32_t raw_crc=version_content_crc32(*v);
        const uint32_t blob_crc=crc32(blob.data(),blob.size());

        abi_detail::put_u64(payload,e.handle);
        abi_detail::put_u64(payload,v->number);
        abi_detail::put_u32(payload,raw_crc);
        abi_detail::put_u32(payload,v->rows);
        abi_detail::put_u32(payload,v->cols);
        payload.push_back(uint8_t(e.structured_plan->route()));
        payload.push_back(encode_opt_flags(e.structured_options));
        abi_detail::put_u16(payload,0);
        abi_detail::put_u32(payload,e.structured_options.batch_cols);
        abi_detail::put_u32(payload,e.structured_options.max_rank);
        abi_detail::put_u64(payload,e.structured_options.max_working_bytes);
        abi_detail::put_u32(payload,uint32_t(blob.size()));
        abi_detail::put_u32(payload,blob_crc);
        payload.insert(payload.end(),blob.begin(),blob.end());
        ++count;
    }

    std::vector<uint8_t> out;
    out.reserve(kPlanCacheHeaderBytes+payload.size());
    abi_detail::put_u64(out,kPlanCacheMagic);
    abi_detail::put_u32(out,kPlanCacheVersion);
    abi_detail::put_u32(out,count);
    abi_detail::put_u64(out,uint64_t(payload.size()));
    abi_detail::put_u32(out,crc32(payload.data(),payload.size()));
    const uint32_t hcrc=crc32(out.data(),out.size());
    abi_detail::put_u32(out,hcrc);
    out.insert(out.end(),payload.begin(),payload.end());
    return out;
}
size_t StorageService::save_plan_cache(const std::filesystem::path& path) const{
    const auto bytes=serialize_plan_cache();
    const uint32_t count=abi_detail::get_u32(bytes.data()+12);
    auto tmp=path;
    tmp+=".tmp";
    {
        std::ofstream ofs(tmp,std::ios::binary|std::ios::trunc);
        if(!ofs)throw std::runtime_error("failed to open plan sidecar for writing");
        ofs.write(reinterpret_cast<const char*>(bytes.data()),std::streamsize(bytes.size()));
        ofs.flush();
        if(!ofs.good())throw std::runtime_error("failed to write plan sidecar");
    }
    std::filesystem::rename(tmp,path);
    return count;
}
PlanCacheLoadStats StorageService::load_plan_cache_bytes(const std::vector<uint8_t>& bytes){
    auto& c=healthy(control_);
    PlanCacheLoadStats stats{};
    if(bytes.size()<kPlanCacheHeaderBytes)return stats;
    const uint64_t magic=abi_detail::get_u64(bytes.data());
    const uint32_t ver=abi_detail::get_u32(bytes.data()+8);
    const uint32_t count=abi_detail::get_u32(bytes.data()+12);
    const uint64_t payload_bytes=abi_detail::get_u64(bytes.data()+16);
    const uint32_t payload_crc=abi_detail::get_u32(bytes.data()+24);
    const uint32_t header_crc=abi_detail::get_u32(bytes.data()+28);
    if(magic!=kPlanCacheMagic||ver!=kPlanCacheVersion)return stats;
    if(header_crc!=crc32(bytes.data(),28))return stats;
    if(payload_bytes!=bytes.size()-kPlanCacheHeaderBytes)return stats;
    if(payload_crc!=crc32(bytes.data()+kPlanCacheHeaderBytes,size_t(payload_bytes)))return stats;
    stats.header_valid=true;

    size_t pos=kPlanCacheHeaderBytes;
    const size_t end=bytes.size();
    for(uint32_t i=0;i<count;++i){
        if(end-pos<kPlanEntryHeaderBytes){
            ++stats.skipped_corrupt;
            break;
        }
        const uint8_t* p=bytes.data()+pos;
        const uint64_t h=abi_detail::get_u64(p+0);
        const uint64_t cver=abi_detail::get_u64(p+8);
        const uint32_t raw_crc=abi_detail::get_u32(p+16);
        const uint32_t rows=abi_detail::get_u32(p+20);
        const uint32_t cols=abi_detail::get_u32(p+24);
        const uint8_t route_u8=p[28];
        const uint8_t opt_flags=p[29];
        const uint16_t reserved=abi_detail::get_u16(p+30);
        StructuredDispatchOptions opt{};
        decode_opt_flags(opt_flags,opt);
        opt.batch_cols=abi_detail::get_u32(p+32);
        opt.max_rank=abi_detail::get_u32(p+36);
        opt.max_working_bytes=abi_detail::get_u64(p+40);
        const uint32_t blob_bytes=abi_detail::get_u32(p+48);
        const uint32_t blob_crc=abi_detail::get_u32(p+52);
        pos+=kPlanEntryHeaderBytes;
        if(reserved!=0||(opt_flags&~0x1fu)!=0||blob_bytes>end-pos){
            ++stats.skipped_corrupt;
            break;
        }
        const uint8_t* blob_ptr=bytes.data()+pos;
        pos+=blob_bytes;
        if(blob_crc!=crc32(blob_ptr,blob_bytes)){
            ++stats.skipped_corrupt;
            continue;
        }
        if(route_u8<uint8_t(StructuredRoute::SparseCSR)||route_u8>uint8_t(StructuredRoute::Dense)){
            ++stats.skipped_corrupt;
            continue;
        }
        // Validate live handle, exact content_version, dimensions, and raw_crc32
        const auto idx=uint32_t(h),gen=uint32_t(h>>32);
        if(!gen||idx>=c.state.slots.size()){
            ++stats.skipped_stale;
            continue;
        }
        const auto& slot=c.state.slots[idx];
        if(!slot.live||slot.generation!=gen||!slot.current||
           slot.current->number!=cver||slot.current->rows!=rows||slot.current->cols!=cols||
           version_content_crc32(*slot.current)!=raw_crc){
            ++stats.skipped_stale;
            continue;
        }
        std::shared_ptr<StructuredDispatch> plan;
        try{
            plan=std::make_shared<StructuredDispatch>(StructuredDispatch::deserialize_plan(
                StructuredRoute(route_u8),rows,cols,opt,blob_ptr,blob_bytes));
        }catch(...){
            ++stats.skipped_corrupt;
            continue;
        }
        const uint64_t charge=plan->working_bytes();
        if(!c.options.max_prepared_cache_bytes||charge>c.options.max_prepared_cache_bytes){
            ++stats.skipped_budget;
            continue;
        }
        CacheEntry entry{};
        entry.handle=h;
        entry.structured=true;
        entry.version=slot.current;
        entry.structured_options=opt;
        entry.structured_plan=std::move(plan);
        entry.charge_bytes=charge;
        c.admit_cache_entry(std::move(entry));
        ++stats.loaded;
    }
    return stats;
}
PlanCacheLoadStats StorageService::load_plan_cache(const std::filesystem::path& path){
    (void)healthy(control_);
    std::ifstream ifs(path,std::ios::binary|std::ios::ate);
    if(!ifs)return PlanCacheLoadStats{};
    const auto sz=ifs.tellg();
    if(sz<=0)return PlanCacheLoadStats{};
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    ifs.seekg(0,std::ios::beg);
    if(!ifs.read(reinterpret_cast<char*>(bytes.data()),sz))return PlanCacheLoadStats{};
    return load_plan_cache_bytes(bytes);
}
uint64_t StorageService::journal_sequence() const{const auto& c=healthy(control_);return c.journal?c.journal->sequence():0;}
bool StorageService::repaired_tail() const{const auto& c=healthy(control_);return c.journal&&c.journal->repaired_tail();}
StorageOptions StorageService::options() const{return healthy(control_).options;}
std::vector<uint8_t> StorageService::serialize_state() const{return serialize(healthy(control_).state);}
void StorageService::detach_journal(){healthy(control_).journal.reset();}
void StorageService::attach_journal(const std::filesystem::path& path){
    auto& c=healthy(control_);
    if(path.empty())return;
    const uint64_t metadata=64+uint64_t(c.options.max_objects)*(40+uint64_t(c.options.max_grants)*16);
    c.journal=std::make_unique<SnapshotJournal>(path,checked_byte_add(c.options.arena_bytes,metadata));
}
void StorageService::recover_from_journal(const std::filesystem::path& path, uint64_t expected_sequence){
    auto& c=healthy(control_);
    const uint64_t metadata=64+uint64_t(c.options.max_objects)*(40+uint64_t(c.options.max_grants)*16);
    auto j=std::make_unique<SnapshotJournal>(path,checked_byte_add(c.options.arena_bytes,metadata));
    if(expected_sequence!=UINT64_MAX && j->sequence()!=expected_sequence){
        throw std::runtime_error("StorageService: recovered journal sequence mismatch");
    }
    const bool reuse_arena=(c.arena->used_bytes()==0 && c.state.next_content==1);
    Control staging{};
    staging.options=c.options;
    staging.arena=reuse_arena ? c.arena : std::make_shared<StorageArena>(c.options.arena_bytes);
    State next_state;
    next_state.slots.resize(c.options.max_objects);
    if(j->sequence()){
        next_state=deserialize(staging,j->recover());
    }
    c.clear_cache();
    c.arena=std::move(staging.arena);
    c.state=std::move(next_state);
    c.journal=std::move(j);
    c.session=fresh_session();
}

ComputeJob::ComputeJob(std::shared_ptr<Job> job):job_(std::move(job)){}
JobStatus ComputeJob::status() const noexcept{return job_->status;}
bool ComputeJob::terminal() const noexcept{return status()==JobStatus::Completed||status()==JobStatus::Cancelled||status()==JobStatus::Failed;}
void ComputeJob::cancel() noexcept{if(!terminal()){job_->status=JobStatus::Cancelled;job_->release();}}
const std::string& ComputeJob::error() const noexcept{return job_->error;}
uint64_t ComputeJob::content_version() const noexcept{return job_->cap.content_version;}
bool ComputeJob::reused_preparation() const noexcept{return job_->reused;}
bool ComputeJob::is_structured() const noexcept{return job_->structured;}
uint32_t ComputeJob::batch_cols() const noexcept{return job_->k_cols;}
ComputeRoute ComputeJob::route() const{
    if(job_->structured)throw std::logic_error("use structured_route() for structured GEMM job");
    if(!job_->has_route)throw std::logic_error("job not prepared");
    return job_->route;
}
uint64_t ComputeJob::working_bytes() const{if(!job_->has_route)throw std::logic_error("job not prepared");return job_->working_bytes;}
bool ComputeJob::single_pass_eligible() const{if(!job_->has_route)throw std::logic_error("job not prepared");return job_->single_pass_eligible;}
uint64_t ComputeJob::partials_bytes_saved() const{if(!job_->has_route)throw std::logic_error("job not prepared");return job_->partials_bytes_saved;}
StructuredRoute ComputeJob::structured_route() const{
    if(!job_->structured)throw std::logic_error("use route() for legacy matvec job");
    if(!job_->has_route)throw std::logic_error("job not prepared");
    return job_->structured_route;
}
StructuredGemmStats ComputeJob::gemm_stats() const{
    if(!job_->structured)throw std::logic_error("gemm_stats() only available for structured GEMM job");
    if(status()!=JobStatus::Completed)throw std::logic_error("job output is not published");
    return job_->stats;
}
const std::vector<int64_t>& ComputeJob::result() const{
    if(status()!=JobStatus::Completed)throw std::logic_error("job output is not published");
    return job_->result;
}
void ComputeJob::step(){
    if(terminal())return;
    auto c=job_->control.lock();
    try{
        auto& control=healthy(c);(void)authorize(control,job_->cap,job_->caller,Compute,true);
    }catch(const std::exception& e){job_->error=e.what();cancel();return;}
    try{
        if(status()==JobStatus::Queued){
            // Authorization is checked above even on a cache hit. Reuse
            // only the same immutable version and exact selection options.
            // A queued old-version job is allowed to finish, but may not
            // install a new cache entry for a no-longer-current version.
            auto& control=healthy(c);
            if(job_->structured){
                if(auto hit=control.lookup_structured(job_->cap.handle,job_->version,job_->structured_options,job_->k_cols)){
                    job_->structured_prepared=std::move(hit);job_->reused=true;
                }else{
                    auto packed=job_->version->packed();
                    auto plan=std::make_shared<StructuredDispatch>(
                        StructuredDispatch::prepare(packed,job_->version->rows,job_->version->cols,job_->structured_options));
                    job_->structured_prepared=plan;
                    if(resolve(control,job_->cap.handle).current==job_->version){
                        CacheEntry entry{};
                        entry.handle=job_->cap.handle;
                        entry.structured=true;
                        entry.version=job_->version;
                        entry.structured_options=job_->structured_options;
                        entry.charge_bytes=plan->working_bytes();
                        entry.structured_plan=std::move(plan);
                        control.admit_cache_entry(std::move(entry));
                    }
                }
                job_->structured_route=job_->structured_prepared->route();
                job_->working_bytes=job_->structured_prepared->working_bytes();
            }else{
                if(auto hit=control.lookup_legacy(job_->cap.handle,job_->version,job_->options)){
                    job_->prepared=std::move(hit);job_->reused=true;
                }else{
                    auto packed=job_->version->packed();
                    job_->prepared=std::make_shared<const PreparedDispatch>(PreparedDispatch::prepare(
                        packed,job_->version->rows,job_->version->cols,job_->options));
                    if(resolve(control,job_->cap.handle).current==job_->version){
                        CacheEntry entry{};
                        entry.handle=job_->cap.handle;
                        entry.structured=false;
                        entry.version=job_->version;
                        entry.legacy_options=job_->options;
                        entry.legacy_plan=job_->prepared;
                        entry.charge_bytes=job_->prepared->working_bytes();
                        control.admit_cache_entry(std::move(entry));
                    }
                }
                job_->route=job_->prepared->route();
                job_->working_bytes=job_->prepared->working_bytes();
                job_->single_pass_eligible=job_->prepared->single_pass_eligible();
                job_->partials_bytes_saved=job_->prepared->partials_bytes_saved();
            }
            job_->has_route=true;job_->status=JobStatus::Prepared;
        }else if(status()==JobStatus::Prepared){
            if(job_->structured){
                StructuredGemmStats st{};
                job_->staged=job_->structured_prepared->gemm(job_->input.data(),job_->k_cols,&st);
                job_->staged_stats=st;
            }else{
                job_->staged=job_->k_cols==1
                    ?job_->prepared->matvec(job_->input)
                    :job_->prepared->gemm(job_->input,job_->k_cols);
            }
            job_->status=JobStatus::Computed;
        }else{
            job_->result=std::move(job_->staged);
            if(job_->structured)job_->stats=job_->staged_stats;
            job_->status=JobStatus::Completed;job_->release();
        }
    }catch(const std::exception& e){job_->error=e.what();job_->status=JobStatus::Failed;job_->release();}
}
size_t StorageScheduler::pending() const{
    size_t n=0;for(const auto& q:queues_)for(const auto& job:q)n+=!job->terminal();return n;
}
void StorageScheduler::submit(std::shared_ptr<ComputeJob> job,uint32_t priority){
    if(!job||job->terminal()||priority>=queues_.size())throw std::invalid_argument("invalid scheduled job");
    for(auto& q:queues_)for(auto it=q.begin();it!=q.end();){
        if((*it)->terminal())it=q.erase(it);
        else{if(it->get()==job.get())throw std::invalid_argument("job already scheduled");++it;}
    }
    if(pending()>=capacity_)throw std::runtime_error("scheduler queue full");
    queues_[priority].push_back(std::move(job));
}
bool StorageScheduler::tick(){
    for(auto& q:queues_){
        while(!q.empty()&&q.front()->terminal())q.pop_front();
        if(q.empty())continue;
        auto job=q.front();q.pop_front();job->step();if(!job->terminal())q.push_back(std::move(job));return true;
    }
    return false;
}
}
