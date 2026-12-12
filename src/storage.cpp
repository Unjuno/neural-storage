#include "nse/storage.h"
#include "nse/storage_arena.h"
#include "nse/storage_image.h"
#include "nse/journal.h"
#include <algorithm>
#include <atomic>
#include <tuple>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <list>
#include <map>
#include <set>
#include <unordered_map>

namespace nse { namespace storage_detail {
struct Version {
    std::shared_ptr<StorageArena> arena;
    StorageArena::Extent extent{};
    PackedMatrix metadata; // payload is kept only in the arena image
    uint64_t payload_offset=0,payload_bytes=0,number=0;
    uint32_t rows=0,cols=0;
    mutable uint64_t content_hash=0;
    mutable bool has_content_hash=false;
    ~Version(){if(extent.token)arena->release(extent);}
    PackedView view() const {
        const auto* base=arena->data(extent);
        return {payload_bytes?base+payload_offset:nullptr,metadata.pages.data(),metadata.models.data(),
                metadata.types.data(),payload_bytes,metadata.logical_bytes,metadata.pages.size(),
                uint32_t(metadata.models.size())};
    }
    PackedMatrix packed() const {
        PackedMatrix out=metadata;
        const auto v=view();
        if(payload_bytes)out.payload.assign(v.payload,v.payload+payload_bytes);
        return out;
    }
};
std::vector<uint8_t> read_version(const Version& version,uint64_t offset,uint64_t length);
uint64_t version_content_hash(const Version& v){
    if(!v.has_content_hash){
        const auto raw=read_version(v,0,v.metadata.logical_bytes);
        v.content_hash=structured_content_hash64(raw.data(),raw.size());
        v.has_content_hash=true;
    }
    return v.content_hash;
}
struct Access { uint64_t epoch=1;uint32_t rights=0; };
struct Slot {
    uint32_t generation=0,owner=0;
    bool live=false,retired=false;
    std::map<uint32_t,Access> access;
    std::shared_ptr<const Version> current;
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
struct CacheEntry {
    bool structured=false;
    uint64_t handle=0;
    uint64_t content_hash=0;
    std::weak_ptr<const Version> version;
    uint64_t legacy_budget=0;
    StructuredDispatchOptions structured_options{};
    std::shared_ptr<const PreparedDispatch> legacy_plan;
    std::shared_ptr<const StructuredDispatch> structured_plan;
    uint64_t charge_bytes=0;
};
struct ContentPlanRef {
    uint64_t handle=0;
    uint32_t rows=0;
    uint32_t cols=0;
    uint64_t content_hash=0;
    StructuredDispatchOptions options{};
    std::weak_ptr<const Version> source_version;
    std::weak_ptr<const StructuredDispatch> plan;
};
struct Control {
    StorageOptions options;
    std::shared_ptr<StorageArena> arena;
    std::unique_ptr<SnapshotJournal> journal;
    State state;
    uint64_t session=0;
    bool alive=true,poisoned=false;
    std::list<CacheEntry> plan_cache; // MRU at front, LRU at back
    std::unordered_map<uint64_t,std::vector<ContentPlanRef>> content_index;
    uint64_t plan_cache_bytes=0;
    uint64_t incremental_plan_patches=0;
    uint64_t lowrank_factor_patches=0;
    uint64_t lowrank_collinear_merges=0;
    uint64_t auto_dense_lowrank_patches=0;
    uint64_t content_dedup_hits=0;
    uint64_t sidecar_loaded_plans=0;
    uint64_t multi_gemm_calls=0;
    uint64_t multi_gemm_projections=0;
    uint64_t shared_vx_cache_hits=0;
    uint64_t fused_mlp_calls=0;
    uint64_t drift_compactions=0;
    std::list<CacheEntry>::iterator erase_cache_entry(std::list<CacheEntry>::iterator it) noexcept {
        const uint64_t released=it->charge_bytes;
        const StructuredDispatch* sp=it->structured?it->structured_plan.get():nullptr;
        auto next=plan_cache.erase(it);
        if(released>0){
            bool transferred=false;
            if(sp){
                for(auto& other:plan_cache){
                    if(other.structured&&other.structured_plan.get()==sp){
                        other.charge_bytes=released;
                        transferred=true;
                        break;
                    }
                }
            }
            if(!transferred)plan_cache_bytes-=released;
        }
        return next;
    }
    void prune_expired_cache() noexcept {
        for(auto it=plan_cache.begin();it!=plan_cache.end();){
            if(it->version.expired()){
                it=erase_cache_entry(it);
            }else{
                ++it;
            }
        }
    }
    void clear_cache() noexcept {plan_cache.clear();content_index.clear();plan_cache_bytes=0;}
    void invalidate_handle_cache(uint64_t h) noexcept {
        for(auto it=plan_cache.begin();it!=plan_cache.end();){
            if(it->handle==h||it->version.expired()){
                it=erase_cache_entry(it);
            }else{
                ++it;
            }
        }
        for(auto mit=content_index.begin();mit!=content_index.end();){
            auto& bucket=mit->second;
            for(auto bit=bucket.begin();bit!=bucket.end();){
                if(bit->handle==h||bit->plan.expired()||bit->source_version.expired()){
                    bit=bucket.erase(bit);
                }else{
                    ++bit;
                }
            }
            if(bucket.empty())mit=content_index.erase(mit);
            else ++mit;
        }
    }
    void register_content_index(uint64_t h,const std::shared_ptr<const Version>& v,uint64_t hash,
                                const StructuredDispatchOptions& opt,
                                const std::shared_ptr<const StructuredDispatch>& plan){
        auto& bucket=content_index[hash];
        for(auto it=bucket.begin();it!=bucket.end();){
            if(it->plan.expired()||it->source_version.expired()){
                it=bucket.erase(it);
            }else{
                if(it->handle==h&&it->source_version.lock()==v&&it->plan.lock()==plan&&same_structured_options(it->options,opt)){
                    return;
                }
                ++it;
            }
        }
        bucket.push_back({h,v->rows,v->cols,hash,opt,v,plan});
    }
    std::shared_ptr<const PreparedDispatch> lookup_legacy(const std::shared_ptr<const Version>& v,uint64_t budget) noexcept {
        prune_expired_cache();
        for(auto it=plan_cache.begin();it!=plan_cache.end();++it){
            if(!it->structured&&it->version.lock()==v&&it->legacy_budget==budget){
                plan_cache.splice(plan_cache.begin(),plan_cache,it);
                return it->legacy_plan;
            }
        }
        return nullptr;
    }
    std::shared_ptr<const StructuredDispatch> lookup_structured(
        const std::shared_ptr<const Version>& v,const StructuredDispatchOptions& opt,uint32_t k_cols){
        prune_expired_cache();
        for(auto it=plan_cache.begin();it!=plan_cache.end();++it){
            if(it->structured&&it->version.lock()==v&&
               same_structured_options(it->structured_options,opt)&&
               it->structured_plan->runtime_working_bytes(k_cols)<=opt.max_working_bytes){
                plan_cache.splice(plan_cache.begin(),plan_cache,it);
                return it->structured_plan;
            }
        }
        return nullptr;
    }
    std::shared_ptr<const StructuredDispatch> lookup_structured_by_content(
        const std::shared_ptr<const Version>& v,const StructuredDispatchOptions& opt,uint32_t k_cols){
        if(!options.max_prepared_cache_bytes)return nullptr;
        prune_expired_cache();
        const uint64_t hash=version_content_hash(*v);
        auto found=content_index.find(hash);
        if(found==content_index.end())return nullptr;
        std::vector<uint8_t> target_raw;
        bool target_loaded=false;
        auto& bucket=found->second;
        for(auto it=bucket.begin();it!=bucket.end();){
            auto sp=it->plan.lock();
            auto sv=it->source_version.lock();
            if(!sp||!sv){
                it=bucket.erase(it);
                continue;
            }
            if(sv!=v&&it->rows==v->rows&&it->cols==v->cols&&
               same_structured_options(it->options,opt)&&
               sp->runtime_working_bytes(k_cols)<=opt.max_working_bytes){
                if(!target_loaded){
                    target_raw=read_version(*v,0,v->metadata.logical_bytes);
                    target_loaded=true;
                }
                const auto src_raw=read_version(*sv,0,sv->metadata.logical_bytes);
                if(target_raw==src_raw){
                    return sp;
                }
            }
            ++it;
        }
        if(bucket.empty())content_index.erase(found);
        return nullptr;
    }
    void admit_cache_entry(CacheEntry entry){
        if(!options.max_prepared_cache_bytes)return;
        prune_expired_cache();
        const auto target_v=entry.version.lock();
        // Remove any duplicate key already present
        for(auto it=plan_cache.begin();it!=plan_cache.end();){
            const bool dup=(it->structured==entry.structured)&&(it->version.lock()==target_v)&&
                (entry.structured?same_structured_options(it->structured_options,entry.structured_options)
                                 :(it->legacy_budget==entry.legacy_budget));
            if(dup){it=erase_cache_entry(it);}
            else ++it;
        }
        // Share immutable StructuredDispatch across handles with 0 duplicate plan RAM charge
        if(entry.structured&&entry.structured_plan){
            for(const auto& existing:plan_cache){
                if(existing.structured&&existing.structured_plan.get()==entry.structured_plan.get()){
                    entry.charge_bytes=0;
                    break;
                }
            }
        }
        if(entry.charge_bytes>options.max_prepared_cache_bytes)return;
        while(!plan_cache.empty()&&entry.charge_bytes>options.max_prepared_cache_bytes-plan_cache_bytes){
            erase_cache_entry(std::prev(plan_cache.end()));
        }
        if(entry.charge_bytes>options.max_prepared_cache_bytes-plan_cache_bytes)return;
        if(entry.structured&&entry.structured_plan&&target_v){
            entry.content_hash=version_content_hash(*target_v);
            register_content_index(entry.handle,target_v,entry.content_hash,entry.structured_options,entry.structured_plan);
        }
        plan_cache_bytes+=entry.charge_bytes;
        plan_cache.push_front(std::move(entry));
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
    bool has_route=false,reused=false;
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
        const auto image=s.live?s.current->arena->read(s.current->extent):std::vector<uint8_t>{};
        w.put(image.size(),8);
        for(const auto& a:s.access){w.put(a.first,4);w.put(a.second.rights,4);w.put(a.second.epoch,8);}
        w.add(image);
    }
    w.put(storage_image_detail::crc(w.bytes.data(),w.bytes.size()),4);return w.bytes;
}
std::shared_ptr<const Version> make_version(Control& c,const std::vector<uint8_t>& bytes,uint64_t number){
    auto image=decode_packed_image(bytes,c.options.max_logical_bytes);
    auto v=std::make_shared<Version>();v->arena=c.arena;v->number=number;
    v->rows=image.rows;v->cols=image.cols;v->payload_offset=image.payload_offset;
    v->payload_bytes=image.packed.payload.size();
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
void commit(Control& c,State&& next,uint64_t invalidate_handle=0){
    if(c.journal){
        const auto bytes=serialize(next);
        try{c.journal->append(bytes);}catch(...){if(c.journal->poisoned())c.poisoned=true;throw;}
    }
    c.state=std::move(next); // no allocation or fallible operation after fsync
    // Selective per-handle invalidation on mutation. In-flight jobs own their
    // admitted plan and version independently. Creating a brand-new handle (0)
    // leaves cached plans for existing handles intact.
    if(invalidate_handle)c.invalidate_handle_cache(invalidate_handle);
}
uint64_t version_number(State& state){
    if(state.next_content==UINT64_MAX)throw std::overflow_error("content version space exhausted");
    return state.next_content++;
}
std::vector<uint8_t> read_version(const Version& version,uint64_t offset,uint64_t length){
    const auto v=version.view();
    if(offset>v.logical_bytes||length>v.logical_bytes-offset||length>SIZE_MAX)
        throw std::invalid_argument("object read range rejected");
    std::vector<uint8_t> out(size_t(length),0);uint8_t tile[kPageSize];uint64_t copied=0;
    while(copied<length){
        const uint64_t address=offset+copied;TileAccess a{};
        if(!access_tile(v,address/kPageSize,a)||!decode_tile_fast_cpu(a,tile))throw std::runtime_error("stored page failed CRC");
        const uint64_t begin=address-a.address,n=std::min<uint64_t>(a.length-begin,length-copied);
        std::copy_n(tile+begin,size_t(n),out.data()+copied);copied+=n;
    }
    return out;
}
PackedMatrix encode_bytes(const std::vector<uint8_t>& bytes,uint32_t rows,uint32_t cols){
    if(!rows||!cols||uint64_t(rows)*cols!=bytes.size())throw std::invalid_argument("object byte shape mismatch");
    PackedMatrix raw;raw.logical_bytes=bytes.size();raw.payload=bytes;
    for(uint64_t at=0;at<bytes.size();at+=kPageSize){
        const auto n=uint32_t(std::min<uint64_t>(kPageSize,bytes.size()-at));
        raw.pages.push_back({at,n,0,crc32(bytes.data()+at,n),0});
    }
    if(bytes.size()<=401)return raw;
    CoordinateTrainer trainer;trainer.add(0,bytes.data(),uint32_t(std::min<uint64_t>(kPageSize,bytes.size())));
    PackedMatrix neural;neural.logical_bytes=bytes.size();neural.models={trainer.fit()};neural.types={kCoordinateModel};
    uint8_t coded[kPageSize];
    for(uint64_t at=0;at<bytes.size();at+=kPageSize){
        const auto n=uint32_t(std::min<uint64_t>(kPageSize,bytes.size()-at));
        const auto meta=encode_coordinate(neural.models[0],at,bytes.data()+at,n,coded);
        neural.pages.push_back({neural.payload.size(),meta.size,meta.mode==kNeural?1u:0u,meta.crc,0});
        if(meta.size)neural.payload.insert(neural.payload.end(),coded,coded+meta.size);
    }
    return neural.payload.size()+401<raw.payload.size()?std::move(neural):std::move(raw);
}
StorageCapability replace(Control& c,const StorageCapability& cap,uint32_t caller,const PackedMatrix& packed){
    const auto& current=authorize(c,cap,caller,Write);
    State next=c.state;const auto id=version_number(next);
    auto image=encode_packed_image(packed,current.current->rows,current.current->cols);
    next.slots[uint32_t(cap.handle)].current=make_version(c,image,id);
    commit(c,std::move(next),cap.handle);return issue(c,cap.handle,caller);
}
} // storage_detail

using namespace storage_detail;
StorageService::StorageService(StorageOptions options,const std::filesystem::path& path){
    if(!options.arena_bytes||options.arena_bytes>1024ull*1024*1024||!options.max_logical_bytes||
       options.max_logical_bytes>1024ull*1024*1024||!options.max_objects||options.max_objects>4096||
       !options.max_grants||options.max_grants>256)throw std::invalid_argument("unsupported storage simulation limits");
    auto c=std::make_shared<Control>();c->options=options;c->session=fresh_session();
    c->arena=std::make_shared<StorageArena>(options.arena_bytes);c->state.slots.resize(options.max_objects);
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
    ++s.generation;s.live=true;s.owner=owner;s.access={{owner,{1,AllRights}}};
    const auto version=version_number(next);
    s.current=make_version(c,encode_packed_image(packed,rows,cols),version);
    const auto h=handle(index,s);commit(c,std::move(next));return issue(c,h,owner);
}
StorageCapability StorageService::create_bytes(const std::vector<uint8_t>& bytes,uint32_t rows,uint32_t cols,uint32_t owner){
    auto& c=healthy(control_);
    if(bytes.size()>c.options.max_logical_bytes)throw std::invalid_argument("object exceeds logical limit");
    return create(encode_bytes(bytes,rows,cols),rows,cols,owner);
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
    return {cap.handle,v.number,v.metadata.logical_bytes,v.extent.length,v.extent.offset,v.rows,v.cols,s.owner,0};
}
std::vector<uint8_t> StorageService::read(const StorageCapability& cap,uint32_t caller,uint64_t offset,uint64_t length) const{
    auto& c=healthy(control_);return read_version(*authorize(c,cap,caller,Read).current,offset,length);
}
StorageCapability StorageService::write(const StorageCapability& cap,uint32_t caller,uint64_t offset,const std::vector<uint8_t>& bytes){
    auto& c=healthy(control_);
    const auto old_ver=authorize(c,cap,caller,Write).current;
    const auto& version=*old_ver;
    const auto view=version.view();
    if(offset>view.logical_bytes||bytes.size()>view.logical_bytes-offset)throw std::invalid_argument("object write range rejected");
    if(bytes.empty())return issue(c,cap.handle,caller);

    // H9a: Collect eligible cached SparseCSR / ExactLowRank plans pinned to old_ver
    // and build immutable patched plans for new_ver without mutating old_ver or its plans.
    struct PatchedCandidate {
        StructuredDispatchOptions options;
        std::shared_ptr<const StructuredDispatch> plan;
        bool used_auto_lowrank=false;
        ExactLowRankLowRankPatchResult lr_stats{};
    };
    std::vector<PatchedCandidate> patched_candidates;
    if(c.options.max_prepared_cache_bytes>0){
        c.prune_expired_cache();
        std::vector<std::pair<StructuredDispatchOptions,std::shared_ptr<const StructuredDispatch>>> eligible;
        for(const auto& entry:c.plan_cache){
            if(entry.structured&&entry.handle==cap.handle&&entry.version.lock()==old_ver&&entry.structured_plan){
                const auto r=entry.structured_plan->route();
                if(r==StructuredRoute::SparseCSR||r==StructuredRoute::ExactLowRank){
                    eligible.emplace_back(entry.structured_options,entry.structured_plan);
                }
            }
        }
        if(!eligible.empty()){
            const auto old_raw=read_version(version,0,view.logical_bytes);
            auto new_raw=old_raw;
            std::copy(bytes.begin(),bytes.end(),new_raw.begin()+size_t(offset));
            // Iterate in reverse (LRU -> MRU) so admitting puts MRU at front
            for(auto it=eligible.rbegin();it!=eligible.rend();++it){
                StructuredDispatch patched;
                bool used_auto_lr=false;
                ExactLowRankLowRankPatchResult lr_stats{};
                if(it->second->try_patch_sparse_delta(old_raw,new_raw,it->first,&patched,&used_auto_lr,&lr_stats)&&
                   patched.working_bytes()<=c.options.max_prepared_cache_bytes){
                    patched_candidates.push_back({it->first,std::make_shared<const StructuredDispatch>(std::move(patched)),
                                                  used_auto_lr,lr_stats});
                }
            }
        }
    }

    PackedMatrix updated=version.metadata;updated.pages.clear();
    uint8_t plain[kPageSize],coded[kPageSize],best[kPageSize];const uint64_t stop=offset+bytes.size();
    for(uint64_t page=0;page<view.page_count;++page){
        TileAccess a{};if(!access_tile(view,page,a))throw std::logic_error("stored descriptor invalid");
        if(a.address<stop&&offset<a.address+a.length){
            if(!decode_tile_fast_cpu(a,plain))throw std::runtime_error("stored page failed CRC");
            const auto lo=std::max(offset,a.address),hi=std::min(stop,a.address+a.length);
            std::copy_n(bytes.data()+lo-offset,size_t(hi-lo),plain+lo-a.address);
            PageMeta chosen{a.length,kRaw,crc32(plain,a.length)};uint32_t selector=0;
            std::copy_n(plain,a.length,best);
            for(uint32_t model=0;model<view.model_count;++model){
                const auto candidate=view.types[model]==kCoordinateModel?
                    encode_coordinate(view.models[model],a.address,plain,a.length,coded):
                    encode_page(view.models[model],plain,a.length,coded);
                if(candidate.size<chosen.size){chosen=candidate;selector=model+1;std::copy_n(coded,chosen.size,best);}
            }
            updated.pages.push_back({updated.payload.size(),chosen.size,selector,chosen.crc,0});
            if(chosen.size)updated.payload.insert(updated.payload.end(),best,best+chosen.size);
        }else{
            const auto& old=version.metadata.pages[size_t(page)];
            updated.pages.push_back({updated.payload.size(),old.size,old.selector,old.crc,0});
            if(old.size)updated.payload.insert(updated.payload.end(),a.payload,a.payload+old.size);
        }
    }
    const auto new_cap=replace(c,cap,caller,updated);
    if(!patched_candidates.empty()){
        const auto new_ver=c.state.slots[uint32_t(cap.handle)].current;
        for(auto& cand:patched_candidates){
            const uint64_t charge=cand.plan->working_bytes();
            if(charge<=c.options.max_prepared_cache_bytes){
                CacheEntry ce{};
                ce.structured=true;
                ce.handle=cap.handle;
                ce.version=new_ver;
                ce.structured_options=cand.options;
                ce.structured_plan=std::move(cand.plan);
                ce.charge_bytes=charge;
                c.admit_cache_entry(std::move(ce));
                ++c.incremental_plan_patches;
                if(cand.used_auto_lowrank){
                    ++c.auto_dense_lowrank_patches;
                    c.lowrank_collinear_merges+=uint64_t(cand.lr_stats.merged_cols);
                }
            }
        }
    }
    return new_cap;
}
StorageCapability StorageService::write_lowrank_delta(const StorageCapability& cap,uint32_t caller,
                                                      int32_t delta_r,const int32_t* delta_u,const int32_t* delta_v,
                                                      const ExactLowRankLowRankPatchConfig& cfg){
    auto& c=healthy(control_);
    const auto old_ver=authorize(c,cap,caller,Write).current;
    if(delta_r<0)throw std::invalid_argument("write_lowrank_delta: negative delta_r");
    if(delta_r==0)return issue(c,cap.handle,caller);
    if(!delta_u||!delta_v)throw std::invalid_argument("write_lowrank_delta: null factor pointer");

    const auto& version=*old_ver;
    const auto view=version.view();
    const uint32_t rows=version.rows;
    const uint32_t cols=version.cols;
    const auto old_raw=read_version(version,0,view.logical_bytes);
    if(old_raw.size()!=uint64_t(rows)*cols)throw std::logic_error("write_lowrank_delta: logical byte shape mismatch");

    // Validate strict int8 [-128, 127] range for every entry before mutating state
    std::vector<uint8_t> new_raw(old_raw.size());
    for(uint32_t i=0;i<rows;++i){
        const int32_t* ui=delta_u+size_t(i)*size_t(delta_r);
        const uint8_t* old_row=old_raw.data()+size_t(i)*cols;
        uint8_t* new_row=new_raw.data()+size_t(i)*cols;
        for(uint32_t j=0;j<cols;++j){
            const int32_t* vj=delta_v+size_t(j)*size_t(delta_r);
            i128 acc=i128(struct_detail::to_i8(old_row[j]));
            for(int32_t k=0;k<delta_r;++k){
                acc+=i128(ui[k])*i128(vj[k]);
            }
            if(acc<-128||acc>127){
                throw std::overflow_error("write_lowrank_delta: updated int8 value out of range [-128, 127]");
            }
            new_row[j]=struct_detail::from_i8(int32_t(acc));
        }
    }

    // H10a: Patch eligible cached ExactLowRank plans pinned to old_ver in O((M + N) * delta_r)
    struct PatchedCandidate {
        StructuredDispatchOptions options;
        std::shared_ptr<const StructuredDispatch> plan;
        ExactLowRankLowRankPatchResult lr_stats{};
    };
    std::vector<PatchedCandidate> patched_candidates;
    if(c.options.max_prepared_cache_bytes>0){
        c.prune_expired_cache();
        std::vector<std::pair<StructuredDispatchOptions,std::shared_ptr<const StructuredDispatch>>> eligible;
        for(const auto& entry:c.plan_cache){
            if(entry.structured&&entry.handle==cap.handle&&entry.version.lock()==old_ver&&entry.structured_plan&&
               entry.structured_plan->route()==StructuredRoute::ExactLowRank){
                eligible.emplace_back(entry.structured_options,entry.structured_plan);
            }
        }
        for(auto it=eligible.rbegin();it!=eligible.rend();++it){
            StructuredDispatch patched;
            ExactLowRankLowRankPatchResult lr_stats{};
            if(it->second->try_patch_plan_lowrank_factors(delta_r,delta_u,delta_v,it->first,&patched,&lr_stats,cfg)&&
               patched.working_bytes()<=c.options.max_prepared_cache_bytes){
                patched_candidates.push_back({it->first,std::make_shared<const StructuredDispatch>(std::move(patched)),lr_stats});
            }
        }
    }

    // Re-encode changed pages into a new CoW PackedMatrix (old_ver remains immutable)
    PackedMatrix updated=version.metadata;updated.pages.clear();
    uint8_t coded[kPageSize],best[kPageSize];
    for(uint64_t page=0;page<view.page_count;++page){
        TileAccess a{};if(!access_tile(view,page,a))throw std::logic_error("stored descriptor invalid");
        const uint8_t* plain=new_raw.data()+a.address;
        PageMeta chosen{a.length,kRaw,crc32(plain,a.length)};uint32_t selector=0;
        std::copy_n(plain,a.length,best);
        for(uint32_t model=0;model<view.model_count;++model){
            const auto candidate=view.types[model]==kCoordinateModel?
                encode_coordinate(view.models[model],a.address,plain,a.length,coded):
                encode_page(view.models[model],plain,a.length,coded);
            if(candidate.size<chosen.size){chosen=candidate;selector=model+1;std::copy_n(coded,chosen.size,best);}
        }
        updated.pages.push_back({updated.payload.size(),chosen.size,selector,chosen.crc,0});
        if(chosen.size)updated.payload.insert(updated.payload.end(),best,best+chosen.size);
    }

    const auto new_cap=replace(c,cap,caller,updated);
    if(!patched_candidates.empty()){
        const auto new_ver=c.state.slots[uint32_t(cap.handle)].current;
        for(auto& cand:patched_candidates){
            const uint64_t charge=cand.plan->working_bytes();
            if(charge<=c.options.max_prepared_cache_bytes){
                CacheEntry ce{};
                ce.structured=true;
                ce.handle=cap.handle;
                ce.version=new_ver;
                ce.structured_options=cand.options;
                ce.structured_plan=std::move(cand.plan);
                ce.charge_bytes=charge;
                c.admit_cache_entry(std::move(ce));
                ++c.incremental_plan_patches;
                ++c.lowrank_factor_patches;
                c.lowrank_collinear_merges+=uint64_t(cand.lr_stats.merged_cols);
            }
        }
    }
    return new_cap;
}
StorageCapability StorageService::optimize(const StorageCapability& cap,uint32_t caller){
    auto& c=healthy(control_);const auto& v=*authorize(c,cap,caller,Write).current;
    const auto bytes=read_version(v,0,v.metadata.logical_bytes);const auto packed=encode_bytes(bytes,v.rows,v.cols);
    const auto old=plan_matvec(v.rows,v.cols,v.payload_bytes,uint32_t(v.metadata.models.size()));
    if(plan_upload(packed,v.rows,v.cols).packed_bytes>=old.packed_bytes)return issue(c,cap.handle,caller);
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
    slot.live=false;slot.owner=0;slot.current.reset();slot.access.clear();slot.retired=slot.generation==UINT32_MAX;
    commit(c,std::move(next),cap.handle);
}
std::shared_ptr<ComputeJob> StorageService::submit(const StorageCapability& cap,uint32_t caller,const std::vector<uint8_t>& x,DispatchOptions options){
    auto& c=healthy(control_);const auto& v=authorize(c,cap,caller,Compute).current;
    if(x.size()!=v->cols)throw std::invalid_argument("compute input shape mismatch");
    auto job=std::make_shared<Job>();job->control=control_;job->version=v;job->cap=cap;job->caller=caller;job->input=x;job->options=options;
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
    auto job=std::make_shared<Job>();
    job->control=control_;job->version=v;job->cap=cap;job->caller=caller;
    job->structured=true;job->k_cols=k_cols;job->structured_options=options;job->input=x;
    return std::shared_ptr<ComputeJob>(new ComputeJob(std::move(job)));
}
MultiGemmResult StorageService::execute_multi_gemm(
    const std::vector<StorageCapability>& caps,uint32_t caller,
    const std::vector<uint8_t>& shared_input,uint32_t k_cols,
    StructuredDispatchOptions options){
    auto& c=healthy(control_);
    if(caps.empty())throw std::invalid_argument("multi_gemm: capability list must be non-empty");
    if(!k_cols||!options.batch_cols)throw std::invalid_argument("multi_gemm: batch_cols must be positive");
    if(options.batch_cols<k_cols)options.batch_cols=k_cols;

    const size_t P=caps.size();
    std::vector<std::shared_ptr<const Version>> versions;
    versions.reserve(P);
    uint32_t shared_cols=0;
    for(size_t i=0;i<P;++i){
        const auto& v=authorize(c,caps[i],caller,Compute).current;
        if(i==0){
            shared_cols=v->cols;
            const uint64_t expected_input=struct_detail::checked_mul64(shared_cols,k_cols);
            if(shared_input.size()!=expected_input){
                throw std::invalid_argument("multi_gemm: shared input shape mismatch");
            }
        }else if(v->cols!=shared_cols){
            throw std::invalid_argument("multi_gemm: projection cols dimension mismatch");
        }
        versions.push_back(v);
    }

    std::vector<std::shared_ptr<const StructuredDispatch>> plans(P);
    std::vector<bool> hits(P,false);
    for(size_t i=0;i<P;++i){
        if(auto hit=c.lookup_structured(versions[i],options,k_cols)){
            plans[i]=std::move(hit);
            hits[i]=true;
        }else if(auto dedup=c.lookup_structured_by_content(versions[i],options,k_cols)){
            plans[i]=std::move(dedup);
            hits[i]=true;
            ++c.content_dedup_hits;
            if(resolve(c,caps[i].handle).current==versions[i]){
                CacheEntry entry{};
                entry.structured=true;
                entry.handle=caps[i].handle;
                entry.version=versions[i];
                entry.structured_options=options;
                entry.structured_plan=plans[i];
                entry.charge_bytes=plans[i]->working_bytes();
                c.admit_cache_entry(std::move(entry));
            }
        }else{
            auto packed=versions[i]->packed();
            plans[i]=std::make_shared<const StructuredDispatch>(
                StructuredDispatch::prepare(packed,versions[i]->rows,versions[i]->cols,options));
            if(resolve(c,caps[i].handle).current==versions[i]){
                CacheEntry entry{};
                entry.structured=true;
                entry.handle=caps[i].handle;
                entry.version=versions[i];
                entry.structured_options=options;
                entry.structured_plan=plans[i];
                entry.charge_bytes=plans[i]->working_bytes();
                c.admit_cache_entry(std::move(entry));
            }
        }
    }

    MultiGemmResult res;
    res.outputs.resize(P);
    res.routes.resize(P);
    res.stats.resize(P);
    const uint8_t* x_ptr=shared_input.data();
    const int8_t* x_i8=reinterpret_cast<const int8_t*>(x_ptr);

    struct CachedVxEntry {
        const StructuredDispatch* plan;
        std::vector<int64_t> z_rk;
    };
    using VxKey=std::tuple<uint32_t,uint32_t,uint64_t>;
    std::map<VxKey,std::vector<CachedVxEntry>> vx_cache;

    for(size_t i=0;i<P;++i){
        StructuredGemmStats st{};
        if(plans[i]->route()==StructuredRoute::ExactLowRank&&plans[i]->lowrank_matrix()){
            const auto* lr=plans[i]->lowrank_matrix();
            const VxKey key{plans[i]->cols(),lr->rank(),plans[i]->lowrank_v_basis_hash64()};
            auto& bucket=vx_cache[key];
            const std::vector<int64_t>* reused_z=nullptr;
            for(const auto& prev:bucket){
                if(plans[i]->shares_lowrank_v_basis(*prev.plan)){
                    reused_z=&prev.z_rk;
                    break;
                }
            }
            const uint64_t out_elems=struct_detail::checked_mul64(plans[i]->rows(),k_cols);
            res.outputs[i].resize(size_t(out_elems));
            if(reused_z){
                plans[i]->gemm_i8_i64_with_precomputed_z(x_i8,k_cols,reused_z->data(),res.outputs[i].data(),&st);
                ++res.shared_vx_hits;
                ++c.shared_vx_cache_hits;
            }else{
                std::vector<int64_t> z_rk;
                plans[i]->compute_lowrank_vx(x_i8,k_cols,&z_rk);
                plans[i]->gemm_i8_i64_with_precomputed_z(x_i8,k_cols,z_rk.data(),res.outputs[i].data(),&st);
                st.factor_proj_macs=struct_detail::checked_mul64(
                    struct_detail::checked_mul64(plans[i]->cols(),lr->rank()),k_cols);
                bucket.push_back({plans[i].get(),std::move(z_rk)});
            }
        }else{
            res.outputs[i]=plans[i]->gemm(x_ptr,k_cols,&st);
        }
        res.routes[i]=plans[i]->route();
        res.stats[i]=st;
        if(hits[i])++res.cache_hits;
    }
    ++c.multi_gemm_calls;
    c.multi_gemm_projections+=uint64_t(P);
    return res;
}
FusedMlpResult StorageService::execute_fused_mlp(
    const StorageCapability& cap_w1,const StorageCapability& cap_w2,
    uint32_t caller_asid,const std::vector<uint8_t>& input_x,
    uint32_t k_cols,uint32_t requant_shift,bool apply_relu,
    StructuredDispatchOptions options){
    auto& c=healthy(control_);
    if(!k_cols||!options.batch_cols)throw std::invalid_argument("fused_mlp: batch_cols must be positive");
    if(requant_shift>=63u)throw std::invalid_argument("fused_mlp: requant_shift must be < 63");
    if(options.batch_cols<k_cols)options.batch_cols=k_cols;

    // Atomically validate capabilities, ASID, and pin both versions under CoW
    const auto v1=authorize(c,cap_w1,caller_asid,Compute).current;
    const auto v2=authorize(c,cap_w2,caller_asid,Compute).current;

    const uint64_t expected_input=struct_detail::checked_mul64(v1->cols,k_cols);
    if(input_x.size()!=expected_input)throw std::invalid_argument("fused_mlp: input_x shape mismatch");
    if(v2->cols!=v1->rows)throw std::invalid_argument("fused_mlp: w2.cols must equal w1.rows");

    auto get_or_prepare=[&](const StorageCapability& cap,const std::shared_ptr<const Version>& ver,bool& hit){
        if(auto found=c.lookup_structured(ver,options,k_cols)){
            hit=true;
            return found;
        }
        if(auto dedup=c.lookup_structured_by_content(ver,options,k_cols)){
            hit=true;
            ++c.content_dedup_hits;
            if(resolve(c,cap.handle).current==ver){
                CacheEntry entry{};
                entry.structured=true;
                entry.handle=cap.handle;
                entry.version=ver;
                entry.structured_options=options;
                entry.structured_plan=dedup;
                entry.charge_bytes=dedup->working_bytes();
                c.admit_cache_entry(std::move(entry));
            }
            return dedup;
        }
        hit=false;
        auto packed=ver->packed();
        auto plan=std::make_shared<const StructuredDispatch>(
            StructuredDispatch::prepare(packed,ver->rows,ver->cols,options));
        if(resolve(c,cap.handle).current==ver){
            CacheEntry entry{};
            entry.structured=true;
            entry.handle=cap.handle;
            entry.version=ver;
            entry.structured_options=options;
            entry.structured_plan=plan;
            entry.charge_bytes=plan->working_bytes();
            c.admit_cache_entry(std::move(entry));
        }
        return plan;
    };

    bool hit1=false,hit2=false;
    auto plan1=get_or_prepare(cap_w1,v1,hit1);
    auto plan2=get_or_prepare(cap_w2,v2,hit2);

    // Layer 1: h_i64 = W1 * X (w1.rows x k_cols)
    const auto h_i64=plan1->gemm(input_x.data(),k_cols);

    // Exact integer epilogue: optional ReLU -> arithmetic right shift -> clamp [-128, 127]
    std::vector<uint8_t> h_i8(h_i64.size());
    for(size_t idx=0;idx<h_i64.size();++idx){
        int64_t v=h_i64[idx];
        if(apply_relu&&v<0)v=0;
        const int64_t q=v>>requant_shift;
        const int64_t clamped=std::clamp<int64_t>(q,int64_t(-128),int64_t(127));
        h_i8[idx]=static_cast<uint8_t>(static_cast<int8_t>(clamped));
    }

    // Layer 2: y_i64 = W2 * h_i8 (w2.rows x k_cols)
    FusedMlpResult res;
    res.output=plan2->gemm(h_i8.data(),k_cols);
    res.route_w1=plan1->route();
    res.route_w2=plan2->route();
    res.cache_hits=(hit1?1u:0u)+(hit2?1u:0u);
    ++c.fused_mlp_calls;
    return res;
}
size_t StorageService::compact_drifted_plans(uint32_t max_rank_threshold,double max_residual_ratio,
                                             StructuredDispatchOptions options){
    auto& c=healthy(control_);
    c.prune_expired_cache();
    if(!c.options.max_prepared_cache_bytes)return 0;

    struct DriftedTarget {
        uint64_t handle;
        std::shared_ptr<const Version> version;
        StructuredDispatchOptions cache_options;
        std::shared_ptr<const StructuredDispatch> old_plan;
    };
    std::vector<DriftedTarget> targets;
    // Snapshot LRU -> MRU so re-admitting preserves relative recency
    for(auto it=c.plan_cache.rbegin();it!=c.plan_cache.rend();++it){
        if(!it->structured||!it->structured_plan)continue;
        auto ver=it->version.lock();
        if(!ver)continue;
        const uint32_t idx=uint32_t(it->handle);
        const uint32_t gen=uint32_t(it->handle>>32);
        if(!gen||idx>=c.state.slots.size())continue;
        const auto& slot=c.state.slots[idx];
        if(!slot.live||slot.generation!=gen||slot.current!=ver)continue;
        if(!it->structured_plan->is_plan_drifted(max_rank_threshold,max_residual_ratio))continue;
        targets.push_back({it->handle,std::move(ver),it->structured_options,it->structured_plan});
    }

    size_t compacted=0;
    for(auto& t:targets){
        StructuredDispatchOptions prep_opts=t.cache_options;
        prep_opts.max_working_bytes=std::min(prep_opts.max_working_bytes,options.max_working_bytes);
        if(options.batch_cols>prep_opts.batch_cols)prep_opts.batch_cols=options.batch_cols;
        prep_opts.max_rank=std::min(prep_opts.max_rank,options.max_rank);
        prep_opts.allow_lowrank=prep_opts.allow_lowrank&&options.allow_lowrank;
        prep_opts.allow_sparse=prep_opts.allow_sparse&&options.allow_sparse;
        prep_opts.allow_byte_plane=prep_opts.allow_byte_plane&&options.allow_byte_plane;
        prep_opts.allow_direct=prep_opts.allow_direct&&options.allow_direct;
        prep_opts.allow_dictionary=prep_opts.allow_dictionary&&options.allow_dictionary;

        auto packed=t.version->packed();
        auto fresh=std::make_shared<const StructuredDispatch>(
            StructuredDispatch::prepare(packed,t.version->rows,t.version->cols,prep_opts));
        const uint64_t charge=fresh->working_bytes();
        if(charge>c.options.max_prepared_cache_bytes)continue;

        // Remove stale content_index references to the old drifted plan before admitting fresh
        const uint64_t chash=version_content_hash(*t.version);
        auto cit=c.content_index.find(chash);
        if(cit!=c.content_index.end()){
            auto& bucket=cit->second;
            for(auto bit=bucket.begin();bit!=bucket.end();){
                auto sp=bit->plan.lock();
                if(!sp||sp.get()==t.old_plan.get()){
                    bit=bucket.erase(bit);
                }else{
                    ++bit;
                }
            }
            if(bucket.empty())c.content_index.erase(cit);
        }

        CacheEntry ce{};
        ce.structured=true;
        ce.handle=t.handle;
        ce.version=t.version;
        ce.structured_options=t.cache_options;
        ce.structured_plan=std::move(fresh);
        ce.charge_bytes=charge;
        c.admit_cache_entry(std::move(ce));
        ++compacted;
        ++c.drift_compactions;
    }
    return compacted;
}
size_t StorageService::save_plan_cache(const std::string& path) const{
    auto& c=healthy(control_);
    c.prune_expired_cache();

    struct EntryToSave {
        uint64_t handle;
        uint64_t version;
        uint32_t rows;
        uint32_t cols;
        uint64_t content_hash;
        StructuredDispatchOptions opts;
        std::vector<uint8_t> blob;
    };
    std::vector<EntryToSave> items;
    // Iterate LRU -> MRU so loading restores MRU at the front
    for(auto it=c.plan_cache.rbegin();it!=c.plan_cache.rend();++it){
        if(!it->structured||!it->structured_plan)continue;
        auto ver=it->version.lock();
        if(!ver)continue;
        EntryToSave e{};
        e.handle=it->handle;
        e.version=ver->number;
        e.rows=ver->rows;
        e.cols=ver->cols;
        e.content_hash=version_content_hash(*ver);
        e.opts=it->structured_options;
        e.blob=it->structured_plan->serialize_plan();
        items.push_back(std::move(e));
    }

    std::vector<uint8_t> buf;
    buf.push_back(uint8_t('N'));
    buf.push_back(uint8_t('S'));
    buf.push_back(uint8_t('E'));
    buf.push_back(uint8_t('S'));
    abi_detail::put_u32(buf,1u);
    abi_detail::put_u64(buf,uint64_t(items.size()));
    for(const auto& e:items){
        abi_detail::put_u64(buf,e.handle);
        abi_detail::put_u64(buf,e.version);
        abi_detail::put_u32(buf,e.rows);
        abi_detail::put_u32(buf,e.cols);
        abi_detail::put_u64(buf,e.content_hash);
        abi_detail::put_u64(buf,e.opts.max_working_bytes);
        abi_detail::put_u32(buf,e.opts.batch_cols);
        abi_detail::put_u32(buf,e.opts.max_rank);
        const uint8_t flags=uint8_t(
            (e.opts.allow_lowrank?1u:0u)|
            (e.opts.allow_sparse?2u:0u)|
            (e.opts.allow_byte_plane?4u:0u)|
            (e.opts.allow_direct?8u:0u)|
            (e.opts.allow_dictionary?16u:0u));
        buf.push_back(flags);
        buf.push_back(0);
        buf.push_back(0);
        buf.push_back(0);
        abi_detail::put_u64(buf,uint64_t(e.blob.size()));
        buf.insert(buf.end(),e.blob.begin(),e.blob.end());
    }
    const uint32_t file_crc=crc32(buf.data(),buf.size());
    abi_detail::put_u32(buf,file_crc);

    const std::string tmp_path=path+".tmp";
    {
        std::ofstream ofs(tmp_path,std::ios::binary|std::ios::trunc);
        if(!ofs)return 0;
        ofs.write(reinterpret_cast<const char*>(buf.data()),std::streamsize(buf.size()));
        ofs.flush();
        if(!ofs.good()){
            ofs.close();
            std::remove(tmp_path.c_str());
            return 0;
        }
    }
    if(std::rename(tmp_path.c_str(),path.c_str())!=0){
        std::remove(tmp_path.c_str());
        return 0;
    }
    return items.size();
}
size_t StorageService::load_plan_cache(const std::string& path){
    auto& c=healthy(control_);
    std::ifstream ifs(path,std::ios::binary|std::ios::ate);
    if(!ifs)return 0;
    const auto end_pos=ifs.tellg();
    if(end_pos<20)return 0;
    const size_t total_size=size_t(end_pos);
    ifs.seekg(0,std::ios::beg);
    std::vector<uint8_t> buf(total_size);
    if(!ifs.read(reinterpret_cast<char*>(buf.data()),std::streamsize(total_size)))return 0;

    if(buf[0]!='N'||buf[1]!='S'||buf[2]!='E'||buf[3]!='S')return 0;
    if(abi_detail::get_u32(buf.data()+4)!=1u)return 0;
    const uint32_t stored_crc=abi_detail::get_u32(buf.data()+total_size-4);
    const uint32_t actual_crc=crc32(buf.data(),total_size-4);
    if(stored_crc!=actual_crc)return 0;

    const uint64_t count=abi_detail::get_u64(buf.data()+8);
    const size_t data_end=total_size-4;
    size_t at=16;

    struct LoadedEntry {
        uint64_t handle;
        uint64_t version;
        uint32_t rows;
        uint32_t cols;
        uint64_t content_hash;
        StructuredDispatchOptions opts;
        std::shared_ptr<const StructuredDispatch> plan;
    };
    std::vector<LoadedEntry> staged;
    constexpr size_t kEntryMetaBytes=60; // 8+8+4+4+8+8+4+4+4+8
    for(uint64_t i=0;i<count;++i){
        if(data_end-at<kEntryMetaBytes)return 0;
        const uint8_t* p=buf.data()+at;
        LoadedEntry e{};
        e.handle=abi_detail::get_u64(p);
        e.version=abi_detail::get_u64(p+8);
        e.rows=abi_detail::get_u32(p+16);
        e.cols=abi_detail::get_u32(p+20);
        e.content_hash=abi_detail::get_u64(p+24);
        e.opts.max_working_bytes=abi_detail::get_u64(p+32);
        e.opts.batch_cols=abi_detail::get_u32(p+40);
        e.opts.max_rank=abi_detail::get_u32(p+44);
        const uint8_t flags=p[48];
        if((flags&~0x1fu)!=0||p[49]!=0||p[50]!=0||p[51]!=0)return 0;
        e.opts.allow_lowrank=(flags&1u)!=0;
        e.opts.allow_sparse=(flags&2u)!=0;
        e.opts.allow_byte_plane=(flags&4u)!=0;
        e.opts.allow_direct=(flags&8u)!=0;
        e.opts.allow_dictionary=(flags&16u)!=0;
        const uint64_t blob_len=abi_detail::get_u64(p+52);
        at+=kEntryMetaBytes;
        if(blob_len>data_end-at)return 0;
        StructuredDispatch plan;
        if(!StructuredDispatch::deserialize_plan(buf.data()+at,size_t(blob_len),&plan))return 0;
        if(plan.rows()!=e.rows||plan.cols()!=e.cols)return 0;
        e.plan=std::make_shared<const StructuredDispatch>(std::move(plan));
        at+=size_t(blob_len);
        staged.push_back(std::move(e));
    }
    if(at!=data_end)return 0;
    if(!c.options.max_prepared_cache_bytes)return 0;

    // Match staged entries against live objects in StorageService by (handle, version)
    // or by (rows, cols, content_hash), respecting max_prepared_cache_bytes.
    size_t loaded=0;
    for(auto& e:staged){
        if(e.plan->working_bytes()>c.options.max_prepared_cache_bytes)continue;
        uint64_t matched_handle=0;
        std::shared_ptr<const Version> matched_ver;

        // First try exact handle_id match if live and matching (rows, cols, content_hash)
        const uint32_t idx=uint32_t(e.handle);
        const uint32_t gen=uint32_t(e.handle>>32);
        if(gen&&idx<c.state.slots.size()){
            const auto& slot=c.state.slots[idx];
            if(slot.live&&slot.generation==gen&&slot.current&&
               slot.current->rows==e.rows&&slot.current->cols==e.cols&&
               version_content_hash(*slot.current)==e.content_hash){
                matched_handle=e.handle;
                matched_ver=slot.current;
            }
        }
        // Fallback: match any live slot with identical (rows, cols, content_hash)
        if(!matched_ver){
            for(size_t si=0;si<c.state.slots.size();++si){
                const auto& slot=c.state.slots[si];
                if(slot.live&&slot.current&&
                   slot.current->rows==e.rows&&slot.current->cols==e.cols&&
                   version_content_hash(*slot.current)==e.content_hash){
                    matched_handle=handle(si,slot);
                    matched_ver=slot.current;
                    break;
                }
            }
        }
        if(!matched_ver)continue;

        CacheEntry ce{};
        ce.structured=true;
        ce.handle=matched_handle;
        ce.content_hash=e.content_hash;
        ce.version=matched_ver;
        ce.structured_options=e.opts;
        ce.structured_plan=e.plan;
        ce.charge_bytes=e.plan->working_bytes();
        c.admit_cache_entry(std::move(ce));
        ++loaded;
        ++c.sidecar_loaded_plans;
    }
    return loaded;
}
uint64_t StorageService::arena_used_bytes() const{return healthy(control_).arena->used_bytes();}
uint64_t StorageService::current_object_bytes() const{
    uint64_t bytes=0;for(const auto& slot:healthy(control_).state.slots)if(slot.live)bytes+=slot.current->extent.length;return bytes;
}
uint64_t StorageService::prepared_cache_charge() const{
    auto& c=healthy(control_);
    c.prune_expired_cache();
    return c.plan_cache_bytes;
}
size_t StorageService::prepared_cache_entries() const{
    auto& c=healthy(control_);
    c.prune_expired_cache();
    return c.plan_cache.size();
}
uint64_t StorageService::incremental_plan_patches() const{return healthy(control_).incremental_plan_patches;}
StructuredStats StorageService::structured_stats() const{
    const auto& c=healthy(control_);
    return {c.incremental_plan_patches,c.lowrank_factor_patches,c.lowrank_collinear_merges,
            c.auto_dense_lowrank_patches,c.content_dedup_hits,c.sidecar_loaded_plans,
            c.multi_gemm_calls,c.multi_gemm_projections,
            c.shared_vx_cache_hits,c.fused_mlp_calls,c.drift_compactions};
}
uint64_t StorageService::journal_sequence() const{const auto& c=healthy(control_);return c.journal?c.journal->sequence():0;}
bool StorageService::repaired_tail() const{const auto& c=healthy(control_);return c.journal&&c.journal->repaired_tail();}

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
                if(auto hit=control.lookup_structured(job_->version,job_->structured_options,job_->k_cols)){
                    job_->structured_prepared=std::move(hit);job_->reused=true;
                }else if(auto dedup=control.lookup_structured_by_content(job_->version,job_->structured_options,job_->k_cols)){
                    job_->structured_prepared=std::move(dedup);job_->reused=true;
                    ++control.content_dedup_hits;
                    if(resolve(control,job_->cap.handle).current==job_->version){
                        CacheEntry entry{};
                        entry.structured=true;
                        entry.handle=job_->cap.handle;
                        entry.version=job_->version;
                        entry.structured_options=job_->structured_options;
                        entry.structured_plan=job_->structured_prepared;
                        entry.charge_bytes=job_->structured_prepared->working_bytes();
                        control.admit_cache_entry(std::move(entry));
                    }
                }else{
                    auto packed=job_->version->packed();
                    job_->structured_prepared=std::make_shared<const StructuredDispatch>(
                        StructuredDispatch::prepare(packed,job_->version->rows,job_->version->cols,job_->structured_options));
                    if(resolve(control,job_->cap.handle).current==job_->version){
                        CacheEntry entry{};
                        entry.structured=true;
                        entry.handle=job_->cap.handle;
                        entry.version=job_->version;
                        entry.structured_options=job_->structured_options;
                        entry.structured_plan=job_->structured_prepared;
                        entry.charge_bytes=job_->structured_prepared->working_bytes();
                        control.admit_cache_entry(std::move(entry));
                    }
                }
                job_->structured_route=job_->structured_prepared->route();
            }else{
                if(auto hit=control.lookup_legacy(job_->version,job_->options.max_working_bytes)){
                    job_->prepared=std::move(hit);job_->reused=true;
                }else{
                    auto packed=job_->version->packed();
                    job_->prepared=std::make_shared<const PreparedDispatch>(PreparedDispatch::prepare(
                        packed,job_->version->rows,job_->version->cols,job_->options));
                    if(resolve(control,job_->cap.handle).current==job_->version){
                        CacheEntry entry{};
                        entry.structured=false;
                        entry.handle=job_->cap.handle;
                        entry.version=job_->version;
                        entry.legacy_budget=job_->options.max_working_bytes;
                        entry.legacy_plan=job_->prepared;
                        entry.charge_bytes=job_->prepared->working_bytes();
                        control.admit_cache_entry(std::move(entry));
                    }
                }
                job_->route=job_->prepared->route();
            }
            job_->has_route=true;job_->status=JobStatus::Prepared;
        }else if(status()==JobStatus::Prepared){
            if(job_->structured){
                StructuredGemmStats st{};
                job_->staged=job_->structured_prepared->gemm(job_->input.data(),job_->k_cols,&st);
                job_->staged_stats=st;
            }else{
                job_->staged=job_->prepared->matvec(job_->input);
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
