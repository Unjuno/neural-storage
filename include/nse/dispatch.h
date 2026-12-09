#pragma once
#include "direct_compute.h"
#include <memory>

namespace nse {
enum class ComputeRoute { Direct, Dictionary, Dense };
struct DispatchOptions { uint64_t max_working_bytes=UINT64_MAX; };
struct RouteEstimate {
    ComputeRoute route;
    uint64_t working_bytes,work_units;
    bool fits;
};
inline const char* compute_route_name(ComputeRoute route) noexcept{
    switch(route){
        case ComputeRoute::Direct:return "direct";
        case ComputeRoute::Dictionary:return "dictionary";
        case ComputeRoute::Dense:return "dense";
    }
    return "invalid";
}
namespace dispatch_detail {
inline uint64_t add(uint64_t a,uint64_t b){
    if(b>UINT64_MAX-a)throw std::overflow_error("dispatch count overflow");
    return a+b;
}
inline uint64_t multiply(uint64_t a,uint64_t b){
    if(a&&b>UINT64_MAX/a)throw std::overflow_error("dispatch count overflow");
    return a*b;
}
inline uint64_t direct_work(const DirectStats& s){
    uint64_t total=s.prefix_elements;
    for(uint64_t n:{multiply(2,s.interval_sums),s.coefficient_macs,s.correction_macs,
                    s.fallback_macs,s.decoded_bytes,s.partials,s.collect_reads})
        total=add(total,n);
    return total;
}
}

// Exact CPU simulation, with an explicit deterministic work proxy rather than
// estimated GPU time. All three candidates are admitted before selection. Only
// the selected representation survives prepare; no source pointer is borrowed.
//
// max_working_bytes covers the selected logical arrays, input/output/workspace,
// and retained RouteEstimate records. It does not cover preparation peak,
// allocator capacity/control state, stack storage, process RSS or physical VRAM.
// Preparation may construct full plaintext and several candidates temporarily.
class PreparedDispatch {
    ComputeRoute route_=ComputeRoute::Dense;
    uint32_t rows_=0,cols_=0,unique_rows_=0;
    uint64_t working_bytes_=0;
    std::vector<RouteEstimate> estimates_;
    std::unique_ptr<PreparedMatvec> direct_;
    std::vector<uint8_t> values_;
    std::vector<uint32_t> row_ids_;
    PreparedDispatch()=default;
public:
    PreparedDispatch(const PreparedDispatch&)=delete;
    PreparedDispatch& operator=(const PreparedDispatch&)=delete;
    PreparedDispatch(PreparedDispatch&& other) noexcept{*this=std::move(other);}
    PreparedDispatch& operator=(PreparedDispatch&& other) noexcept{
        if(this!=&other){
            route_=other.route_;rows_=other.rows_;cols_=other.cols_;unique_rows_=other.unique_rows_;
            working_bytes_=other.working_bytes_;estimates_=std::move(other.estimates_);
            direct_=std::move(other.direct_);values_=std::move(other.values_);row_ids_=std::move(other.row_ids_);
            other.rows_=0;other.cols_=0;other.unique_rows_=0;other.working_bytes_=0;
        }
        return *this;
    }
    static PreparedDispatch prepare(const PackedMatrix& source,uint32_t rows,uint32_t cols,
                                    DispatchOptions options={}){
        using dispatch_detail::add;
        using dispatch_detail::multiply;
        (void)plan_upload(source,rows,cols);
        // The caller must not mutate source concurrently with preparation.
        // Subsequent source mutation/destruction cannot affect this snapshot.
        const PackedMatrix owned=source;
        const auto allocation=plan_upload(owned,rows,cols);
        auto direct=std::make_unique<PreparedMatvec>(PreparedMatvec::prepare(owned,rows,cols));
        DirectStats work{};
        {
            const std::vector<uint8_t> zero(cols,0);
            (void)direct->matvec(zero,&work);
        }
        // Independently reconstruct all pages into the dense candidate. Every
        // page CRC is checked before any representation can be selected.
        std::vector<uint8_t> dense(size_t(allocation.logical_bytes));
        const auto view=owned.view();
        for(uint64_t page=0;page<view.page_count;++page){
            TileAccess access{};
            if(!access_tile(view,page,access)||!decode_tile_fast_cpu(access,dense.data()+access.address))
                throw std::invalid_argument("dispatch admission: page structure or CRC rejected");
        }
        // Full row bytes determine equality. A matching checksum alone never
        // causes two different rows to be merged.
        std::map<std::vector<uint8_t>,uint32_t> dictionary;
        std::vector<uint32_t> row_ids(rows);
        std::vector<uint8_t> row(cols);
        for(uint32_t r=0;r<rows;++r){
            const size_t begin=size_t(r)*cols;
            std::copy_n(dense.data()+begin,cols,row.begin());
            auto found=dictionary.find(row);
            if(found==dictionary.end()){
                if(dictionary.size()>=UINT32_MAX)throw std::overflow_error("too many dictionary rows");
                found=dictionary.emplace(row,uint32_t(dictionary.size())).first;
            }
            row_ids[r]=found->second;
        }
        const uint64_t unique=dictionary.size(),dictionary_values=multiply(unique,cols);
        const uint64_t records=multiply(3,sizeof(RouteEstimate));
        uint64_t dictionary_bytes=records;
        for(uint64_t bytes:{dictionary_values,multiply(rows,sizeof(uint32_t)),multiply(unique,sizeof(int64_t)),
                            uint64_t(cols),multiply(rows,sizeof(int64_t))})
            dictionary_bytes=add(dictionary_bytes,bytes);
        PreparedDispatch out;out.rows_=rows;out.cols_=cols;
        out.estimates_={
            {ComputeRoute::Direct,add(direct->preparation().working_set_bytes,records),dispatch_detail::direct_work(work),false},
            {ComputeRoute::Dictionary,dictionary_bytes,add(dictionary_values,rows),false},
            {ComputeRoute::Dense,add(allocation.dense_bytes,records),add(allocation.logical_bytes,rows),false}
        };
        const RouteEstimate* best=nullptr;
        for(auto& candidate:out.estimates_){
            candidate.fits=candidate.working_bytes<=options.max_working_bytes;
            if(candidate.fits&&(!best||
               std::tie(candidate.work_units,candidate.working_bytes,candidate.route)<
               std::tie(best->work_units,best->working_bytes,best->route)))best=&candidate;
        }
        if(!best)throw std::length_error("no execution route fits working-set budget");
        out.route_=best->route;out.working_bytes_=best->working_bytes;
        if(out.route_==ComputeRoute::Direct)out.direct_=std::move(direct);
        else if(out.route_==ComputeRoute::Dense)out.values_=std::move(dense);
        else{
            out.unique_rows_=uint32_t(unique);out.row_ids_=std::move(row_ids);
            out.values_.resize(size_t(dictionary_values));
            for(const auto& entry:dictionary)
                std::copy(entry.first.begin(),entry.first.end(),out.values_.begin()+size_t(entry.second)*cols);
        }
        return out;
    }
    ComputeRoute route() const noexcept{return route_;}
    const std::vector<RouteEstimate>& estimates() const noexcept{return estimates_;}
    uint64_t working_bytes() const noexcept{return working_bytes_;}
    uint32_t rows() const noexcept{return rows_;}
    uint32_t cols() const noexcept{return cols_;}
    std::vector<int64_t> matvec(const std::vector<uint8_t>& x) const{
        if(!rows_||!cols_||x.size()!=cols_)throw std::invalid_argument("invalid dispatch input or moved-from object");
        if(route_==ComputeRoute::Direct)return direct_->matvec(x);
        std::vector<int64_t> output(rows_,0);
        if(route_==ComputeRoute::Dense){
            for(uint32_t r=0;r<rows_;++r)
                for(uint32_t c=0;c<cols_;++c)
                    output[r]+=int64_t(signed_byte(values_[size_t(r)*cols_+c]))*signed_byte(x[c]);
        }else{
            std::vector<int64_t> values(unique_rows_,0);
            for(uint32_t r=0;r<unique_rows_;++r)
                for(uint32_t c=0;c<cols_;++c)
                    values[r]+=int64_t(signed_byte(values_[size_t(r)*cols_+c]))*signed_byte(x[c]);
            for(uint32_t r=0;r<rows_;++r)output[r]=values[row_ids_[r]];
        }
        return output;
    }
};
}
