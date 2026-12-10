#pragma once
#include "direct_compute.h"
#include <memory>

namespace nse {
enum class ComputeRoute { Direct, Dictionary, Dense };
struct DispatchOptions {
    uint64_t max_working_bytes=UINT64_MAX;
    uint32_t batch_cols=1;
};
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
inline uint64_t direct_work(const DirectStats& s,uint32_t batch_cols=1){
    uint64_t per_col=s.prefix_elements;
    for(uint64_t n:{multiply(2,s.interval_sums),s.coefficient_macs,s.correction_macs,
                    s.fallback_macs,s.partials,s.collect_reads})
        per_col=add(per_col,n);
    // Fallback page decode happens once per batched GEMM call, not per column.
    return add(multiply(per_col,batch_cols),s.decoded_bytes);
}
}

// Exact CPU simulation, with an explicit deterministic work proxy rather than
// estimated GPU time. All three candidates are priced before selection. Only
// the selected representation survives prepare; no source pointer is borrowed.
//
// Full plaintext materialization is avoided during candidate evaluation:
// dictionary rows are streamed from 4 KiB decoded tiles, and a full dense
// buffer is allocated ONLY if ComputeRoute::Dense is actually selected.
class PreparedDispatch {
    ComputeRoute route_=ComputeRoute::Dense;
    uint32_t rows_=0,cols_=0,unique_rows_=0;
    uint64_t working_bytes_=0;
    bool materialized_dense_=false;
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
            working_bytes_=other.working_bytes_;materialized_dense_=other.materialized_dense_;
            estimates_=std::move(other.estimates_);direct_=std::move(other.direct_);
            values_=std::move(other.values_);row_ids_=std::move(other.row_ids_);
            other.rows_=0;other.cols_=0;other.unique_rows_=0;other.working_bytes_=0;
            other.materialized_dense_=false;
        }
        return *this;
    }
    static PreparedDispatch prepare(const PackedMatrix& source,uint32_t rows,uint32_t cols,
                                    DispatchOptions options={}){
        using dispatch_detail::add;
        using dispatch_detail::multiply;
        if(!options.batch_cols)throw std::invalid_argument("zero dispatch batch width");
        const uint32_t K=options.batch_cols;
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
        // Stream 4 KiB pages into exact whole-row dictionary without allocating
        // a full uncompressed dense matrix. Every page CRC is checked before
        // any representation can be selected.
        std::map<std::vector<uint8_t>,uint32_t> dictionary;
        std::vector<uint32_t> row_ids(rows);
        std::vector<uint8_t> row(cols);
        uint8_t tile[kPageSize];
        const auto view=owned.view();
        uint32_t current_row=0;
        size_t row_filled=0;
        for(uint64_t page=0;page<view.page_count;++page){
            TileAccess access{};
            if(!access_tile(view,page,access)||!decode_tile_fast_cpu(access,tile))
                throw std::invalid_argument("dispatch admission: page structure or CRC rejected");
            size_t pos=0;
            while(pos<access.length){
                const size_t take=std::min<size_t>(access.length-pos,cols-row_filled);
                std::copy_n(tile+pos,take,row.data()+row_filled);
                pos+=take;row_filled+=take;
                if(row_filled==cols){
                    auto found=dictionary.find(row);
                    if(found==dictionary.end()){
                        if(dictionary.size()>=UINT32_MAX)throw std::overflow_error("too many dictionary rows");
                        found=dictionary.emplace(row,uint32_t(dictionary.size())).first;
                    }
                    row_ids[current_row++]=found->second;
                    row_filled=0;
                }
            }
        }
        const uint64_t unique=dictionary.size(),dictionary_values=multiply(unique,cols);
        const uint64_t records=multiply(3,sizeof(RouteEstimate));
        const uint64_t x_bytes=multiply(cols,K);
        const uint64_t y_bytes=multiply(multiply(rows,sizeof(int64_t)),K);
        const auto& prep=direct->preparation();
        const uint64_t direct_ws=multiply(prep.workspace_bytes,K);
        const uint64_t direct_bytes=add(add(add(prep.resident_bytes,direct_ws),add(x_bytes,y_bytes)),records);
        uint64_t dictionary_bytes=records;
        for(uint64_t bytes:{dictionary_values,multiply(rows,sizeof(uint32_t)),
                            multiply(multiply(unique,sizeof(int64_t)),K),x_bytes,y_bytes})
            dictionary_bytes=add(dictionary_bytes,bytes);
        const uint64_t dense_bytes=add(add(allocation.logical_bytes,add(x_bytes,y_bytes)),records);
        PreparedDispatch out;out.rows_=rows;out.cols_=cols;
        out.estimates_={
            {ComputeRoute::Direct,direct_bytes,dispatch_detail::direct_work(work,K),false},
            {ComputeRoute::Dictionary,dictionary_bytes,multiply(add(dictionary_values,rows),K),false},
            {ComputeRoute::Dense,dense_bytes,multiply(add(allocation.logical_bytes,rows),K),false}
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
        if(out.route_==ComputeRoute::Direct){
            out.direct_=std::move(direct);
        }else if(out.route_==ComputeRoute::Dense){
            // Materialize dense matrix ONLY when Dense is actually selected,
            // reusing the already-decoded dictionary rows without re-decoding pages.
            std::vector<const std::vector<uint8_t>*> by_id(size_t(unique),nullptr);
            for(const auto& entry:dictionary)by_id[entry.second]=&entry.first;
            out.values_.resize(size_t(allocation.logical_bytes));
            for(uint32_t r=0;r<rows;++r){
                const auto& src=*by_id[row_ids[r]];
                std::copy(src.begin(),src.end(),out.values_.begin()+size_t(r)*cols);
            }
            out.materialized_dense_=true;
        }else{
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
    bool materialized_dense() const noexcept{return materialized_dense_;}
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
    // Exact signed-INT8 x signed-INT8 -> INT64 batched GEMM across all routes.
    // X is row-major (cols x batch_cols); Y is row-major (rows x batch_cols).
    std::vector<int64_t> gemm(const std::vector<uint8_t>& X,uint32_t batch_cols) const{
        using dispatch_detail::multiply;
        if(!rows_||!cols_||!batch_cols)throw std::invalid_argument("invalid dispatch gemm input or moved-from object");
        const uint64_t x_elems=multiply(cols_,batch_cols);
        if(X.size()!=x_elems)throw std::invalid_argument("dispatch gemm input shape mismatch");
        if(batch_cols==1)return matvec(X);
        if(route_==ComputeRoute::Direct)return direct_->gemm(X,batch_cols);
        const uint64_t y_elems=multiply(rows_,batch_cols);
        if(y_elems>SIZE_MAX/sizeof(int64_t))throw std::overflow_error("dispatch gemm output exceeds addressable size");
        const uint32_t K=batch_cols;
        std::vector<int64_t> output(size_t(y_elems),0);
        if(route_==ComputeRoute::Dense){
            for(uint32_t r=0;r<rows_;++r){
                int64_t* yrow=output.data()+size_t(r)*K;
                const uint8_t* arow=values_.data()+size_t(r)*cols_;
                for(uint32_t c=0;c<cols_;++c){
                    const int64_t av=signed_byte(arow[c]);
                    const uint8_t* xrow=X.data()+size_t(c)*K;
                    for(uint32_t k=0;k<K;++k)yrow[k]+=av*signed_byte(xrow[k]);
                }
            }
        }else{
            const uint64_t u_elems=multiply(unique_rows_,K);
            if(u_elems>SIZE_MAX/sizeof(int64_t))throw std::overflow_error("dispatch dictionary output exceeds addressable size");
            std::vector<int64_t> values(size_t(u_elems),0);
            for(uint32_t r=0;r<unique_rows_;++r){
                int64_t* vrow=values.data()+size_t(r)*K;
                const uint8_t* arow=values_.data()+size_t(r)*cols_;
                for(uint32_t c=0;c<cols_;++c){
                    const int64_t av=signed_byte(arow[c]);
                    const uint8_t* xrow=X.data()+size_t(c)*K;
                    for(uint32_t k=0;k<K;++k)vrow[k]+=av*signed_byte(xrow[k]);
                }
            }
            for(uint32_t r=0;r<rows_;++r){
                const int64_t* vrow=values.data()+size_t(row_ids_[r])*K;
                std::copy_n(vrow,K,output.data()+size_t(r)*K);
            }
        }
        return output;
    }
};
}
