#pragma once
#include "direct_compute.h"
#include <memory>

namespace nse {
enum class ComputeRoute { Direct, Dictionary, Dense, PageFused };
struct DispatchOptions {
    uint64_t max_working_bytes=UINT64_MAX;
    uint32_t batch_cols=1;
    // Opt-in Phase C.5 fused 4 KiB tile-decode + batched GEMM route.
    // Default false preserves exact 3-route estimates/budgets for legacy callers.
    bool allow_page_fused=false;
    // Opt-in Phase C.6 rho-aware PageFused pricing threshold in permille
    // (e.g., 1500 = 1.5x compression ratio logical_bytes / compressed_bytes).
    // Default 0 disables rho-aware pricing and preserves exact Phase C.5 behavior.
    uint32_t page_fused_min_rho_permille=0;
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
        case ComputeRoute::PageFused:return "page_fused";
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
// estimated GPU time. All enabled candidates are priced before selection. Only
// the selected representation survives prepare; no source pointer is borrowed.
//
// Full plaintext materialization is avoided during candidate evaluation:
// dictionary rows are streamed from 4 KiB decoded tiles (and skipped entirely
// when budget prohibits both Dictionary and Dense under allow_page_fused), and
// a full dense buffer is allocated ONLY if ComputeRoute::Dense is selected.
class PreparedDispatch {
    ComputeRoute route_=ComputeRoute::Dense;
    uint32_t rows_=0,cols_=0,unique_rows_=0,batch_cols_=1;
    uint64_t working_bytes_=0,page_count_=0,compressed_bytes_=0,partials_bytes_saved_=0;
    bool materialized_dense_=false,single_pass_eligible_=false;
    std::vector<RouteEstimate> estimates_;
    std::unique_ptr<PreparedMatvec> direct_;
    std::unique_ptr<PackedMatrix> fused_packed_;
    std::unique_ptr<SharedHuffLutCache> fused_huff_cache_;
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
            batch_cols_=other.batch_cols_;working_bytes_=other.working_bytes_;
            page_count_=other.page_count_;compressed_bytes_=other.compressed_bytes_;
            partials_bytes_saved_=other.partials_bytes_saved_;
            materialized_dense_=other.materialized_dense_;
            single_pass_eligible_=other.single_pass_eligible_;
            estimates_=std::move(other.estimates_);direct_=std::move(other.direct_);
            fused_packed_=std::move(other.fused_packed_);
            fused_huff_cache_=std::move(other.fused_huff_cache_);
            values_=std::move(other.values_);row_ids_=std::move(other.row_ids_);
            other.rows_=0;other.cols_=0;other.unique_rows_=0;other.batch_cols_=1;
            other.working_bytes_=0;other.page_count_=0;other.compressed_bytes_=0;
            other.partials_bytes_saved_=0;other.materialized_dense_=false;
            other.single_pass_eligible_=false;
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
        PackedMatrix owned=source;
        const auto allocation=plan_upload(owned,rows,cols);
        auto direct=std::make_unique<PreparedMatvec>(PreparedMatvec::prepare(owned,rows,cols));
        DirectStats work{};
        {
            const std::vector<uint8_t> zero(cols,0);
            (void)direct->matvec(zero,&work);
        }
        const uint64_t route_count=options.allow_page_fused?4ull:3ull;
        const uint64_t records=multiply(route_count,sizeof(RouteEstimate));
        const uint64_t x_bytes=multiply(cols,K);
        const uint64_t y_bytes=multiply(multiply(rows,sizeof(int64_t)),K);
        const uint64_t dense_bytes=add(add(allocation.logical_bytes,add(x_bytes,y_bytes)),records);
        const uint64_t dict_base=add(add(multiply(rows,sizeof(uint32_t)),add(x_bytes,y_bytes)),records);

        // Stream 4 KiB pages into exact whole-row dictionary without allocating
        // a full uncompressed dense matrix. Under allow_page_fused with tight
        // budgets, abort dictionary accumulation early once neither Dictionary
        // nor Dense can fit, keeping admission working memory O(1) (16 KiB)
        // while still verifying every page's CRC.
        const bool dense_can_fit=dense_bytes<=options.max_working_bytes;
        bool build_dict=!options.allow_page_fused||dense_can_fit||(dict_base<=options.max_working_bytes);
        std::map<std::vector<uint8_t>,uint32_t> dictionary;
        std::vector<uint32_t> row_ids;
        std::vector<uint8_t> row;
        if(build_dict){row_ids.resize(rows);row.resize(cols);}
        uint8_t tile[kPageSize];
        BlockLzDecodeScratch blz_scratch;
        const auto view=owned.view();
        uint32_t current_row=0;
        size_t row_filled=0;
        for(uint64_t page=0;page<view.page_count;++page){
            TileAccess access{};
            if(!access_tile(view,page,access)||!decode_tile_fast_cpu(access,tile,&blz_scratch))
                throw std::invalid_argument("dispatch admission: page structure or CRC rejected");
            if(!build_dict)continue;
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
                    if(options.allow_page_fused&&!dense_can_fit){
                        const uint64_t cur_u=dictionary.size();
                        const uint64_t cur_dict_b=add(dict_base,add(multiply(cur_u,cols),
                            multiply(multiply(cur_u,sizeof(int64_t)),K)));
                        if(cur_dict_b>options.max_working_bytes){
                            build_dict=false;
                            dictionary.clear();
                            std::vector<uint32_t>().swap(row_ids);
                            std::vector<uint8_t>().swap(row);
                            break;
                        }
                    }
                }
            }
        }
        const uint64_t unique=build_dict?dictionary.size():uint64_t(rows);
        const uint64_t dictionary_values=multiply(unique,cols);
        const auto& prep=direct->preparation();
        const uint64_t direct_ws=multiply(prep.workspace_bytes,K);
        const uint64_t direct_bytes=add(add(add(prep.resident_bytes,direct_ws),add(x_bytes,y_bytes)),records);
        uint64_t dictionary_bytes=records;
        for(uint64_t bytes:{dictionary_values,multiply(rows,sizeof(uint32_t)),
                            multiply(multiply(unique,sizeof(int64_t)),K),x_bytes,y_bytes})
            dictionary_bytes=add(dictionary_bytes,bytes);

        uint64_t compressed_bytes=owned.payload.size();
        compressed_bytes=add(compressed_bytes,multiply(owned.models.size(),sizeof(Model)));
        compressed_bytes=add(compressed_bytes,owned.types.size());
        compressed_bytes=add(compressed_bytes,multiply(owned.pages.size(),sizeof(PackedPage)));
        PreparedDispatch out;out.rows_=rows;out.cols_=cols;out.batch_cols_=K;
        out.page_count_=allocation.page_count;out.compressed_bytes_=compressed_bytes;
        out.single_pass_eligible_=is_single_pass_page_contained(rows,cols);
        out.estimates_={
            {ComputeRoute::Direct,direct_bytes,dispatch_detail::direct_work(work,K),false},
            {ComputeRoute::Dictionary,dictionary_bytes,multiply(add(dictionary_values,rows),K),false},
            {ComputeRoute::Dense,dense_bytes,multiply(add(allocation.logical_bytes,rows),K),false}
        };
        if(options.allow_page_fused){
            // Same resident-memory basis as Direct (ephemeral 16 KiB tile+scratch
            // lives on stack/SMEM, not resident VRAM); zero DirectPlan overhead.
            const uint64_t pf_bytes=add(compressed_bytes,add(add(x_bytes,y_bytes),records));
            bool rho_ok=false;
            if(options.page_fused_min_rho_permille>0&&compressed_bytes>0){
                const uint64_t lhs_q=allocation.logical_bytes/compressed_bytes;
                const uint64_t lhs_r=allocation.logical_bytes%compressed_bytes;
                const uint64_t min_q=uint64_t(options.page_fused_min_rho_permille)/1000ull;
                const uint64_t min_r=uint64_t(options.page_fused_min_rho_permille)%1000ull;
                rho_ok=(lhs_q>min_q)||(lhs_q==min_q&&lhs_r*1000ull>=min_r*compressed_bytes);
            }
            const uint64_t pf_decode_cost=rho_ok?compressed_bytes:allocation.logical_bytes;
            const uint64_t pf_work=add(pf_decode_cost,multiply(allocation.logical_bytes,K));
            out.estimates_.push_back({ComputeRoute::PageFused,pf_bytes,pf_work,false});
        }
        const RouteEstimate* best=nullptr;
        for(auto& candidate:out.estimates_){
            candidate.fits=candidate.working_bytes<=options.max_working_bytes;
            if(!build_dict&&(candidate.route==ComputeRoute::Dictionary||candidate.route==ComputeRoute::Dense))
                candidate.fits=false;
            if(candidate.fits&&(!best||
               std::tie(candidate.work_units,candidate.working_bytes,candidate.route)<
               std::tie(best->work_units,best->working_bytes,best->route)))best=&candidate;
        }
        if(!best)throw std::length_error("no execution route fits working-set budget");
        out.route_=best->route;out.working_bytes_=best->working_bytes;
        if(out.route_==ComputeRoute::Direct){
            out.direct_=std::move(direct);
        }else if(out.route_==ComputeRoute::PageFused){
            if(out.single_pass_eligible_){
                out.partials_bytes_saved_=add(
                    multiply(multiply(partial_slots(rows,allocation.page_count),sizeof(int64_t)),K),
                    allocation.page_count);
            }
            out.fused_packed_=std::make_unique<PackedMatrix>(std::move(owned));
            for(size_t m=0;m<out.fused_packed_->models.size()&&m<out.fused_packed_->types.size();++m){
                if(out.fused_packed_->types[m]==kBlockLzModel){
                    auto cache=std::make_unique<SharedHuffLutCache>();
                    if(build_shared_huff_lut_cache(&out.fused_packed_->models[m],*cache)){
                        out.fused_huff_cache_=std::move(cache);
                        break;
                    }
                }
            }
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
    bool single_pass_eligible() const noexcept{return single_pass_eligible_;}
    uint64_t partials_bytes_saved() const noexcept{return partials_bytes_saved_;}
    uint64_t compressed_bytes() const noexcept{return compressed_bytes_;}
    std::vector<int64_t> matvec(const std::vector<uint8_t>& x) const{
        if(!rows_||!cols_||x.size()!=cols_)throw std::invalid_argument("invalid dispatch input or moved-from object");
        if(route_==ComputeRoute::Direct)return direct_->matvec(x);
        if(route_==ComputeRoute::PageFused){
            std::vector<int64_t> output(rows_,0);
            uint8_t tile[kPageSize];
            BlockLzDecodeScratch scratch;
            const auto view=fused_packed_->view();
            const SharedHuffLutCache* hcache=fused_huff_cache_.get();
            for(uint64_t p=0;p<view.page_count;++p){
                TileAccess a{};
                if(!access_tile(view,p,a)||!decode_tile_fast_cpu(a,tile,&scratch,hcache))
                    throw std::runtime_error("page-fused decode failed");
                const uint64_t end=a.address+a.length;
                const uint64_t first_row=a.address/cols_,last_row=(end-1)/cols_;
                for(uint64_t r=first_row;r<=last_row;++r){
                    const uint64_t row_start=r*cols_;
                    const uint64_t lo=row_start>a.address?row_start:a.address;
                    const uint64_t hi=(row_start+cols_)<end?(row_start+cols_):end;
                    const uint8_t* tptr=tile+(lo-a.address);
                    const uint8_t* xptr=x.data()+size_t(lo-row_start);
                    const size_t seg_len=size_t(hi-lo);
                    // Exact int32 segment accumulation: seg_len <= 4096, |a*x| <= 16384 => |sum| <= 2^26 << INT32_MAX.
                    int32_t s0=0,s1=0,s2=0,s3=0;
                    size_t i=0;
                    for(;i+4<=seg_len;i+=4){
                        s0+=int32_t(signed_byte(tptr[i]))*int32_t(signed_byte(xptr[i]));
                        s1+=int32_t(signed_byte(tptr[i+1]))*int32_t(signed_byte(xptr[i+1]));
                        s2+=int32_t(signed_byte(tptr[i+2]))*int32_t(signed_byte(xptr[i+2]));
                        s3+=int32_t(signed_byte(tptr[i+3]))*int32_t(signed_byte(xptr[i+3]));
                    }
                    for(;i<seg_len;++i)s0+=int32_t(signed_byte(tptr[i]))*int32_t(signed_byte(xptr[i]));
                    const int64_t seg_sum=int64_t(s0+s1+s2+s3);
                    if(single_pass_eligible_)output[size_t(r)]=seg_sum;
                    else output[size_t(r)]+=seg_sum;
                }
            }
            return output;
        }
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
        if(route_==ComputeRoute::PageFused){
            uint8_t tile[kPageSize];
            BlockLzDecodeScratch scratch;
            const auto view=fused_packed_->view();
            const SharedHuffLutCache* hcache=fused_huff_cache_.get();
            for(uint64_t p=0;p<view.page_count;++p){
                TileAccess a{};
                if(!access_tile(view,p,a)||!decode_tile_fast_cpu(a,tile,&scratch,hcache))
                    throw std::runtime_error("page-fused gemm decode failed");
                const uint64_t end=a.address+a.length;
                const uint64_t first_row=a.address/cols_,last_row=(end-1)/cols_;
                for(uint64_t r=first_row;r<=last_row;++r){
                    const uint64_t row_start=r*cols_;
                    const uint64_t lo=row_start>a.address?row_start:a.address;
                    const uint64_t hi=(row_start+cols_)<end?(row_start+cols_):end;
                    const uint8_t* tptr=tile+(lo-a.address);
                    const size_t seg_len=size_t(hi-lo);
                    const size_t c0=size_t(lo-row_start);
                    int64_t* yrow=output.data()+size_t(r)*K;
                    uint32_t k0=0;
                    // Exact int32 segment accumulation: seg_len <= 4096, |av*xv| <= 16384 => |sum| <= 2^26 << INT32_MAX.
                    for(;k0+8<=K;k0+=8){
                        int32_t s[8]={0,0,0,0,0,0,0,0};
                        const uint8_t* xr=X.data()+c0*size_t(K)+k0;
                        for(size_t i=0;i<seg_len;++i,xr+=K){
                            const int32_t av=int32_t(signed_byte(tptr[i]));
                            for(int j=0;j<8;++j)s[j]+=av*int32_t(signed_byte(xr[j]));
                        }
                        if(single_pass_eligible_){
                            for(int j=0;j<8;++j)yrow[k0+j]=int64_t(s[j]);
                        }else{
                            for(int j=0;j<8;++j)yrow[k0+j]+=int64_t(s[j]);
                        }
                    }
                    for(;k0+4<=K;k0+=4){
                        int32_t s[4]={0,0,0,0};
                        const uint8_t* xr=X.data()+c0*size_t(K)+k0;
                        for(size_t i=0;i<seg_len;++i,xr+=K){
                            const int32_t av=int32_t(signed_byte(tptr[i]));
                            for(int j=0;j<4;++j)s[j]+=av*int32_t(signed_byte(xr[j]));
                        }
                        if(single_pass_eligible_){
                            for(int j=0;j<4;++j)yrow[k0+j]=int64_t(s[j]);
                        }else{
                            for(int j=0;j<4;++j)yrow[k0+j]+=int64_t(s[j]);
                        }
                    }
                    for(;k0<K;++k0){
                        int32_t s0=0;
                        const uint8_t* xr=X.data()+c0*size_t(K)+k0;
                        for(size_t i=0;i<seg_len;++i,xr+=K)
                            s0+=int32_t(signed_byte(tptr[i]))*int32_t(signed_byte(xr[0]));
                        if(single_pass_eligible_)yrow[k0]=int64_t(s0);
                        else yrow[k0]+=int64_t(s0);
                    }
                }
            }
            return output;
        }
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
