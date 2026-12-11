#pragma once
#include "bit_program.h"
#include "page_compute.h"
#include <array>
#include <map>
#include <tuple>

namespace nse {
// Logical array sizes / algorithmic work, not allocator capacity, instruction
// counts, memory-controller traffic, elapsed time, or a GPU performance model.
struct PreparationStats {
    uint64_t verified_bytes=0, verified_pages=0;
    uint64_t direct_pages=0, fallback_pages=0, programs=0, queries=0, corrections=0;
    uint64_t query_index_bytes=0, query_runs=0;
    uint64_t packed_bytes=0, resident_bytes=0, workspace_bytes=0;
    uint64_t working_set_bytes=0, dense_working_set_bytes=0;
};
struct DirectStats {
    uint64_t prefix_elements=0, interval_sums=0, coefficient_macs=0;
    uint64_t correction_macs=0, fallback_macs=0, decoded_bytes=0;
    uint64_t partials=0, collect_reads=0, dense_macs=0, crc_bytes=0;
};

// Private owning immutable snapshot. Admission copies all arrays and verifies
// every page's structure and CRC before returning the prepared object. A caller
// must not mutate the source concurrently with prepare. Later source mutation
// is harmless: no borrowed source pointer is retained.
//
// Hot execution trusts this snapshot's memory integrity. It does NOT detect a
// later hardware bit flip or malicious memory write; use the existing checked
// matvec APIs when per-call CRC is required. This is a CPU functional reference,
// not a device object, CUDA kernel, serialized format or live OS adapter.
class PreparedMatvec {
    static constexpr uint32_t fallback=UINT32_MAX;
    struct Correction { uint16_t offset; int16_t delta; };
    struct PagePlan { uint64_t correction_begin; uint32_t correction_count,program; };
    struct QueryRun { uint64_t end; uint32_t query,reserved; };
    struct Query {
        uint32_t program,phase,begin,end;
        bool operator<(const Query& q) const {
            return std::tie(program,phase,begin,end)<std::tie(q.program,q.phase,q.begin,q.end);
        }
    };
    static_assert(sizeof(Correction)==4,"direct correction ABI");
    static_assert(sizeof(PagePlan)==16,"direct page plan ABI");
    static_assert(sizeof(QueryRun)==16,"direct query run ABI");
    static_assert(sizeof(Query)==16,"direct query ABI");
    PackedMatrix snapshot_;
    uint32_t rows_=0,cols_=0;
    bool needs_prefix_=false,needs_collection_=true;
    std::vector<BitProgram> programs_;
    std::vector<PagePlan> pages_;
    std::vector<Query> queries_;
    std::vector<uint32_t> segment_queries_;
    std::vector<QueryRun> query_runs_;
    std::vector<Correction> corrections_;
    PreparationStats preparation_;

    PreparedMatvec()=default;
    static uint32_t program_period(const BitProgram& p){
        for(uint32_t j=kPageBits;j;--j)if(p.mask&(1u<<(j-1)))return 1u<<j;
        return 1;
    }
    template<class T> static uint64_t array_bytes(const std::vector<T>& v){
        if(v.size()>UINT64_MAX/sizeof(T))throw std::overflow_error("direct array byte overflow");
        return uint64_t(v.size())*sizeof(T);
    }
    static uint64_t int64_bytes(uint64_t count){
        if(count>SIZE_MAX/sizeof(int64_t))throw std::overflow_error("direct workspace exceeds addressable size");
        return count*sizeof(int64_t);
    }
    static uint64_t checked_mul(uint64_t a,uint64_t b){
        if(a&&b>UINT64_MAX/a)throw std::overflow_error("direct batch count overflow");
        return a*b;
    }
    // Used only on this object's already-validated, privately owned snapshot.
    static bool decode_trusted(const TileAccess& a,uint8_t* tile){
        if(a.meta.mode==kRaw){
            for(uint32_t i=0;i<a.length;++i)tile[i]=a.payload[i];
            return true;
        }
        if(a.type==kBlockLzModel)return decode_block_lz_body(a.payload,a.meta,tile,a.length,static_cast<BlockLzDecodeScratch*>(nullptr),a.model);
        if(a.type==kEntropyModel)return decode_page_body(*a.model,a.payload,a.meta,tile,a.length);
        PageHead heads[kBits];
        for(uint32_t b=0;b<kBits;++b)heads[b]=make_page_head(*a.model,b,a.address);
        for(uint32_t i=0;i<a.length;++i)tile[i]=predict_page(heads,i);
        return apply_coordinate_residual(a.payload,a.meta,tile,a.length);
    }
    int64_t evaluate(const Query& q,const std::vector<int64_t>& prefix,DirectStats& work) const {
        const BitProgram& p=programs_[q.program];
        int64_t value=0;
        if(p.constant){
            value=int64_t(p.constant)*(prefix[q.end]-prefix[q.begin]);
            ++work.interval_sums;++work.coefficient_macs;
        }
        // phase + column preserves all carries in the absolute byte address.
        // Each on-run is a real prefix interval query, counted individually.
        const uint64_t first=uint64_t(q.phase)+q.begin,last=uint64_t(q.phase)+q.end;
        for(uint32_t bit=0;bit<kPageBits;++bit)if(p.coefficient[bit]){
            const uint64_t half=uint64_t(1)<<bit,period=2*half;
            int64_t sum=0;
            for(uint64_t at=(first/period)*period+half;at<last;at+=period){
                const uint64_t lo=std::max(first,at),hi=std::min(last,at+half);
                if(lo<hi){
                    sum+=prefix[size_t(hi-q.phase)]-prefix[size_t(lo-q.phase)];
                    ++work.interval_sums;
                }
            }
            value+=int64_t(p.coefficient[bit])*sum;++work.coefficient_macs;
        }
        return value;
    }
    void evaluate_batch(const Query& q,const std::vector<int64_t>& prefix,uint32_t K,
                        int64_t* out_row,std::vector<int64_t>& sum_buf,DirectStats& work) const {
        const BitProgram& p=programs_[q.program];
        if(p.constant){
            const int64_t c=p.constant;
            const int64_t* pb=prefix.data()+size_t(q.begin)*K;
            const int64_t* pe=prefix.data()+size_t(q.end)*K;
            for(uint32_t k=0;k<K;++k)out_row[k]=c*(pe[k]-pb[k]);
            work.interval_sums+=K;work.coefficient_macs+=K;
        }else{
            for(uint32_t k=0;k<K;++k)out_row[k]=0;
        }
        const uint64_t first=uint64_t(q.phase)+q.begin,last=uint64_t(q.phase)+q.end;
        for(uint32_t bit=0;bit<kPageBits;++bit)if(p.coefficient[bit]){
            const uint64_t half=uint64_t(1)<<bit,period=2*half;
            std::fill(sum_buf.begin(),sum_buf.end(),0);
            for(uint64_t at=(first/period)*period+half;at<last;at+=period){
                const uint64_t lo=std::max(first,at),hi=std::min(last,at+half);
                if(lo<hi){
                    const int64_t* plo=prefix.data()+size_t(lo-q.phase)*K;
                    const int64_t* phi=prefix.data()+size_t(hi-q.phase)*K;
                    for(uint32_t k=0;k<K;++k)sum_buf[k]+=phi[k]-plo[k];
                    work.interval_sums+=K;
                }
            }
            const int64_t c=p.coefficient[bit];
            for(uint32_t k=0;k<K;++k)out_row[k]+=c*sum_buf[k];
            work.coefficient_macs+=K;
        }
    }
public:
    PreparedMatvec(const PreparedMatvec&)=delete;
    PreparedMatvec& operator=(const PreparedMatvec&)=delete;
    PreparedMatvec(PreparedMatvec&& other) noexcept{*this=std::move(other);}
    PreparedMatvec& operator=(PreparedMatvec&& other) noexcept{
        if(this!=&other){
            snapshot_=std::move(other.snapshot_);programs_=std::move(other.programs_);
            pages_=std::move(other.pages_);queries_=std::move(other.queries_);
            segment_queries_=std::move(other.segment_queries_);query_runs_=std::move(other.query_runs_);
            corrections_=std::move(other.corrections_);preparation_=other.preparation_;
            rows_=other.rows_;cols_=other.cols_;needs_prefix_=other.needs_prefix_;
            needs_collection_=other.needs_collection_;other.rows_=0;other.cols_=0;
        }
        return *this;
    }

    static PreparedMatvec prepare(const PackedMatrix& source,uint32_t rows,uint32_t cols){
        // Validate before allocating a duplicate, then validate the owned copy.
        // Concurrent mutation of source is outside the C++ caller contract.
        (void)plan_upload(source,rows,cols);
        PreparedMatvec out;out.snapshot_=source;out.rows_=rows;out.cols_=cols;
        const auto allocation=plan_upload(out.snapshot_,rows,cols);
        const auto v=out.snapshot_.view();
        const auto shared=plan_page_shared(allocation,rows);
        (void)int64_bytes(uint64_t(cols)+1);
        out.pages_.reserve(size_t(v.page_count));
        std::map<std::array<int16_t,kPageBits+1>,uint32_t> program_ids;
        std::map<Query,uint32_t> query_ids;
        uint8_t tile[kPageSize];
        for(uint64_t page=0;page<v.page_count;++page){
            TileAccess a{};
            if(!access_tile(v,page,a)||!decode_tile_fast_cpu(a,tile))
                throw std::invalid_argument("prepared admission: page structure or CRC rejected");
            out.preparation_.verified_bytes+=a.length;++out.preparation_.verified_pages;
            PagePlan plan{uint64_t(out.corrections_.size()),0,fallback};
            BitProgram program{};
            if(a.meta.mode==kNeural&&a.type==kCoordinateModel&&
               compile_bit_program(*a.model,a.address,program)){
                std::array<int16_t,kPageBits+1> key{};key[0]=program.constant;
                for(uint32_t j=0;j<kPageBits;++j)key[j+1]=program.coefficient[j];
                auto found=program_ids.find(key);
                if(found==program_ids.end()){
                    if(out.programs_.size()>=fallback)throw std::overflow_error("too many direct programs");
                    const uint32_t id=uint32_t(out.programs_.size());
                    out.programs_.push_back(program);found=program_ids.emplace(key,id).first;
                }
                plan.program=found->second;++out.preparation_.direct_pages;
                for(uint32_t i=0;i<a.length;++i){
                    // XOR is not arithmetic addition. Compute an exact signed
                    // value difference, including crossings of the sign bit.
                    const int delta=signed_byte(tile[i])-eval_bit_program(program,i);
                    if(delta){
                        out.corrections_.push_back({uint16_t(i),int16_t(delta)});
                        ++plan.correction_count;
                    }
                }
            }else ++out.preparation_.fallback_pages;
            const uint64_t end=a.address+a.length;
            for(uint64_t row=a.address/cols;row<=(end-1)/cols;++row){
                const uint64_t start=row*cols,lo=std::max(start,a.address),hi=std::min(start+cols,end);
                uint32_t id=fallback;
                if(plan.program!=fallback){
                    const auto& p=out.programs_[plan.program];
                    const Query query{plan.program,uint32_t(start%program_period(p)),uint32_t(lo-start),uint32_t(hi-start)};
                    auto found=query_ids.find(query);
                    if(found==query_ids.end()){
                        if(out.queries_.size()>=fallback)throw std::overflow_error("too many direct queries");
                        const uint32_t next=uint32_t(out.queries_.size());
                        out.queries_.push_back(query);found=query_ids.emplace(query,next).first;
                    }
                    id=found->second;out.needs_prefix_=out.needs_prefix_||p.constant||p.mask;
                }
                out.segment_queries_.push_back(id);
            }
            out.pages_.push_back(plan);
        }
        // Every row intersects at least one page. Equality proves that every
        // row has exactly one segment, so page jobs own distinct final outputs.
        out.needs_collection_=out.segment_queries_.size()!=rows;
        // Two exact encodings of the same query-id sequence. Run encoding is
        // selected only when strictly smaller, including all run metadata.
        size_t runs=0;
        for(size_t i=0;i<out.segment_queries_.size();++i)
            if(!i||out.segment_queries_[i]!=out.segment_queries_[i-1])++runs;
        if(runs<=(SIZE_MAX/sizeof(QueryRun))&&uint64_t(runs)*sizeof(QueryRun)<array_bytes(out.segment_queries_)){
            out.query_runs_.reserve(runs);
            for(size_t i=0;i<out.segment_queries_.size();++i){
                const auto q=out.segment_queries_[i];
                if(out.query_runs_.empty()||out.query_runs_.back().query!=q)
                    out.query_runs_.push_back({uint64_t(i)+1,q,0});
                else out.query_runs_.back().end=uint64_t(i)+1;
            }
            std::vector<uint32_t>().swap(out.segment_queries_);
        }
        auto& info=out.preparation_;
        info.programs=out.programs_.size();info.queries=out.queries_.size();info.corrections=out.corrections_.size();
        info.query_index_bytes=checked_byte_add(array_bytes(out.segment_queries_),array_bytes(out.query_runs_));
        info.query_runs=out.query_runs_.size();
        info.packed_bytes=allocation.packed_bytes;info.dense_working_set_bytes=allocation.dense_bytes;
        info.resident_bytes=allocation.packed_bytes;
        for(uint64_t bytes:{array_bytes(out.programs_),array_bytes(out.pages_),array_bytes(out.queries_),
                            info.query_index_bytes,array_bytes(out.corrections_)})
            info.resident_bytes=checked_byte_add(info.resident_bytes,bytes);
        info.workspace_bytes=checked_byte_add(int64_bytes(out.queries_.size()),out.needs_collection_?shared.partial_bytes:0);
        if(out.needs_prefix_)info.workspace_bytes=checked_byte_add(info.workspace_bytes,int64_bytes(uint64_t(cols)+1));
        info.working_set_bytes=checked_byte_add(checked_byte_add(info.resident_bytes,info.workspace_bytes),
                                              checked_byte_add(allocation.vector_bytes,allocation.output_bytes));
        return out;
    }
    const PreparationStats& preparation() const noexcept{return preparation_;}
    uint32_t rows() const noexcept{return rows_;}
    uint32_t cols() const noexcept{return cols_;}

    // Every call builds summaries of this call's vector. Query results are
    // shared across equal row/page patterns within the call, never across x's.
    // All temporaries are call-local, permitting concurrent const executions.
    std::vector<int64_t> matvec(const std::vector<uint8_t>& x,DirectStats* stats=nullptr) const {
        if(!rows_||!cols_||pages_.empty()||x.size()!=cols_)
            throw std::invalid_argument("invalid prepared matvec input or moved-from object");
        DirectStats work{};work.dense_macs=snapshot_.logical_bytes;
        std::vector<int64_t> prefix;
        if(needs_prefix_){
            prefix.resize(size_t(uint64_t(cols_)+1),0);
            for(uint32_t i=0;i<cols_;++i)prefix[size_t(i)+1]=prefix[i]+signed_byte(x[i]);
            work.prefix_elements=cols_;
        }
        std::vector<int64_t> query_values(queries_.size());
        for(size_t i=0;i<queries_.size();++i)query_values[i]=evaluate(queries_[i],prefix,work);
        const auto v=snapshot_.view();
        std::vector<int64_t> partials(needs_collection_?size_t(partial_slots(rows_,v.page_count)):0,0);
        std::vector<int64_t> y(rows_,0);
        uint8_t tile[kPageSize];size_t segment=0,run=0;
        for(uint64_t page=0;page<v.page_count;++page){
            TileAccess a{};
            if(!access_tile(v,page,a))throw std::logic_error("prepared descriptor invariant broken");
            const auto& plan=pages_[size_t(page)];
            if(plan.program==fallback){
                if(!decode_trusted(a,tile))throw std::logic_error("prepared decode invariant broken");
                work.decoded_bytes+=a.length;
            }
            uint64_t correction=plan.correction_begin;
            const uint64_t correction_end=correction+plan.correction_count,end=a.address+a.length;
            for(uint64_t row=a.address/cols_;row<=(end-1)/cols_;++row,++segment){
                const uint64_t start=row*cols_,lo=std::max(start,a.address),hi=std::min(start+cols_,end);
                int64_t value=0;
                if(plan.program!=fallback){
                    uint32_t query;
                    if(query_runs_.empty())query=segment_queries_[segment];
                    else{
                        while(segment>=query_runs_[run].end)++run;
                        query=query_runs_[run].query;
                    }
                    value=query_values[query];
                    while(correction<correction_end&&corrections_[size_t(correction)].offset<hi-a.address){
                        const auto c=corrections_[size_t(correction++)];
                        value+=int64_t(c.delta)*signed_byte(x[size_t(a.address+c.offset-start)]);
                        ++work.correction_macs;
                    }
                }else{
                    for(uint64_t at=lo;at<hi;++at)
                        value+=int64_t(signed_byte(tile[at-a.address]))*signed_byte(x[size_t(at-start)]);
                    work.fallback_macs+=hi-lo;
                }
                if(needs_collection_)partials[size_t(partial_index(row,page))]=value;
                else y[size_t(row)]=value;
                ++work.partials;
            }
        }
        if(needs_collection_)for(uint64_t row=0;row<rows_;++row){
            const uint64_t start=row*cols_,end=start+cols_;
            for(uint64_t page=start/kPageSize;page<=(end-1)/kPageSize;++page){
                y[size_t(row)]+=partials[size_t(partial_index(row,page))];++work.collect_reads;
            }
        }
        if(stats)*stats=work;
        return y;
    }

    // Exact signed-INT8 x signed-INT8 -> INT64 batched GEMM: Y = A * X.
    // X is row-major (cols x batch_cols); Y is row-major (rows x batch_cols).
    // Direct pages share prefix-interval scans and query evaluations across all
    // batch columns; fallback pages are decoded ONCE and fused across all K
    // columns (amortizing decode cost by 1/K).
    std::vector<int64_t> gemm(const std::vector<uint8_t>& X,uint32_t batch_cols,DirectStats* stats=nullptr) const {
        if(!rows_||!cols_||pages_.empty()||!batch_cols)
            throw std::invalid_argument("invalid prepared gemm input or moved-from object");
        const uint64_t x_elems=checked_mul(cols_,batch_cols);
        if(X.size()!=x_elems)throw std::invalid_argument("prepared gemm input shape mismatch");
        if(batch_cols==1)return matvec(X,stats);
        const uint64_t y_elems=checked_mul(rows_,batch_cols);
        (void)int64_bytes(y_elems);
        DirectStats work{};work.dense_macs=checked_mul(snapshot_.logical_bytes,batch_cols);
        const uint32_t K=batch_cols;
        std::vector<int64_t> prefix;
        if(needs_prefix_){
            const uint64_t p_elems=checked_mul(uint64_t(cols_)+1,K);
            (void)int64_bytes(p_elems);
            prefix.resize(size_t(p_elems),0);
            for(uint32_t c=0;c<cols_;++c){
                const int64_t* prev=prefix.data()+size_t(c)*K;
                int64_t* curr=prefix.data()+size_t(c+1)*K;
                const uint8_t* xrow=X.data()+size_t(c)*K;
                for(uint32_t k=0;k<K;++k)curr[k]=prev[k]+signed_byte(xrow[k]);
            }
            work.prefix_elements=x_elems;
        }
        const uint64_t q_elems=checked_mul(queries_.size(),K);
        (void)int64_bytes(q_elems);
        std::vector<int64_t> query_values(size_t(q_elems),0);
        std::vector<int64_t> sum_buf(K,0);
        for(size_t i=0;i<queries_.size();++i)
            evaluate_batch(queries_[i],prefix,K,query_values.data()+i*K,sum_buf,work);
        const auto v=snapshot_.view();
        const uint64_t pslots=needs_collection_?partial_slots(rows_,v.page_count):0;
        const uint64_t part_elems=checked_mul(pslots,K);
        (void)int64_bytes(part_elems);
        std::vector<int64_t> partials(size_t(part_elems),0);
        std::vector<int64_t> Y(size_t(y_elems),0);
        uint8_t tile[kPageSize];size_t segment=0,run=0;
        for(uint64_t page=0;page<v.page_count;++page){
            TileAccess a{};
            if(!access_tile(v,page,a))throw std::logic_error("prepared descriptor invariant broken");
            const auto& plan=pages_[size_t(page)];
            if(plan.program==fallback){
                if(!decode_trusted(a,tile))throw std::logic_error("prepared decode invariant broken");
                work.decoded_bytes+=a.length;
            }
            uint64_t correction=plan.correction_begin;
            const uint64_t correction_end=correction+plan.correction_count,end=a.address+a.length;
            for(uint64_t row=a.address/cols_;row<=(end-1)/cols_;++row,++segment){
                const uint64_t start=row*cols_,lo=std::max(start,a.address),hi=std::min(start+cols_,end);
                int64_t* dst=needs_collection_?(partials.data()+size_t(partial_index(row,page))*K)
                                              :(Y.data()+size_t(row)*K);
                if(plan.program!=fallback){
                    uint32_t query;
                    if(query_runs_.empty())query=segment_queries_[segment];
                    else{
                        while(segment>=query_runs_[run].end)++run;
                        query=query_runs_[run].query;
                    }
                    const int64_t* qv=query_values.data()+size_t(query)*K;
                    for(uint32_t k=0;k<K;++k)dst[k]=qv[k];
                    while(correction<correction_end&&corrections_[size_t(correction)].offset<hi-a.address){
                        const auto c=corrections_[size_t(correction++)];
                        const int64_t d=c.delta;
                        const uint8_t* xrow=X.data()+size_t(a.address+c.offset-start)*K;
                        for(uint32_t k=0;k<K;++k)dst[k]+=d*signed_byte(xrow[k]);
                        work.correction_macs+=K;
                    }
                }else{
                    for(uint32_t k=0;k<K;++k)dst[k]=0;
                    for(uint64_t at=lo;at<hi;++at){
                        const int64_t av=signed_byte(tile[at-a.address]);
                        const uint8_t* xrow=X.data()+size_t(at-start)*K;
                        for(uint32_t k=0;k<K;++k)dst[k]+=av*signed_byte(xrow[k]);
                    }
                    work.fallback_macs+=(hi-lo)*uint64_t(K);
                }
                work.partials+=K;
            }
        }
        if(needs_collection_)for(uint64_t row=0;row<rows_;++row){
            const uint64_t start=row*cols_,end=start+cols_;
            int64_t* yrow=Y.data()+size_t(row)*K;
            for(uint64_t page=start/kPageSize;page<=(end-1)/kPageSize;++page){
                const int64_t* prow=partials.data()+size_t(partial_index(row,page))*K;
                for(uint32_t k=0;k<K;++k)yrow[k]+=prow[k];
                work.collect_reads+=K;
            }
        }
        if(stats)*stats=work;
        return Y;
    }
};
}
