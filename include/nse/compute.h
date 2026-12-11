#pragma once
#include "block_lz.h"
#include "coordinate.h"
#include <cstddef>
#include <vector>
#ifdef __CUDACC__
#define NSE_COMPUTE_HD __host__ __device__
#else
#define NSE_COMPUTE_HD
#endif
namespace nse {
// In-memory upload ABI only; never serialize native structs on disk.
struct PackedPage {
    uint64_t offset; // relative to beginning of packed payload
    uint32_t size, selector, crc, reserved;
};
static_assert(sizeof(PackedPage)==24,"PackedPage ABI");
struct PackedView {
    const uint8_t* payload;
    const PackedPage* pages;
    const Model* models;
    const uint8_t* types;
    uint64_t payload_bytes, logical_bytes, page_count;
    uint32_t model_count;
};
// Owning CPU staging representation. Its view is invalidated on mutation/move.
struct PackedMatrix {
    std::vector<uint8_t> payload;
    std::vector<PackedPage> pages;
    std::vector<Model> models;
    std::vector<uint8_t> types;
    uint64_t logical_bytes=0;
    PackedView view() const {
        if(models.size()>8||types.size()!=models.size())throw std::invalid_argument("invalid model bank");
        return {payload.data(),pages.data(),models.data(),types.data(),
                payload.size(),logical_bytes,pages.size(),uint32_t(models.size())};
    }
};
// Signed int8 is represented by its 8-bit two's-complement wire byte.
// Explicit sign extension avoids implementation-defined unsigned-to-signed casts.
NSE_COMPUTE_HD inline int signed_byte(uint8_t v){return v<128?int(v):int(v)-256;}
NSE_COMPUTE_HD inline bool valid_packed_view(const PackedView& v,uint32_t rows,uint32_t cols){
    if(!rows||!cols||v.logical_bytes!=uint64_t(rows)*cols)return false;
    const uint64_t p=v.logical_bytes/kPageSize+(v.logical_bytes%kPageSize!=0);
    return v.page_count==p&&p<=SIZE_MAX/sizeof(PackedPage)&&v.logical_bytes<=SIZE_MAX&&
           v.payload_bytes<=v.logical_bytes&&v.payload_bytes<=SIZE_MAX&&
           v.pages&&(!v.payload_bytes||v.payload)&&v.model_count<=8&&
           (!v.model_count||(v.models&&v.types));
}
// Phase C.6: necessary and sufficient O(1) check that every matrix row lies
// strictly within a single 4 KiB page (zero row straddling across pages).
NSE_COMPUTE_HD inline bool is_single_pass_page_contained(uint32_t rows,uint32_t cols) noexcept{
    if(!rows||!cols||cols>kPageSize)return false;
    const uint64_t logical=uint64_t(rows)*cols;
    return logical<=kPageSize||(kPageSize%cols)==0u;
}
#ifdef NSE_ENABLE_CUDA
constexpr bool kHasCudaBackend=true;
bool gemm_page_shared_single_pass_device(PackedView v,const uint8_t* X,uint32_t rows,
                                         uint32_t cols,uint32_t batch_cols,int64_t* out,
                                         uint8_t* row_status,void* cuda_stream=nullptr);
#else
constexpr bool kHasCudaBackend=false;
inline bool gemm_page_shared_single_pass_device(PackedView,const uint8_t*,uint32_t,
                                                uint32_t,uint32_t,int64_t*,uint8_t*,
                                                void* =nullptr) noexcept{return false;}
#endif
struct TileAccess {
    const uint8_t* payload;
    const Model* model;
    PageMeta meta;
    uint64_t address;
    uint32_t length;
    uint8_t type;
};
// Validate the descriptor before computing a pointer or reading any bytes.
// Caller provides arrays with the lengths declared in the view.
NSE_COMPUTE_HD inline bool access_tile(const PackedView& v,uint64_t page,TileAccess& a){
    if(page>=v.page_count||page>=v.logical_bytes/kPageSize+(v.logical_bytes%kPageSize!=0))return false;
    const PackedPage d=v.pages[page];
    const uint64_t at=page*kPageSize,left=v.logical_bytes-at;
    const uint32_t n=left<kPageSize?uint32_t(left):kPageSize;
    if(d.reserved||d.offset>v.payload_bytes||d.size>v.payload_bytes-d.offset||
       d.size>n||d.selector>v.model_count||(d.size&&!v.payload))return false;
    a.payload=d.size?v.payload+d.offset:nullptr;
    a.address=at;a.length=n;a.meta={d.size,d.selector?kNeural:kRaw,d.crc};
    a.model=nullptr;a.type=kEntropyModel;
    if(!d.selector)return d.size==n;
    a.type=v.types[d.selector-1];a.model=v.models+d.selector-1;
    if(a.type==kEntropyModel)return d.size>=4&&d.size<n;
    if(a.type==kCoordinateModel)return d.size<n&&(!d.size||d.size>=3);
    if(a.type==kBlockLzModel)return d.size>=2&&d.size<n;
    return false;
}
NSE_COMPUTE_HD inline bool decode_tile(const TileAccess& a,uint8_t* out){
    if(a.meta.mode==kRaw){
        for(uint32_t i=0;i<a.length;++i)out[i]=a.payload[i];
        return crc32(out,a.length)==a.meta.crc;
    }
    if(a.type==kCoordinateModel)return decode_coordinate(*a.model,a.address,a.payload,a.meta,out,a.length);
    if(a.type==kBlockLzModel)return decode_block_lz(a.payload,a.meta,out,a.length,static_cast<BlockLzDecodeScratch*>(nullptr),a.model);
    return decode_page(*a.model,a.payload,a.meta,out,a.length);
}
// CPU oracle for the fused operation. No whole-matrix plaintext allocation.
// Output is invalid as a whole if any status is zero or this returns false.
inline bool matvec_packed_cpu(const PackedView& v,const uint8_t* x,uint32_t rows,uint32_t cols,
                              int64_t* y,uint8_t* status){
    if(!valid_packed_view(v,rows,cols)||!x||!y||!status)throw std::invalid_argument("invalid packed matvec arguments");
    bool all=true;uint8_t tile[kPageSize];
    for(uint32_t row=0;row<rows;++row){
        const uint64_t start=uint64_t(row)*cols,end=start+cols;
        uint64_t pos=start;int64_t sum=0;bool ok=true;
        while(pos<end){
            TileAccess a;
            if(!access_tile(v,pos/kPageSize,a)||!decode_tile(a,tile)){ok=false;break;}
            const uint64_t stop=(a.address+a.length)<end?(a.address+a.length):end;
            for(;pos<stop;++pos)sum+=int64_t(signed_byte(tile[pos-a.address]))*signed_byte(x[pos-start]);
        }
        y[row]=ok?sum:0;status[row]=ok?1:0;all=all&&ok;
    }
    return all;
}
}
#undef NSE_COMPUTE_HD
