#pragma once
#include "compute.h"
#include <limits>
namespace nse {
struct MatvecPlan {
    uint64_t logical_bytes, page_count, payload_bytes, descriptor_bytes, model_bytes, type_bytes;
    uint64_t packed_bytes, vector_bytes, output_bytes, fused_bytes, expanded_bytes, dense_bytes;
};
inline uint64_t checked_byte_add(uint64_t a,uint64_t b){
    if(b>UINT64_MAX-a)throw std::overflow_error("device byte count overflow");
    return a+b;
}
// Exact sum of explicitly requested device-global array bytes, not driver,
// allocator rounding, kernel shared/local memory, host staging or total VRAM.
// A shape may exceed the budget; the caller selects a feasible execution route.
inline MatvecPlan plan_matvec(uint32_t rows,uint32_t cols,uint64_t payload,uint32_t models){
    if(!rows||!cols||models>8)throw std::invalid_argument("invalid matvec shape/bank");
    const uint64_t logical=uint64_t(rows)*cols;
    const uint64_t pages=logical/kPageSize+(logical%kPageSize!=0);
    if(payload>logical||logical>SIZE_MAX||pages>SIZE_MAX/sizeof(PackedPage)||
       uint64_t(rows)>SIZE_MAX/sizeof(int64_t))
        throw std::invalid_argument("matvec buffers exceed addressable size");
    MatvecPlan p{};
    p.logical_bytes=logical;p.page_count=pages;p.payload_bytes=payload;
    p.descriptor_bytes=pages*sizeof(PackedPage);p.model_bytes=uint64_t(models)*sizeof(Model);p.type_bytes=models;
    p.packed_bytes=checked_byte_add(checked_byte_add(payload,p.descriptor_bytes),p.model_bytes+p.type_bytes);
    p.vector_bytes=cols;p.output_bytes=uint64_t(rows)*sizeof(int64_t);
    const uint64_t common=checked_byte_add(p.vector_bytes,p.output_bytes);
    p.fused_bytes=checked_byte_add(checked_byte_add(p.packed_bytes,common),rows);
    p.dense_bytes=checked_byte_add(logical,common);
    p.expanded_bytes=checked_byte_add(checked_byte_add(p.packed_bytes,p.dense_bytes),pages);
    return p;
}
// Verify canonical contiguous host upload layout without materializing plaintext.
// Repeated offsets are legal only as implied by zero-length payloads.
inline MatvecPlan plan_upload(const PackedMatrix& src,uint32_t rows,uint32_t cols){
    const auto v=src.view();
    if(!valid_packed_view(v,rows,cols))throw std::invalid_argument("invalid packed upload shape");
    for(uint8_t t:src.types)if(t!=kEntropyModel&&t!=kCoordinateModel&&t!=kBlockLzModel)
        throw std::invalid_argument("invalid packed model type");
    uint64_t offset=0;
    for(uint64_t i=0;i<v.page_count;++i){
        TileAccess a{};
        if(src.pages[size_t(i)].offset!=offset||!access_tile(v,i,a))
            throw std::invalid_argument("invalid packed upload descriptor");
        offset+=a.meta.size; // access_tile bounds this by payload_bytes
    }
    if(offset!=v.payload_bytes)throw std::invalid_argument("unreferenced packed payload");
    return plan_matvec(rows,cols,v.payload_bytes,v.model_count);
}
}
