#pragma once
#include "compute_plan.h"
#include "tile_fast.h"
#include <algorithm>
#include <array>
#include <cstring>

namespace nse {
constexpr uint64_t kDefaultStorageImageLimit=64ull*1024*1024;
struct PackedImage {
    PackedMatrix packed;
    uint32_t rows=0,cols=0;
    uint64_t payload_offset=0; // Byte offset within the serialized image.
};

namespace storage_image_detail {
constexpr size_t header_size=64;
constexpr std::array<uint8_t,8> magic{{'N','S','E','I','M','G','1',0}};
inline uint32_t crc(const uint8_t* data,size_t n){
    uint32_t value=0xffffffffu;
    for(size_t i=0;i<n;++i){
        value^=data[i];
        for(unsigned bit=0;bit<8;++bit)
            value=(value>>1)^(0xedb88320u&(0u-(value&1u)));
    }
    return ~value;
}
inline uint64_t get(const uint8_t* p,unsigned width){
    uint64_t value=0;
    for(unsigned i=0;i<width;++i)value|=uint64_t(p[i])<<(8*i);
    return value;
}
inline void put(uint8_t* p,uint64_t value,unsigned width){
    for(unsigned i=0;i<width;++i)p[i]=uint8_t(value>>(8*i));
}
inline uint64_t image_size(uint64_t pages,uint32_t models,uint64_t payload){
    if(pages>UINT64_MAX/24)throw std::overflow_error("packed image directory overflow");
    return checked_byte_add(checked_byte_add(header_size,uint64_t(models)*401),
                            checked_byte_add(pages*24,payload));
}
inline void verify_pages(const PackedMatrix& packed,uint32_t rows,uint32_t cols){
    (void)plan_upload(packed,rows,cols);
    const auto view=packed.view();
    uint8_t tile[kPageSize];
    for(uint64_t page=0;page<view.page_count;++page){
        TileAccess access{};
        if(!access_tile(view,page,access)||!decode_tile_fast_cpu(access,tile))
            throw std::invalid_argument("packed image page structure or CRC rejected");
    }
}
}

// Portable storage-object image, separate from the existing .nse archive
// formats. Every scalar is explicitly little endian; native structs are never
// copied. The input must remain unchanged during validation and encoding.
inline std::vector<uint8_t> encode_packed_image(const PackedMatrix& packed,uint32_t rows,uint32_t cols){
    using namespace storage_image_detail;
    const auto plan=plan_upload(packed,rows,cols);
    const uint64_t total=image_size(plan.page_count,uint32_t(packed.models.size()),plan.payload_bytes);
    std::vector<uint8_t> image;
    if(total>SIZE_MAX||total>image.max_size())throw std::overflow_error("packed image too large");
    verify_pages(packed,rows,cols);
    image.resize(size_t(total),0);
    std::copy(magic.begin(),magic.end(),image.begin());
    put(image.data()+8,1,4);put(image.data()+12,header_size,4);
    put(image.data()+16,rows,4);put(image.data()+20,cols,4);
    put(image.data()+24,plan.logical_bytes,8);put(image.data()+32,plan.page_count,8);
    put(image.data()+40,plan.payload_bytes,8);put(image.data()+48,packed.models.size(),4);
    size_t at=header_size;
    for(size_t model=0;model<packed.models.size();++model){
        image[at++]=packed.types[model];
        for(uint32_t b=0;b<kBits;++b)for(uint32_t f=0;f<kFeatures;++f){
            // Signed-to-unsigned conversion is defined modulo 2^16.
            put(image.data()+at,uint16_t(packed.models[model].w[b][f]),2);at+=2;
        }
    }
    for(const auto& page:packed.pages){
        put(image.data()+at,page.offset,8);put(image.data()+at+8,page.size,4);
        put(image.data()+at+12,page.selector,4);put(image.data()+at+16,page.crc,4);
        put(image.data()+at+20,0,4);at+=24;
    }
    std::copy(packed.payload.begin(),packed.payload.end(),image.begin()+at);
    put(image.data()+56,crc(image.data()+header_size,image.size()-header_size),4);
    put(image.data()+60,crc(image.data(),60),4);
    return image;
}

// All fixed-field, length, CRC, type and descriptor checks precede allocations
// derived from image fields. Plaintext page CRCs are then verified with a single
// 4 KiB tile before returning an owned PackedMatrix.
inline PackedImage decode_packed_image(const std::vector<uint8_t>& image,
                                      uint64_t max_logical_bytes=kDefaultStorageImageLimit){
    using namespace storage_image_detail;
    if(image.size()<header_size||!std::equal(magic.begin(),magic.end(),image.begin()))
        throw std::invalid_argument("invalid packed image magic or header");
    const auto* h=image.data();
    if(get(h+8,4)!=1||get(h+12,4)!=header_size||get(h+52,4)!=0||get(h+60,4)!=crc(h,60))
        throw std::invalid_argument("unsupported or corrupt packed image header");
    const uint32_t rows=uint32_t(get(h+16,4)),cols=uint32_t(get(h+20,4)),models=uint32_t(get(h+48,4));
    const uint64_t logical=get(h+24,8),pages=get(h+32,8),payload=get(h+40,8);
    if(!rows||!cols||logical!=uint64_t(rows)*cols||logical>max_logical_bytes||logical>SIZE_MAX||
       models>8||pages!=logical/kPageSize+(logical%kPageSize!=0)||
       pages>SIZE_MAX/sizeof(PackedPage)||payload>logical||payload>SIZE_MAX)
        throw std::invalid_argument("packed image shape or limits rejected");
    (void)plan_matvec(rows,cols,payload,models);
    const uint64_t total=image_size(pages,models,payload);
    if(total!=image.size())throw std::invalid_argument("packed image length or trailing data rejected");
    if(get(h+56,4)!=crc(h+header_size,image.size()-header_size))
        throw std::invalid_argument("packed image body CRC rejected");
    for(uint32_t model=0;model<models;++model){
        const auto type=image[header_size+size_t(model)*401];
        if(type!=kEntropyModel&&type!=kCoordinateModel&&type!=kBlockLzModel)throw std::invalid_argument("packed image model type rejected");
    }
    const uint64_t directory=header_size+uint64_t(models)*401;
    uint64_t next_offset=0;
    for(uint64_t page=0;page<pages;++page){
        const auto* p=h+size_t(directory+page*24);
        const uint64_t offset=get(p,8);
        const uint32_t size=uint32_t(get(p+8,4)),selector=uint32_t(get(p+12,4));
        const uint32_t n=uint32_t(std::min<uint64_t>(kPageSize,logical-page*kPageSize));
        if(get(p+20,4)||offset!=next_offset||offset>payload||size>payload-offset||size>n||selector>models)
            throw std::invalid_argument("packed image page descriptor rejected");
        if(!selector){
            if(size!=n)throw std::invalid_argument("packed image raw size rejected");
        }else{
            const auto type=image[header_size+size_t(selector-1)*401];
            if((type==kEntropyModel&&(size<4||size>=n))||
               (type==kCoordinateModel&&(size>=n||(size&&size<3)))||
               (type==kBlockLzModel&&(size<2||size>=n)))
                throw std::invalid_argument("packed image codec size rejected");
        }
        next_offset+=size;
    }
    if(next_offset!=payload)throw std::invalid_argument("unreferenced packed image payload");
    PackedImage result;result.rows=rows;result.cols=cols;
    result.payload_offset=directory+pages*24;
    result.packed.logical_bytes=logical;
    result.packed.models.resize(models);result.packed.types.resize(models);
    size_t at=header_size;
    for(uint32_t model=0;model<models;++model){
        result.packed.types[model]=image[at++];
        for(uint32_t b=0;b<kBits;++b)for(uint32_t f=0;f<kFeatures;++f){
            const uint32_t raw=uint32_t(get(h+at,2));at+=2;
            const int32_t signed_value=raw<32768?int32_t(raw):int32_t(raw)-65536;
            result.packed.models[model].w[b][f]=int16_t(signed_value);
        }
    }
    result.packed.pages.resize(size_t(pages));
    for(auto& page:result.packed.pages){
        page.offset=get(h+at,8);page.size=uint32_t(get(h+at+8,4));
        page.selector=uint32_t(get(h+at+12,4));page.crc=uint32_t(get(h+at+16,4));
        page.reserved=0;at+=24;
    }
    result.packed.payload.assign(image.begin()+at,image.end());
    verify_pages(result.packed,rows,cols);
    return result;
}
}
