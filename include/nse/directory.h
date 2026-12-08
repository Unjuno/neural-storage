#pragma once
#include "codec.h"
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace nse {
// V5 bounds metadata expansion before allocating a decoded directory.
// Larger inputs can still use the legacy directory formats.
constexpr uint64_t kMaxCompactPages=uint64_t(1)<<20;
struct CompactDirectory {
    std::vector<uint8_t> bytes;
    uint32_t flags=0; // bit 0: descriptor runs; bit 1: CRC runs
};
namespace directory_detail {
inline void require(bool valid,const char* message) {
    if(!valid)throw std::runtime_error(message);
}
inline bool same(const PageMeta& a,const PageMeta& b,bool crc) {
    return crc?a.crc==b.crc:(a.size==b.size&&a.mode==b.mode);
}
inline size_t run_end(const std::vector<PageMeta>& entries,size_t first,bool crc) {
    size_t end=first+1;
    while(end<entries.size()&&same(entries[first],entries[end],crc))++end;
    return end;
}
inline size_t varint_size(size_t value) {
    size_t bytes=1;
    while(value>=128){value>>=7;++bytes;}
    return bytes;
}
inline size_t run_size(const std::vector<PageMeta>& entries,bool crc) {
    size_t bytes=0;
    for(size_t first=0;first<entries.size();){
        const size_t end=run_end(entries,first,crc);
        bytes+=varint_size(end-first)+(crc?4:3);
        first=end;
    }
    return bytes;
}
inline void put(std::vector<uint8_t>& bytes,uint32_t value,unsigned width) {
    for(unsigned i=0;i<width;++i)bytes.push_back(uint8_t(value>>(8*i)));
}
inline void put_run(std::vector<uint8_t>& bytes,size_t value) {
    do{
        uint8_t byte=uint8_t(value&127);value>>=7;
        bytes.push_back(uint8_t(byte|(value?128:0)));
    }while(value);
}
inline void put_value(std::vector<uint8_t>& bytes,const PageMeta& value,bool crc) {
    if(crc)put(bytes,value.crc,4);
    else{put(bytes,value.size,2);bytes.push_back(uint8_t(value.mode));}
}
inline void put_stream(std::vector<uint8_t>& bytes,const std::vector<PageMeta>& entries,
                       bool crc,bool runs) {
    for(size_t first=0;first<entries.size();){
        const size_t end=runs?run_end(entries,first,crc):first+1;
        if(runs)put_run(bytes,end-first);
        put_value(bytes,entries[first],crc);first=end;
    }
}
struct Reader {
    const uint8_t* data;
    size_t size,pos=0;
    uint32_t get(unsigned width) {
        require(width<=size-pos,"truncated compact directory");
        uint32_t value=0;
        for(unsigned i=0;i<width;++i)value|=uint32_t(data[pos++])<<(8*i);
        return value;
    }
    uint32_t run(size_t remaining) {
        uint32_t value=0;
        for(unsigned i=0;i<5;++i){
            const uint32_t byte=get(1);
            require(i<4||(byte&0xf0)==0,"directory run overflow");
            value|=(byte&127)<<(7*i);
            if(!(byte&128)){
                require(i==0||(byte&127)!=0,"noncanonical directory run");
                require(value&&value<=remaining,"invalid directory run length");
                return value;
            }
        }
        throw std::runtime_error("unterminated directory run");
    }
};
inline PageMeta get_value(Reader& reader,bool crc) {
    PageMeta value{};
    if(crc)value.crc=reader.get(4);
    else{
        value.size=reader.get(2);value.mode=reader.get(1);
        require(value.size<=kPageSize&&value.mode<=8,"invalid compact descriptor");
    }
    return value;
}
inline void get_stream(Reader& reader,std::vector<PageMeta>& entries,bool crc,bool runs) {
    const size_t start=reader.pos;
    PageMeta previous{};bool seen=false;
    for(size_t first=0;first<entries.size();){
        const size_t length=runs?reader.run(entries.size()-first):1;
        const PageMeta value=get_value(reader,crc);
        require(!runs||!seen||!same(previous,value,crc),"adjacent duplicate directory runs");
        for(size_t i=first;i<first+length;++i){
            if(crc)entries[i].crc=value.crc;
            else{entries[i].size=value.size;entries[i].mode=value.mode;}
        }
        first+=length;previous=value;seen=true;
    }
    require(!runs||reader.pos-start<entries.size()*(crc?4:3),"unprofitable directory runs");
}
}

// Exact wire choice for each column stream. Equality retains literal encoding.
inline CompactDirectory encode_directory(const std::vector<PageMeta>& entries) {
    using namespace directory_detail;
    require(entries.size()<=kMaxCompactPages,"compact directory page limit exceeded");
    for(const auto& entry:entries)
        require(entry.size<=kPageSize&&entry.mode<=8,"invalid compact descriptor");
    const size_t meta_runs=run_size(entries,false),crc_runs=run_size(entries,true);
    const bool meta_rle=meta_runs<entries.size()*3,crc_rle=crc_runs<entries.size()*4;
    CompactDirectory encoded;
    encoded.flags=uint32_t(meta_rle)+2u*uint32_t(crc_rle);
    encoded.bytes.reserve((meta_rle?meta_runs:entries.size()*3)+(crc_rle?crc_runs:entries.size()*4));
    put_stream(encoded.bytes,entries,false,meta_rle);
    put_stream(encoded.bytes,entries,true,crc_rle);
    return encoded;
}

// Only structural width/range checks belong here. The archive reader also checks
// each selector against its model bank and each size against its logical page.
inline std::vector<PageMeta> decode_directory(const uint8_t* data,size_t size,
                                               uint64_t pages,uint32_t flags) {
    using namespace directory_detail;
    require(pages<=kMaxCompactPages,"compact directory page limit exceeded");
    require(flags<=3,"unknown compact directory flags");
    require(size<=pages*7,"compact directory length exceeds literal bound");
    if(!pages){require(!size&&!flags,"invalid empty compact directory");return {};}
    require(data!=nullptr,"null compact directory input");
    const uint64_t minimum=((flags&1)?4:pages*3)+((flags&2)?5:pages*4);
    require(size>=minimum,"truncated compact directory");
    std::vector<PageMeta> entries(static_cast<size_t>(pages));
    Reader reader{data,size};
    get_stream(reader,entries,false,(flags&1)!=0);
    get_stream(reader,entries,true,(flags&2)!=0);
    require(reader.pos==size,"trailing compact directory bytes");
    return entries;
}
}
