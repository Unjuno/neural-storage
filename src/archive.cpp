#include "nse/archive.h"
#include "nse/train.h"
#include "nse/optimize.h"
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
namespace nse {
namespace {
constexpr size_t H=48, E=12;
constexpr std::array<uint8_t,8> magic={'N','S','E','1','\r','\n',0x1a,'\n'};
using Bytes=std::vector<uint8_t>;
void require(bool b,const char* msg) { if(!b) throw std::runtime_error(msg); }
void put(uint8_t* p,uint64_t v,size_t n) { for(size_t i=0;i<n;++i) p[i]=uint8_t(v>>(8*i)); }
uint64_t get(const uint8_t* p,size_t n) { uint64_t v=0; for(size_t i=0;i<n;++i) v|=uint64_t(p[i])<<(8*i); return v; }
void read(std::istream& s,uint8_t* p,size_t n) {
    require(n<=size_t(std::numeric_limits<std::streamsize>::max()),"read too large");
    if(n) { s.read(reinterpret_cast<char*>(p),static_cast<std::streamsize>(n)); require(bool(s),"truncated input"); }
}
void write(std::ostream& s,const uint8_t* p,size_t n) {
    require(n<=size_t(std::numeric_limits<std::streamsize>::max()),"write too large");
    if(n) s.write(reinterpret_cast<const char*>(p),static_cast<std::streamsize>(n));
    require(bool(s),"write failed");
}
void seek(std::istream& s,uint64_t pos) {
    require(pos<=uint64_t(std::numeric_limits<std::streamoff>::max()),"offset too large");
    s.clear(); s.seekg(static_cast<std::streamoff>(pos)); require(bool(s),"seek failed");
}
uint64_t file_size(std::ifstream& s) {
    s.seekg(0,std::ios::end); auto end=s.tellg(); require(end>=0,"cannot determine input size");
    seek(s,0); return static_cast<uint64_t>(end);
}
uint64_t pages(uint64_t n) { return n/kPageSize+(n%kPageSize!=0); }
uint32_t page_len(uint64_t total,uint64_t i) { return uint32_t(std::min<uint64_t>(kPageSize,total-i*kPageSize)); }
Bytes encode_model(const Model& m) {
    Bytes b(kModelBytes); size_t pos=0;
    for(const auto& head:m.w) for(int16_t w:head) { put(b.data()+pos,uint16_t(w),2); pos+=2; }
    return b;
}
Model decode_model(const Bytes& b) {
    Model m{}; size_t pos=0;
    for(auto& head:m.w) for(auto& w:head) {
        const int v=int(get(b.data()+pos,2)); w=int16_t(v>=32768?v-65536:v); pos+=2;
    }
    return m;
}
// Incremental CRC-32/ISO-HDLC for metadata (identical to codec.h crc32).
uint32_t crc_bytes(const Bytes& b) {
    uint32_t c=0xffffffffu;
    for(uint8_t v:b) { c^=v; for(int j=0;j<8;++j) c=(c>>1)^(0xedb88320u&(0u-(c&1u))); }
    return ~c;
}
std::array<uint8_t,H> header(uint64_t n,uint64_t count,uint32_t model_crc,uint32_t dir_crc) {
    std::array<uint8_t,H> b{}; std::copy(magic.begin(),magic.end(),b.begin());
    put(b.data()+8,1,4); put(b.data()+12,kPageSize,4); put(b.data()+16,n,8); put(b.data()+24,count,8);
    put(b.data()+32,kModelBytes,4); put(b.data()+36,model_crc,4); put(b.data()+40,dir_crc,4);
    put(b.data()+44,crc32(b.data(),44),4); return b;
}
// Prototype: single writer; does not claim atomic publish or fsync durability.
// Existing targets are refused; partial files are removed on ordinary exceptions.
class NewFile {
public:
    explicit NewFile(const std::filesystem::path& p):path(p) {
        require(!std::filesystem::exists(std::filesystem::symlink_status(path)),"output already exists");
        stream.open(path,std::ios::binary|std::ios::trunc); require(bool(stream),"cannot create output");
    }
    ~NewFile() { if(!done) { stream.close(); std::error_code ec; std::filesystem::remove(path,ec); } }
    void finish() { stream.close(); require(bool(stream),"output close failed"); done=true; }
    std::ofstream stream;
private:
    std::filesystem::path path; bool done=false;
};
}
static ArchiveInfo pack_impl(const std::filesystem::path& input,const std::filesystem::path& output,uint32_t train_pages,
                             uint32_t trials,uint64_t max_score_bytes,OptimizationReport* report) {
    if(report) require(trials<=kMaxOptimizationTrials,"optimization trial limit exceeded");
    std::ifstream in(input,std::ios::binary); require(bool(in),"cannot open input");
    const auto n=file_size(in), count=pages(n);
    if(report) trials=budgeted_trials(n,trials,max_score_bytes);
    require(count<=std::numeric_limits<size_t>::max()/E,"directory too large");
    require(count<=(uint64_t(std::numeric_limits<std::streamoff>::max())-H-kModelBytes)/E,"archive offset too large");
    Bytes directory(static_cast<size_t>(count)*E,0);
    Model model{};
    std::array<uint8_t,kPageSize> plain{},coded{};
    for(uint64_t i=0;i<std::min<uint64_t>(count,train_pages);++i) {
        uint32_t len=page_len(n,i); read(in,plain.data(),len); train_page(model,plain.data(),len);
    }
    if(report) {
        auto score=[&](const Model& candidate){
            seek(in,0);
            uint64_t total=0;
            for(uint64_t i=0;i<count;++i) {
                const auto len=page_len(n,i); read(in,plain.data(),len);
                total+=score_page(candidate,plain.data(),len);
            }
            require(in.peek()==std::char_traits<char>::eof()&&!in.bad(),"input grew or read failed");
            return total;
        };
        const auto result=optimize_model(model,trials,score);
        model=result.model;
        report->baseline_payload_bytes=result.baseline_bytes;
        report->selected_payload_bytes=result.selected_bytes;
        report->evaluations=result.evaluations;
        report->accepted_moves=result.accepted_moves;
        report->charged_score_bytes=n*result.evaluations;
    }
    seek(in,0);
    const auto mb=encode_model(model);
    NewFile file(output); auto& out=file.stream;
    auto h=header(n,count,crc_bytes(mb),0);
    write(out,h.data(),h.size()); write(out,mb.data(),mb.size()); write(out,directory.data(),directory.size());
    ArchiveInfo info{n,0,count,0,0};
    for(uint64_t i=0;i<count;++i) {
        uint32_t len=page_len(n,i); read(in,plain.data(),len);
        PageMeta m=encode_page(model,plain.data(),len,coded.data());
        uint8_t* entry=directory.data()+size_t(i)*E;
        put(entry,m.size,4); put(entry+4,m.mode,4); put(entry+8,m.crc,4);
        write(out,coded.data(),m.size); info.payload_bytes+=m.size; info.neural_pages+=(m.mode==kNeural);
    }
    require(in.peek()==std::char_traits<char>::eof()&&!in.bad(),"input grew or read failed");
    const auto end=out.tellp(); require(end>=0,"cannot determine output size"); info.archive_bytes=static_cast<uint64_t>(end);
    h=header(n,count,crc_bytes(mb),crc_bytes(directory));
    out.seekp(0); require(bool(out),"header seek failed");
    write(out,h.data(),h.size()); write(out,mb.data(),mb.size()); write(out,directory.data(),directory.size());
    if(report) require(info.payload_bytes==report->selected_payload_bytes,"input changed or objective mismatch");
    file.finish(); return info;
}
ArchiveInfo pack(const std::filesystem::path& input,const std::filesystem::path& output,uint32_t train_pages) {
    return pack_impl(input,output,train_pages,0,0,nullptr);
}
OptimizationReport pack_optimized(const std::filesystem::path& input,const std::filesystem::path& output,
                                  uint32_t train_pages,uint32_t trials,uint64_t max_score_bytes) {
    OptimizationReport report;
    report.archive=pack_impl(input,output,train_pages,trials,max_score_bytes,&report);
    return report;
}
ArchiveReader::ArchiveReader(const std::filesystem::path& path):input_(path,std::ios::binary) {
    require(bool(input_),"cannot open archive"); info_.archive_bytes=file_size(input_);
    std::array<uint8_t,H> h{}; read(input_,h.data(),h.size());
    require(std::equal(magic.begin(),magic.end(),h.begin()),"bad magic");
    require(get(h.data()+44,4)==crc32(h.data(),44),"header CRC mismatch");
    require(get(h.data()+8,4)==1&&get(h.data()+12,4)==kPageSize&&get(h.data()+32,4)==kModelBytes,"unsupported format");
    info_.original_bytes=get(h.data()+16,8); info_.pages=get(h.data()+24,8);
    require(info_.pages==pages(info_.original_bytes),"invalid page count");
    require(info_.archive_bytes>=H+kModelBytes,"truncated model");
    require(info_.pages<=(info_.archive_bytes-H-kModelBytes)/E,"truncated directory");
    require(info_.pages<=std::numeric_limits<size_t>::max()/E&&info_.pages<=entries_.max_size(),"directory too large");
    Bytes mb(kModelBytes); read(input_,mb.data(),mb.size());
    require(get(h.data()+36,4)==crc_bytes(mb),"model CRC mismatch"); model_=decode_model(mb);
    Bytes directory(size_t(info_.pages)*E); read(input_,directory.data(),directory.size());
    require(get(h.data()+40,4)==crc_bytes(directory),"directory CRC mismatch");
    uint64_t pos=H+kModelBytes+directory.size(); entries_.reserve(size_t(info_.pages));
    for(uint64_t i=0;i<info_.pages;++i) {
        const auto* p=directory.data()+size_t(i)*E;
        PageMeta m{uint32_t(get(p,4)),uint32_t(get(p+4,4)),uint32_t(get(p+8,4))}; const uint32_t len=page_length(i);
        require((m.mode==kRaw&&m.size==len)||(m.mode==kNeural&&m.size>=4&&m.size<len),"invalid page descriptor");
        require(m.size<=info_.archive_bytes-pos,"truncated payload");
        entries_.push_back({pos,m}); pos+=m.size; info_.payload_bytes+=m.size; info_.neural_pages+=(m.mode==kNeural);
    }
    require(pos==info_.archive_bytes,"unexpected trailing data");
}
uint32_t ArchiveReader::page_length(uint64_t i) const { return page_len(info_.original_bytes,i); }
void ArchiveReader::read_page(uint64_t i,uint8_t* out) {
    const auto& entry=entries_.at(size_t(i)); std::array<uint8_t,kPageSize> data{};
    seek(input_,entry.offset); read(input_,data.data(),entry.meta.size);
    if(!decode_page(model_,data.data(),entry.meta,out,page_length(i))) throw std::runtime_error("page decode/CRC failure: "+std::to_string(i));
}
void ArchiveReader::verify() { std::array<uint8_t,kPageSize> p{}; for(uint64_t i=0;i<info_.pages;++i) read_page(i,p.data()); }
void ArchiveReader::write_range(std::ostream& out,uint64_t offset,uint64_t len) {
    require(offset<=info_.original_bytes&&len<=info_.original_bytes-offset,"range outside archive");
    std::array<uint8_t,kPageSize> plain{};
    while(len) {
        const uint64_t i=offset/kPageSize; const uint32_t skip=uint32_t(offset%kPageSize);
        read_page(i,plain.data()); const auto take=std::min<uint64_t>(len,page_length(i)-skip);
        write(out,plain.data()+skip,size_t(take)); offset+=take; len-=take;
    }
}
void extract(const std::filesystem::path& input,const std::filesystem::path& output,uint64_t offset,uint64_t length) {
    ArchiveReader r(input); require(offset<=r.info().original_bytes&&length<=r.info().original_bytes-offset,"range outside archive");
    NewFile f(output); r.write_range(f.stream,offset,length); f.finish();
}
}
