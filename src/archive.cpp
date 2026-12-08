#include "nse/archive.h"
#include "nse/train.h"
#include "nse/optimize.h"
#include "nse/model_record.h"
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
constexpr std::array<uint8_t,8> magic2={'N','S','E','2','\r','\n',0x1a,'\n'};
constexpr std::array<uint8_t,8> magic3={'N','S','E','3','\r','\n',0x1a,'\n'};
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
std::array<uint8_t,H> header(uint64_t n,uint64_t count,uint32_t model_crc,uint32_t dir_crc,
                             uint32_t version=1,uint32_t model_bytes=kModelBytes) {
    std::array<uint8_t,H> b{}; const auto& tag=version==3?magic3:version==2?magic2:magic;
    std::copy(tag.begin(),tag.end(),b.begin());
    put(b.data()+8,version,4); put(b.data()+12,kPageSize,4); put(b.data()+16,n,8); put(b.data()+24,count,8);
    put(b.data()+32,model_bytes,4); put(b.data()+36,model_crc,4); put(b.data()+40,dir_crc,4);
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
static MultiReport pack_bank(const std::filesystem::path& input,const std::filesystem::path& output,
                       uint32_t requested,uint32_t train_pages,uint64_t max_score_bytes,bool architecture) {
    std::ifstream in(input,std::ios::binary); require(bool(in),"cannot open input");
    const uint64_t n=file_size(in), count=pages(n);
    const uint32_t k=budgeted_candidates(n,count,requested,max_score_bytes,architecture);
    require(count<=std::numeric_limits<size_t>::max()/E,"directory too large");
    require(count<=(uint64_t(std::numeric_limits<std::streamoff>::max())-H-kMaxModelRecord*k)/E,"archive offset too large");
    std::array<Model,kMaxMultiCandidates> candidates{};
    std::array<uint8_t,kPageSize> plain{},coded{};
    auto train=[&](Model& model,uint64_t start,uint64_t len) {
        if(!len) return;
        seek(in,start*kPageSize);
        for(uint64_t i=start;i<start+len;++i) {
            const uint32_t size=page_len(n,i); read(in,plain.data(),size); train_page(model,plain.data(),size);
        }
    };
    // Candidate 0 exactly matches ordinary v1 training.
    if(k) train(candidates[0],0,std::min<uint64_t>(count,train_pages));
    auto train_segment=[&](Model& model,uint64_t segments,uint64_t s){
        const uint64_t base=count/segments,extra=count%segments;
        const uint64_t start=base*s+std::min(s,extra),length=base+(s<extra);
        const uint64_t take=std::min<uint64_t>(length,train_pages);
        train(model,start+length-take,take);
    };
    if(!architecture){
        for(uint32_t j=1;j<k;++j)train_segment(candidates[j],k-1,j-1);
    } else {
        if(k>1)candidates[1]=quantized_model(candidates[0],6);
        if(k>2)candidates[2]=short_context_model(candidates[0]);
        if(k>3)candidates[3]=quantized_model(candidates[2],6);
        for(uint32_t j=4;j<k;++j){
            if(j%2)candidates[j]=quantized_model(short_context_model(candidates[j-1]),6);
            else train_segment(candidates[j],(k-3)/2,(j-4)/2);
        }
    }
    std::array<ModelRecord,kMaxMultiCandidates> records;
    auto record_costs=SubsetSearch::dense_costs();
    if(architecture)for(uint32_t j=0;j<k;++j){
        records[j]=encode_model_record(candidates[j]);
        record_costs[j]=uint32_t(records[j].size());
    }
    // Score once per candidate/page; reuse scores for both wire-format objectives.
    SubsetSearch search(k),compact(k,record_costs);
    std::array<uint32_t,kMaxMultiCandidates> scores{};
    seek(in,0);
    for(uint64_t i=0;i<count;++i) {
        const uint32_t len=page_len(n,i); read(in,plain.data(),len);
        for(uint32_t j=0;j<k;++j) scores[j]=score_page(candidates[j],plain.data(),len);
        search.add_page(len,scores);
        if(architecture)compact.add_page(len,scores);
    }
    require(in.peek()==std::char_traits<char>::eof()&&!in.bad(),"input grew or read failed");
    MultiReport report;
    report.candidates=k; report.evaluated_subsets=search.subsets();
    report.selected_mask=search.best_mask(); report.charged_score_bytes=n*k;
    const uint64_t fixed=H+count*E;
    require(search.cost(report.selected_mask)<=UINT64_MAX-fixed,"archive size overflow");
    report.baseline_archive_bytes=fixed+(k?search.cost(1):kModelBytes);
    report.dense_alternative_bytes=fixed+search.cost(report.selected_mask);
    const uint32_t compact_mask=compact.best_mask();
    const bool use_compact=architecture&&compact.cost(compact_mask)<search.cost(report.selected_mask);
    const uint32_t version=use_compact?3:2;
    if(use_compact)report.selected_mask=compact_mask;
    report.selected_archive_bytes=use_compact?fixed+compact.cost(compact_mask):report.dense_alternative_bytes;
    const uint32_t active=model_popcount(report.selected_mask);
    std::vector<Model> bank; bank.reserve(active);
    Bytes mb; mb.reserve(active*kMaxModelRecord);
    for(uint32_t j=0;j<k;++j) if(report.selected_mask&(1u<<j)) {
        bank.push_back(candidates[j]);
        auto b=use_compact?records[j]:encode_model(candidates[j]);
        mb.insert(mb.end(),b.begin(),b.end());
    }
    Bytes directory(size_t(count)*E,0);
    seek(in,0);
    NewFile file(output); auto& out=file.stream;
    auto h=header(n,count,crc_bytes(mb),0,version,uint32_t(mb.size()));
    write(out,h.data(),h.size()); write(out,mb.data(),mb.size()); write(out,directory.data(),directory.size());
    ArchiveInfo info{n,0,count,0,0,version,active,mb.size()};
    for(uint64_t i=0;i<count;++i) {
        const uint32_t len=page_len(n,i); read(in,plain.data(),len);
        uint32_t best=len,selector=0;
        for(uint32_t j=0;j<active;++j) {
            const uint32_t cost=score_page(bank[j],plain.data(),len);
            if(cost<best) { best=cost; selector=j+1; }
        }
        PageMeta m{len,kRaw,0};
        const uint8_t* payload=plain.data();
        if(selector) {
            m=encode_page(bank[selector-1],plain.data(),len,coded.data());
            require(m.mode==kNeural&&m.size==best,"model score/encode mismatch");
            payload=coded.data();
        } else m.crc=crc32(plain.data(),len);
        uint8_t* entry=directory.data()+size_t(i)*E;
        put(entry,m.size,4); put(entry+4,selector,4); put(entry+8,m.crc,4);
        write(out,payload,m.size); info.payload_bytes+=m.size; info.neural_pages+=(selector!=0);
    }
    require(in.peek()==std::char_traits<char>::eof()&&!in.bad(),"input grew or read failed");
    const auto end=out.tellp(); require(end>=0,"cannot determine output size"); info.archive_bytes=static_cast<uint64_t>(end);
    require(info.archive_bytes==report.selected_archive_bytes,"input changed or subset objective mismatch");
    h=header(n,count,crc_bytes(mb),crc_bytes(directory),version,uint32_t(mb.size()));
    out.seekp(0); require(bool(out),"header seek failed");
    write(out,h.data(),h.size()); write(out,mb.data(),mb.size()); write(out,directory.data(),directory.size());
    file.finish(); report.archive=info; return report;
}
MultiReport pack_multi(const std::filesystem::path& input,const std::filesystem::path& output,
                       uint32_t requested,uint32_t train_pages,uint64_t max_score_bytes) {
    return pack_bank(input,output,requested,train_pages,max_score_bytes,false);
}
MultiReport pack_arch(const std::filesystem::path& input,const std::filesystem::path& output,
                       uint32_t requested,uint32_t train_pages,uint64_t max_score_bytes) {
    return pack_bank(input,output,requested,train_pages,max_score_bytes,true);
}
ArchiveReader::ArchiveReader(const std::filesystem::path& path):input_(path,std::ios::binary) {
    require(bool(input_),"cannot open archive"); info_.archive_bytes=file_size(input_);
    std::array<uint8_t,H> h{}; read(input_,h.data(),h.size());
    const bool v1=std::equal(magic.begin(),magic.end(),h.begin());
    const bool v2=std::equal(magic2.begin(),magic2.end(),h.begin());
    const bool v3=std::equal(magic3.begin(),magic3.end(),h.begin());
    require(v1||v2||v3,"bad magic");
    require(get(h.data()+44,4)==crc32(h.data(),44),"header CRC mismatch");
    info_.format_version=v1?1:v2?2:3;
    const uint64_t model_bytes=get(h.data()+32,4);
    require(get(h.data()+8,4)==info_.format_version&&get(h.data()+12,4)==kPageSize,"unsupported format");
    require(v3?model_bytes<=kMaxMultiCandidates*kMaxModelRecord:
                v1?model_bytes==kModelBytes:(model_bytes%kModelBytes==0&&model_bytes<=kMaxMultiCandidates*kModelBytes),"invalid model bank size");
    info_.model_bank_bytes=model_bytes;
    info_.model_count=v3?0:uint32_t(model_bytes/kModelBytes);
    info_.original_bytes=get(h.data()+16,8); info_.pages=get(h.data()+24,8);
    require(info_.pages==pages(info_.original_bytes),"invalid page count");
    require(info_.archive_bytes>=H+model_bytes,"truncated model");
    require(info_.pages<=(info_.archive_bytes-H-model_bytes)/E,"truncated directory");
    require(info_.pages<=std::numeric_limits<size_t>::max()/E&&info_.pages<=entries_.max_size(),"directory too large");
    Bytes mb(size_t(model_bytes),0); read(input_,mb.data(),mb.size());
    require(get(h.data()+36,4)==crc_bytes(mb),"model CRC mismatch");
    if(v3){
        size_t offset=0;
        while(offset<mb.size()){
            require(models_.size()<kMaxMultiCandidates,"too many model records");
            size_t consumed=0;
            models_.push_back(decode_model_record(mb.data()+offset,mb.size()-offset,consumed));
            offset+=consumed;
        }
        info_.model_count=uint32_t(models_.size());
    }else for(uint32_t j=0;j<info_.model_count;++j) {
        auto first=mb.begin()+j*kModelBytes;
        models_.push_back(decode_model(Bytes(first,first+kModelBytes)));
    }
    Bytes directory(size_t(info_.pages)*E); read(input_,directory.data(),directory.size());
    require(get(h.data()+40,4)==crc_bytes(directory),"directory CRC mismatch");
    uint64_t pos=H+model_bytes+directory.size(); entries_.reserve(size_t(info_.pages));
    for(uint64_t i=0;i<info_.pages;++i) {
        const auto* p=directory.data()+size_t(i)*E;
        PageMeta m{uint32_t(get(p,4)),uint32_t(get(p+4,4)),uint32_t(get(p+8,4))}; const uint32_t len=page_length(i);
        require((m.mode==kRaw&&m.size==len)||(m.mode>0&&m.mode<=info_.model_count&&m.size>=4&&m.size<len),"invalid page descriptor");
        require(m.size<=info_.archive_bytes-pos,"truncated payload");
        entries_.push_back({pos,m}); pos+=m.size; info_.payload_bytes+=m.size; info_.neural_pages+=(m.mode!=kRaw);
    }
    require(pos==info_.archive_bytes,"unexpected trailing data");
}
uint32_t ArchiveReader::page_length(uint64_t i) const { return page_len(info_.original_bytes,i); }
void ArchiveReader::read_page(uint64_t i,uint8_t* out) {
    const auto& entry=entries_.at(size_t(i)); std::array<uint8_t,kPageSize> data{};
    seek(input_,entry.offset); read(input_,data.data(),entry.meta.size);
    static const Model raw_model{};
    PageMeta meta=entry.meta;
    const Model& model=meta.mode==kRaw?raw_model:models_.at(meta.mode-1);
    if(meta.mode!=kRaw) meta.mode=kNeural;
    if(!decode_page(model,data.data(),meta,out,page_length(i))) throw std::runtime_error("page decode/CRC failure: "+std::to_string(i));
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
