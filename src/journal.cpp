#include "nse/journal.h"
#include "nse/codec.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nse {
namespace {
constexpr size_t file_header_size=32,record_header_size=40,record_footer_size=32;
constexpr uint32_t full_record=1,delta_record=2;
constexpr size_t delta_header_size=16,run_header_size=8;
constexpr std::array<uint8_t,8> file_magic{{'N','S','E','J','N','L','1','\n'}};
constexpr std::array<uint8_t,8> record_magic{{'N','S','E','B','E','G','1','\n'}};
constexpr std::array<uint8_t,8> commit_magic{{'N','S','E','C','O','M','1','\n'}};
static_assert(sizeof(off_t)>=8,"snapshot journal requires 64-bit POSIX file offsets");

[[noreturn]] void io_error(const char* operation){
    const int code=errno;
    throw std::system_error(code,std::generic_category(),operation);
}
[[noreturn]] void corrupt(const char* reason){
    throw std::runtime_error(std::string("snapshot journal: ")+reason);
}
void put(uint8_t* bytes,size_t offset,uint64_t value,size_t count){
    for(size_t i=0;i<count;++i)bytes[offset+i]=uint8_t(value>>(8*i));
}
uint64_t get(const uint8_t* bytes,size_t offset,size_t count){
    uint64_t value=0;
    for(size_t i=0;i<count;++i)value|=uint64_t(bytes[offset+i])<<(8*i);
    return value;
}
void sync_file(int fd){
    while(::fsync(fd)<0){if(errno!=EINTR)io_error("journal fsync");}
}
void read_at(int fd,uint64_t offset,uint8_t* out,size_t count){
    while(count){
        const size_t chunk=std::min(count,size_t(std::numeric_limits<ssize_t>::max()));
        const ssize_t n=::pread(fd,out,chunk,off_t(offset));
        if(n<0){if(errno==EINTR)continue;io_error("journal pread");}
        if(!n)corrupt("unexpected EOF while holding the writer lock");
        offset+=uint64_t(n);out+=size_t(n);count-=size_t(n);
    }
}
void write_at(int fd,uint64_t offset,const uint8_t* data,size_t count){
    while(count){
        const size_t chunk=std::min(count,size_t(std::numeric_limits<ssize_t>::max()));
        const ssize_t n=::pwrite(fd,data,chunk,off_t(offset));
        if(n<0){if(errno==EINTR)continue;io_error("journal pwrite");}
        if(!n){errno=EIO;io_error("journal zero-length pwrite");}
        offset+=uint64_t(n);data+=size_t(n);count-=size_t(n);
    }
}
uint32_t crc_update(uint32_t state,const uint8_t* data,size_t size){
    for(size_t i=0;i<size;++i){
        state^=data[i];
        for(unsigned bit=0;bit<8;++bit)
            state=(state>>1)^(0xedb88320u&(0u-(state&1u)));
    }
    return state;
}
uint32_t record_crc(const std::array<uint8_t,record_header_size>& header,
                    const std::vector<uint8_t>& payload){
    return ~crc_update(crc_update(0xffffffffu,header.data(),header.size()),payload.data(),payload.size());
}
std::array<uint8_t,file_header_size> file_header(){
    std::array<uint8_t,file_header_size> result{};
    std::copy(file_magic.begin(),file_magic.end(),result.begin());
    put(result.data(),8,1,4);put(result.data(),12,file_header_size,4);
    put(result.data(),16,record_header_size,4);put(result.data(),20,record_footer_size,4);
    put(result.data(),28,crc32(result.data(),28),4);
    return result;
}
std::array<uint8_t,record_header_size> record_header(uint64_t sequence,uint64_t size,uint32_t crc,uint32_t kind=full_record){
    std::array<uint8_t,record_header_size> result{};
    std::copy(record_magic.begin(),record_magic.end(),result.begin());
    put(result.data(),8,sequence,8);put(result.data(),16,size,8);
    put(result.data(),24,crc,4);put(result.data(),28,kind,4);
    put(result.data(),36,crc32(result.data(),36),4);
    return result;
}
std::array<uint8_t,record_footer_size> record_footer(uint64_t sequence,uint64_t size,uint32_t crc){
    std::array<uint8_t,record_footer_size> result{};
    std::copy(commit_magic.begin(),commit_magic.end(),result.begin());
    put(result.data(),8,sequence,8);put(result.data(),16,size,8);
    put(result.data(),24,crc,4);put(result.data(),28,crc32(result.data(),28),4);
    return result;
}
// A short final header is repairable only if its available bytes could be a
// canonical next header. Unknown payload length/CRC bytes are not guessed.
void check_header_prefix(const uint8_t* data,size_t size,uint64_t sequence,uint64_t limit){
    const auto full=record_header(sequence,0,0,full_record);
    const auto delta=record_header(sequence,0,0,delta_record);
    bool full_ok=true,delta_ok=sequence>1;
    for(size_t i=0;i<size;++i){
        if(i<16||(i>=28&&i<36)){
            full_ok=full_ok&&data[i]==full[i];
            delta_ok=delta_ok&&data[i]==delta[i];
        }
    }
    if(!full_ok&&!delta_ok)corrupt("invalid incomplete header prefix");
    if(size>16){
        const uint64_t lower_bound=get(data,16,std::min(size_t(8),size-16));
        if(lower_bound>limit)corrupt("incomplete record exceeds configured bound");
        if(size>=29&&data[28]==delta_record&&lower_bound<delta_header_size)
            corrupt("invalid incomplete delta length");
    }
    if(size>36){
        const uint32_t crc=crc32(data,36);
        for(size_t i=36;i<size;++i)
            if(data[i]!=uint8_t(crc>>(8*(i-36))))corrupt("invalid incomplete header checksum");
    }
}
// Delta payload: base length, result length, result CRC, run count (u32 LE),
// then sorted non-overlapping (offset,length) u32 pairs and literal bytes.
// Unlisted result bytes copy the same offsets of the preceding snapshot.
// New offsets beyond the base must all be covered by literals.
// An empty return means full fallback, not a delta encoding.
std::vector<uint8_t> make_delta(const std::vector<uint8_t>& base,
                                const std::vector<uint8_t>& next){
    if(next.size()<=delta_header_size)return {};
    std::vector<uint8_t> out(delta_header_size,0);
    put(out.data(),0,base.size(),4);put(out.data(),4,next.size(),4);
    const size_t common=std::min(base.size(),next.size());
    uint32_t count=0;
    size_t i=0;
    while(i<next.size()){
        while(i<common&&base[i]==next[i])++i;
        if(i==next.size())break;
        const size_t begin=i;
        size_t end=i+1;
        // Merge equal gaps no longer than the cost of another run header.
        // With length changes, all appended bytes are treated as different.
        for(++i;i<next.size();++i){
            if(i>=common||base[i]!=next[i])end=i+1;
            else if(i-end>=run_header_size)break;
        }
        const size_t length=end-begin,remaining=next.size()-out.size();
        if(remaining<=run_header_size||length>=remaining-run_header_size)return {};
        const size_t at=out.size();
        out.resize(at+run_header_size);
        put(out.data(),at,begin,4);put(out.data(),at+4,length,4);
        out.insert(out.end(),next.begin()+begin,next.begin()+end);
        ++count;
        i=end;
    }
    put(out.data(),8,crc32(next.data(),uint32_t(next.size())),4);
    put(out.data(),12,count,4);
    return out;
}
std::vector<uint8_t> apply_delta(const std::vector<uint8_t>& base,
                                 const std::vector<uint8_t>& wire,uint64_t limit){
    if(wire.size()<delta_header_size)corrupt("truncated delta");
    const uint64_t base_length=get(wire.data(),0,4),length=get(wire.data(),4,4);
    const uint64_t count=get(wire.data(),12,4);
    if(base_length!=base.size()||length>limit||length>SIZE_MAX||wire.size()>=length||
       count>(wire.size()-delta_header_size)/(run_header_size+1))
        corrupt("invalid delta size or run count");
    std::vector<uint8_t> result(size_t(length),0);
    size_t covered=std::min(base.size(),result.size());
    std::copy_n(base.begin(),covered,result.begin());
    size_t at=delta_header_size,previous_end=0;
    for(uint64_t j=0;j<count;++j){
        if(wire.size()-at<run_header_size)corrupt("truncated delta run");
        const uint64_t offset=get(wire.data(),at,4),n=get(wire.data(),at+4,4);
        at+=run_header_size;
        if(!n||offset<previous_end||offset>covered||offset>length||
           n>length-offset||n>wire.size()-at)corrupt("invalid delta run");
        std::copy_n(wire.begin()+at,size_t(n),result.begin()+size_t(offset));
        at+=size_t(n);previous_end=size_t(offset+n);covered=std::max(covered,previous_end);
    }
    if(at!=wire.size()||covered!=result.size()||
       crc32(result.data(),uint32_t(result.size()))!=get(wire.data(),8,4))
        corrupt("delta trailing data, uncovered extension or reconstructed CRC mismatch");
    return result;
}
void sync_parent(const std::filesystem::path& path){
    const auto parent=path.parent_path().empty()?std::filesystem::path("."):path.parent_path();
    const int fd=::open(parent.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    if(fd<0)io_error("journal open parent directory");
    try{sync_file(fd);}catch(...){::close(fd);throw;}
    ::close(fd);
}
}

SnapshotJournal::SnapshotJournal(const std::filesystem::path& path,uint64_t max_record_bytes)
    :path_(path),max_record_bytes_(max_record_bytes){
    if(path.empty()||path.native().find('\0')!=std::string::npos||
       max_record_bytes>UINT32_MAX||max_record_bytes>SIZE_MAX)
        throw std::invalid_argument("invalid snapshot journal path or record bound");
    bool created=false;
    const int flags=O_RDWR|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK;
    fd_=::open(path.c_str(),flags|O_CREAT|O_EXCL,0600);
    if(fd_>=0)created=true;
    else if(errno==EEXIST)fd_=::open(path.c_str(),flags);
    if(fd_<0)io_error("journal open");
    try{
        if(::flock(fd_,LOCK_EX|LOCK_NB)<0)io_error("journal exclusive writer lock");
        struct stat st{};
        if(::fstat(fd_,&st)<0)io_error("journal fstat");
        if(!S_ISREG(st.st_mode))throw std::invalid_argument("snapshot journal must be a regular file");
        if(created){
            const auto header=file_header();
            write_at(fd_,0,header.data(),header.size());sync_file(fd_);sync_parent(path);
        }
        scan();
    }catch(...){::close(fd_);fd_=-1;throw;}
}
SnapshotJournal::~SnapshotJournal(){if(fd_>=0)::close(fd_);}
void SnapshotJournal::require_healthy() const{
    if(poisoned_)throw std::logic_error("snapshot journal I/O outcome uncertain; close and reopen");
}
std::vector<uint8_t> SnapshotJournal::recover() const{
    require_healthy();return latest_;
}

void SnapshotJournal::scan(){
    struct stat st{};
    if(::fstat(fd_,&st)<0)io_error("journal recovery fstat");
    if(st.st_size<off_t(file_header_size))corrupt("incomplete file header");
    const uint64_t size=uint64_t(st.st_size);
    std::array<uint8_t,file_header_size> stored_header{};
    read_at(fd_,0,stored_header.data(),stored_header.size());
    if(stored_header!=file_header())corrupt("invalid file header or format");
    uint64_t at=file_header_size;
    while(at<size){
        if(sequence_==UINT64_MAX)corrupt("sequence exhausted before trailing data");
        const uint64_t next=sequence_+1,remaining=size-at;
        std::array<uint8_t,record_header_size> header{};
        if(remaining<record_header_size){
            read_at(fd_,at,header.data(),size_t(remaining));
            check_header_prefix(header.data(),size_t(remaining),next,max_record_bytes_);
            repaired_tail_=true;break;
        }
        read_at(fd_,at,header.data(),header.size());
        const uint64_t length=get(header.data(),16,8);
        const auto kind=get(header.data(),28,4);
        if(!std::equal(record_magic.begin(),record_magic.end(),header.begin())||
           get(header.data(),8,8)!=next||
           (kind!=full_record&&(kind!=delta_record||!sequence_||length<delta_header_size))||
           get(header.data(),32,4)!=0||
           get(header.data(),36,4)!=crc32(header.data(),36))corrupt("invalid record header or sequence");
        if(length>max_record_bytes_||length>SIZE_MAX)corrupt("record exceeds configured bound");
        const uint64_t total=record_header_size+length+record_footer_size;
        if(remaining<record_header_size+length){repaired_tail_=true;break;}
        std::vector<uint8_t> payload(static_cast<size_t>(length));
        read_at(fd_,at+record_header_size,payload.data(),payload.size());
        if(crc32(payload.data(),uint32_t(length))!=get(header.data(),24,4))corrupt("payload CRC mismatch");
        const auto expected=record_footer(next,total,record_crc(header,payload));
        std::array<uint8_t,record_footer_size> footer{};
        const size_t available=size_t(std::min<uint64_t>(remaining-record_header_size-length,record_footer_size));
        read_at(fd_,at+record_header_size+length,footer.data(),available);
        if(!std::equal(footer.begin(),footer.begin()+available,expected.begin()))
            corrupt("commit footer mismatch");
        if(remaining<total){repaired_tail_=true;break;}
        if(kind==delta_record)latest_=apply_delta(latest_,payload,max_record_bytes_);
        else latest_=std::move(payload);
        sequence_=next;at+=total;
    }
    valid_end_=at;
    if(repaired_tail_){
        if(::ftruncate(fd_,off_t(valid_end_))<0)io_error("journal truncate incomplete tail");
        sync_file(fd_);
    }
}

void SnapshotJournal::append(const std::vector<uint8_t>& payload){append_impl(payload,false);}
void SnapshotJournal::append_delta(const std::vector<uint8_t>& payload){append_impl(payload,true);}
void SnapshotJournal::append_impl(const std::vector<uint8_t>& payload,bool adaptive){
    require_healthy();
    if(payload.size()>max_record_bytes_)throw std::length_error("snapshot exceeds journal record bound");
    if(sequence_==UINT64_MAX)throw std::overflow_error("snapshot journal sequence exhausted");
    // Build the delta before touching the file; an allocation failure is not
    // an uncertain I/O outcome. The full result is retained for recovery().
    const auto delta=adaptive&&sequence_?make_delta(latest_,payload):std::vector<uint8_t>{};
    const auto& wire=delta.empty()?payload:delta;
    const uint64_t total=record_header_size+uint64_t(wire.size())+record_footer_size;
    const uint64_t offset_max=uint64_t(std::numeric_limits<off_t>::max());
    if(valid_end_>offset_max||total>offset_max-valid_end_)
        throw std::overflow_error("snapshot journal file offset exhausted");
    // All allocations happen before touching the log. Publication after fsync
    // consists only of no-throw moves/scalar assignments.
    std::vector<uint8_t> owned(payload);
    const auto& stored=delta.empty()?owned:delta;
    const auto header=record_header(sequence_+1,stored.size(),crc32(stored.data(),uint32_t(stored.size())),
                                    delta.empty()?full_record:delta_record);
    const auto footer=record_footer(sequence_+1,total,record_crc(header,stored));
    try{
        write_at(fd_,valid_end_,header.data(),header.size());
        write_at(fd_,valid_end_+header.size(),stored.data(),stored.size());
        write_at(fd_,valid_end_+header.size()+stored.size(),footer.data(),footer.size());
        sync_file(fd_);
    }catch(...){poisoned_=true;throw;}
    valid_end_+=total;++sequence_;latest_=std::move(owned);
}

bool SnapshotJournal::compact(){
    require_healthy();
    if(!sequence_)return false;
    const uint64_t record_total=record_header_size+uint64_t(latest_.size())+record_footer_size;
    const uint64_t compact_total=file_header_size+record_total;
    if(sequence_==1&&valid_end_==compact_total&&!repaired_tail_)return false;
    const auto parent=path_.parent_path().empty()?std::filesystem::path("."):path_.parent_path();
    const auto base_name=path_.filename().string();
    static std::atomic<uint64_t> counter{0};
    int temp_fd=-1;
    std::filesystem::path temp_path;
    for(unsigned attempt=0;attempt<64;++attempt){
        const uint64_t id=counter.fetch_add(1,std::memory_order_relaxed);
        temp_path=parent/(".nse-compact."+base_name+"."+std::to_string(::getpid())+"."+std::to_string(id));
        temp_fd=::open(temp_path.c_str(),O_RDWR|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK,0600);
        if(temp_fd>=0)break;
        if(errno!=EEXIST)io_error("journal compact create temp");
    }
    if(temp_fd<0){errno=EEXIST;io_error("journal compact temp name exhausted");}
    const auto fhdr=file_header();
    const auto rhdr=record_header(1,latest_.size(),crc32(latest_.data(),uint32_t(latest_.size())),full_record);
    const auto rftr=record_footer(1,record_total,record_crc(rhdr,latest_));
    try{
        // Acquire exclusive lock on the replacement inode before rename so no
        // concurrent opener can ever observe an unlocked journal path.
        if(::flock(temp_fd,LOCK_EX|LOCK_NB)<0)io_error("journal compact temp lock");
        write_at(temp_fd,0,fhdr.data(),fhdr.size());
        write_at(temp_fd,file_header_size,rhdr.data(),rhdr.size());
        write_at(temp_fd,file_header_size+rhdr.size(),latest_.data(),latest_.size());
        write_at(temp_fd,file_header_size+rhdr.size()+latest_.size(),rftr.data(),rftr.size());
        sync_file(temp_fd);
    }catch(...){
        ::close(temp_fd);
        ::unlink(temp_path.c_str());
        throw;
    }
    if(::rename(temp_path.c_str(),path_.c_str())<0){
        const int code=errno;
        ::close(temp_fd);
        ::unlink(temp_path.c_str());
        throw std::system_error(code,std::generic_category(),"journal compact rename");
    }
    const int old_fd=fd_;
    fd_=temp_fd;
    valid_end_=compact_total;
    sequence_=1;
    repaired_tail_=false;
    ::close(old_fd);
    try{
        sync_parent(path_);
    }catch(...){
        poisoned_=true;
        throw;
    }
    return true;
}
}
