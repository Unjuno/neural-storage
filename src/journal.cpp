#include "nse/journal.h"
#include "nse/codec.h"
#include <algorithm>
#include <array>
#include <cerrno>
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
    static const struct Table {
        uint32_t t[256];
        constexpr Table() : t{} {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (unsigned bit = 0; bit < 8; ++bit)
                    c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
                t[i] = c;
            }
        }
    } tbl;
    for(size_t i=0;i<size;++i) state=(state>>8)^tbl.t[(state^data[i])&0xffu];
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
std::array<uint8_t,record_header_size> record_header(uint64_t sequence,uint64_t size,uint32_t crc){
    std::array<uint8_t,record_header_size> result{};
    std::copy(record_magic.begin(),record_magic.end(),result.begin());
    put(result.data(),8,sequence,8);put(result.data(),16,size,8);
    put(result.data(),24,crc,4);put(result.data(),28,1,4);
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
    const auto pattern=record_header(sequence,0,0);
    for(size_t i=0;i<size;++i){
        if(i<16||(i>=28&&i<36))
            if(data[i]!=pattern[i])corrupt("invalid incomplete header prefix");
    }
    if(size>16){
        const uint64_t lower_bound=get(data,16,std::min(size_t(8),size-16));
        if(lower_bound>limit)corrupt("incomplete record exceeds configured bound");
    }
    if(size>36){
        const uint32_t crc=crc32(data,36);
        for(size_t i=36;i<size;++i)
            if(data[i]!=uint8_t(crc>>(8*(i-36))))corrupt("invalid incomplete header checksum");
    }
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
    :max_record_bytes_(max_record_bytes){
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
        if(!std::equal(record_magic.begin(),record_magic.end(),header.begin())||
           get(header.data(),8,8)!=next||get(header.data(),28,4)!=1||get(header.data(),32,4)!=0||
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
        latest_=std::move(payload);sequence_=next;at+=total;
    }
    valid_end_=at;
    if(repaired_tail_){
        if(::ftruncate(fd_,off_t(valid_end_))<0)io_error("journal truncate incomplete tail");
        sync_file(fd_);
    }
}

void SnapshotJournal::append(const std::vector<uint8_t>& payload){
    require_healthy();
    if(payload.size()>max_record_bytes_)throw std::length_error("snapshot exceeds journal record bound");
    if(sequence_==UINT64_MAX)throw std::overflow_error("snapshot journal sequence exhausted");
    const uint64_t total=record_header_size+uint64_t(payload.size())+record_footer_size;
    const uint64_t offset_max=uint64_t(std::numeric_limits<off_t>::max());
    if(valid_end_>offset_max||total>offset_max-valid_end_)
        throw std::overflow_error("snapshot journal file offset exhausted");
    // All allocations happen before touching the log. Publication after fsync
    // consists only of no-throw moves/scalar assignments.
    std::vector<uint8_t> owned(payload);
    const auto header=record_header(sequence_+1,owned.size(),crc32(owned.data(),uint32_t(owned.size())));
    const auto footer=record_footer(sequence_+1,total,record_crc(header,owned));
    try{
        write_at(fd_,valid_end_,header.data(),header.size());
        write_at(fd_,valid_end_+header.size(),owned.data(),owned.size());
        write_at(fd_,valid_end_+header.size()+owned.size(),footer.data(),footer.size());
        sync_file(fd_);
    }catch(...){poisoned_=true;throw;}
    valid_end_+=total;++sequence_;latest_=std::move(owned);
}
}
