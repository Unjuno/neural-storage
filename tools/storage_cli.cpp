#include "nse/archive.h"
#include "nse/storage.h"
#include "nse/journal.h"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <fcntl.h>
#include <unistd.h>

namespace {
namespace fs=std::filesystem;
[[noreturn]] void io_error(const char* operation){
    const int code=errno;throw std::system_error(code,std::generic_category(),operation);
}
uint64_t number(std::string_view text){
    uint64_t value=0;const auto parsed=std::from_chars(text.data(),text.data()+text.size(),value);
    if(parsed.ec!=std::errc{}||parsed.ptr!=text.data()+text.size())throw std::invalid_argument("invalid decimal unsigned integer");
    return value;
}
uint32_t u32(std::string_view text,bool positive=false){
    const auto n=number(text);
    if(n>UINT32_MAX||(positive&&!n))throw std::invalid_argument("uint32 argument out of range");
    return uint32_t(n);
}
void check(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
template<class F> void rejected(F&& call,const char* message){
    bool failed=false;try{call();}catch(const std::exception&){failed=true;}
    check(failed,message);
}
class TemporaryDirectory {
    fs::path path_;
public:
    explicit TemporaryDirectory(const fs::path& parent,const char* stem){
        std::string pattern=(parent/(std::string(stem)+"XXXXXX")).string();
        std::vector<char> name(pattern.begin(),pattern.end());name.push_back(0);
        const char* created=::mkdtemp(name.data());
        if(!created)io_error("create temporary directory");
        path_=created;
    }
    ~TemporaryDirectory(){std::error_code ignored;fs::remove_all(path_,ignored);}
    const fs::path& path() const noexcept{return path_;}
};
void sync_fd(int fd){while(::fsync(fd)<0)if(errno!=EINTR)io_error("output fsync");}
void sync_directory(const fs::path& path){
    const int fd=::open(path.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    if(fd<0)io_error("open output directory");
    try{sync_fd(fd);}catch(...){::close(fd);throw;}
    ::close(fd);
}
void initialize_journal(const fs::path& path){
    if(path.empty()||path.filename().empty())throw std::invalid_argument("invalid journal pathname");
    const auto parent=path.parent_path().empty()?fs::path("."):path.parent_path();
    TemporaryDirectory temporary(parent,".nse-init-");
    const auto staged=temporary.path()/"journal";
    {nse::SnapshotJournal journal(staged);}
    // Same-filesystem hard-link publication fails atomically if the target
    // already exists, including a foreign/empty file or a symlink.
    if(::link(staged.c_str(),path.c_str())<0)io_error("publish new journal without overwrite");
    sync_directory(parent);
}
void require_journal(const fs::path& path){
    if(!fs::is_regular_file(path)||fs::file_size(path)==0)
        throw std::invalid_argument("journal must already be initialized with nse_store init");
}
std::vector<uint8_t> read_file(const fs::path& path,uint64_t maximum){
    if(!fs::is_regular_file(path))throw std::invalid_argument("input must be a regular file");
    const auto size=fs::file_size(path);
    std::vector<uint8_t> bytes;
    if(size>maximum||size>bytes.max_size()||size>uint64_t(std::numeric_limits<std::streamsize>::max()))
        throw std::length_error("input file exceeds operation bound");
    std::ifstream input(path,std::ios::binary);
    if(!input)throw std::runtime_error("cannot open input file");
    bytes.resize(size_t(size));
    if(size&&!input.read(reinterpret_cast<char*>(bytes.data()),std::streamsize(size)))
        throw std::runtime_error("input file read failed or changed");
    if(input.peek()!=std::char_traits<char>::eof())throw std::runtime_error("input file changed during read");
    return bytes;
}
void write_file_exclusive(const fs::path& path,const std::vector<uint8_t>& bytes){
    int fd=::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
    if(fd<0)io_error("create output without overwrite");
    try{
        size_t at=0;
        while(at<bytes.size()){
            const auto size=std::min(bytes.size()-at,size_t(std::numeric_limits<ssize_t>::max()));
            const auto written=::write(fd,bytes.data()+at,size);
            if(written<0){if(errno==EINTR)continue;io_error("write output");}
            if(!written){errno=EIO;io_error("zero-length output write");}
            at+=size_t(written);
        }
        sync_fd(fd);
        const int closed=::close(fd);fd=-1;if(closed<0)io_error("close output");
    }catch(...){
        if(fd>=0)::close(fd);
        ::unlink(path.c_str());throw;
    }
}
std::vector<uint8_t> little_endian_output(const std::vector<int64_t>& values){
    std::vector<uint8_t> bytes;
    if(values.size()>bytes.max_size()/8)throw std::overflow_error("output byte length overflow");
    bytes.resize(values.size()*8);
    for(size_t row=0;row<values.size();++row){
        const uint64_t bits=uint64_t(values[row]);
        for(unsigned i=0;i<8;++i)bytes[row*8+i]=uint8_t(bits>>(8*i));
    }
    return bytes;
}
void finish(const std::shared_ptr<nse::ComputeJob>& job){
    nse::StorageScheduler scheduler;
    scheduler.submit(job);
    while(scheduler.tick()){}
    if(job->status()!=nse::JobStatus::Completed)
        throw std::runtime_error(std::string("compute did not publish: ")+job->error());
}
void print_object(const nse::StorageService& store,const nse::StorageCapability& cap,uint32_t asid){
    const auto info=store.info(cap,asid);
    std::cout<<"handle="<<info.handle<<"\ncontent_version="<<info.content_version
             <<"\nrows="<<info.rows<<"\ncols="<<info.cols<<"\nlogical_bytes="<<info.logical_bytes
             <<"\nstored_bytes="<<info.stored_bytes<<"\nrights="<<cap.rights
             <<"\njournal_sequence="<<store.journal_sequence()<<'\n';
}
std::vector<int64_t> dense_oracle(const std::vector<uint8_t>& data,uint32_t rows,uint32_t cols,
                                  const std::vector<uint8_t>& input){
    check(uint64_t(rows)*cols==data.size()&&input.size()==cols,"demo oracle shape");
    std::vector<int64_t> output(rows,0);
    for(uint32_t row=0;row<rows;++row)for(uint32_t col=0;col<cols;++col){
        const uint8_t a=data[size_t(row)*cols+col],b=input[col];
        const int64_t sa=int(a)-(a>=128?256:0),sb=int(b)-(b>=128?256:0);
        output[row]+=sa*sb;
    }
    return output;
}
void demo(){
    std::cout<<"CPU_STORAGE_SIMULATION_NOT_GPU_EXECUTION\n";
    TemporaryDirectory temporary(fs::temp_directory_path(),"nse-store-demo-");
    const auto path=temporary.path()/"store.nsej";
    initialize_journal(path);
    rejected([&]{initialize_journal(path);},"demo journal overwritten by init");
    nse::StorageOptions options;options.arena_bytes=1024*1024;options.max_logical_bytes=65536;
    options.max_objects=16;options.max_grants=8;
    constexpr uint32_t owner=7,guest=11,rows=32,cols=256;
    std::vector<uint8_t> ramp(size_t(rows)*cols),zero(ramp.size(),0),random(ramp.size()),input(cols);
    std::mt19937 rng(82019);
    for(size_t i=0;i<ramp.size();++i){ramp[i]=uint8_t(i);random[i]=uint8_t(rng());}
    for(uint32_t row=0;row<rows;++row)random[size_t(row)*cols]=uint8_t(row);
    for(uint32_t col=0;col<cols;++col)input[col]=uint8_t(37*col+0x93);
    nse::StorageCapability saved{};uint64_t ramp_handle=0,zero_handle=0,random_handle=0,sequence=0;
    {
        nse::StorageService store(options,path);
        auto a=store.create_bytes(ramp,rows,cols,owner);
        auto z=store.create_bytes(zero,rows,cols,owner);
        auto r=store.create_bytes(random,rows,cols,owner);
        ramp_handle=a.handle;random_handle=r.handle;
        check(store.read(a,owner,4093,13)==std::vector<uint8_t>(ramp.begin()+4093,ramp.begin()+4106),
              "cross-page range read mismatch");
        std::cout<<"PASS create, compression, bounded arena, cross-page read\n";

        const auto expected_old=dense_oracle(ramp,rows,cols,input);
        auto pinned=store.submit(a,owner,input);pinned->step();
        check(pinned->status()==nse::JobStatus::Prepared,"old-version job did not prepare");
        std::vector<uint8_t> patch(17);for(size_t i=0;i<patch.size();++i)patch[i]=i%2?127:128;
        const auto old=a;a=store.write(a,owner,4090,patch);
        std::copy(patch.begin(),patch.end(),ramp.begin()+4090);
        check(a.content_version!=old.content_version&&store.arena_used_bytes()>store.current_object_bytes(),
              "copy-on-write failed to pin old allocation");
        rejected([&]{store.read(old,owner,0,1);},"stale content capability accepted");
        finish(pinned);check(pinned->result()==expected_old,"pinned computation observed new version");
        check(store.arena_used_bytes()==store.current_object_bytes(),"completed pin was not reclaimed");
        check(store.read(a,owner,0,ramp.size())==ramp,"copy-on-write bytes mismatch");
        std::cout<<"PASS cross-page update, immutable old-job result, pin/reclaim\n";

        auto shared=store.grant(a,owner,guest,nse::Read|nse::Compute);
        auto denied=store.submit(shared,guest,input);denied->step();denied->step();
        check(denied->status()==nse::JobStatus::Computed,"revocation test did not reach staged result");
        rejected([&]{denied->result();},"unpublished result visible");
        store.revoke(a,owner,guest);denied->step();
        check(denied->status()==nse::JobStatus::Cancelled,"revocation did not cancel publication");
        rejected([&]{denied->result();},"revoked result published");
        rejected([&]{store.capability(a.handle,guest);},"revoked access reacquired");
        std::cout<<"PASS grant/revoke and cancellation before output publication\n";

        auto obsolete=store.submit(z,owner,input);const auto old_zero=z;
        store.erase(z,owner);z=store.create_bytes(zero,rows,cols,owner);zero_handle=z.handle;
        check(uint32_t(old_zero.handle)==uint32_t(z.handle)&&old_zero.handle!=z.handle,"slot generation did not advance");
        obsolete->step();check(obsolete->status()==nse::JobStatus::Cancelled,"reused slot accepted old job");
        rejected([&]{store.capability(old_zero.handle,owner);},"old generation accepted");
        std::cout<<"PASS erase, slot reuse, stale-generation rejection\n";

        // Three genuinely different representations selected by the documented
        // work proxy, with exact values checked independently for every row.
        auto fresh_ramp=store.create_bytes(std::vector<uint8_t>(ramp.size(),0),rows,cols,owner);
        std::vector<uint8_t> plain_ramp(ramp.size());
        for(size_t i=0;i<plain_ramp.size();++i)plain_ramp[i]=uint8_t(i);
        fresh_ramp=store.write(fresh_ramp,owner,0,plain_ramp);
        fresh_ramp=store.optimize(fresh_ramp,owner);
        auto direct=store.submit(z,owner,input),dictionary=store.submit(fresh_ramp,owner,input),dense=store.submit(r,owner,input);
        nse::StorageScheduler scheduler;
        scheduler.submit(dense,2);scheduler.submit(dictionary,1);scheduler.submit(direct,0);
        check(scheduler.tick()&&direct->status()==nse::JobStatus::Prepared&&dense->status()==nse::JobStatus::Queued,
              "scheduler priority mismatch");
        while(scheduler.tick()){}
        check(direct->status()==nse::JobStatus::Completed&&dictionary->status()==nse::JobStatus::Completed&&
              dense->status()==nse::JobStatus::Completed,"scheduled jobs failed");
        check(direct->route()==nse::ComputeRoute::Direct&&dictionary->route()==nse::ComputeRoute::Dictionary&&
              dense->route()==nse::ComputeRoute::Dense,"demo route selection mismatch");
        check(direct->result()==dense_oracle(zero,rows,cols,input)&&
              dictionary->result()==dense_oracle(plain_ramp,rows,cols,input)&&
              dense->result()==dense_oracle(random,rows,cols,input),"scheduled route output mismatch");
        store.erase(fresh_ramp,owner);
        auto cancelled=store.submit(a,owner,input);cancelled->cancel();
        check(cancelled->status()==nse::JobStatus::Cancelled,"explicit cancellation failed");
        std::cout<<"PASS priority scheduling, direct/dictionary/dense selection, exact INT64 outputs\n";

        random.assign(random.size(),0);r=store.write(r,owner,0,random);
        const auto before=store.info(r,owner).stored_bytes;r=store.optimize(r,owner);
        check(store.info(r,owner).stored_bytes<before&&store.read(r,owner,0,random.size())==random,
              "model optimization failed to shrink exact content");
        saved=a;sequence=store.journal_sequence();
        std::cout<<"PASS bounded model refit and smaller exact representation\n";
    }
    const auto committed_bytes=fs::file_size(path);
    {
        nse::StorageService recovered(options,path);
        check(recovered.journal_sequence()==sequence&&!recovered.repaired_tail(),"clean recovery sequence mismatch");
        rejected([&]{recovered.read(saved,owner,0,1);},"old session capability survived reopen");
        const auto a=recovered.capability(ramp_handle,owner);
        check(recovered.read(a,owner,0,ramp.size())==ramp,"recovery lost updated bytes");
        for(uint64_t handle:{zero_handle,random_handle}){
            const auto cap=recovered.capability(handle,owner);
            check(recovered.read(cap,owner,0,zero.size())==zero,"recovery lost zero object");
        }
        rejected([&]{recovered.capability(ramp_handle,guest);},"recovery resurrected revoked grant");
        auto result=recovered.submit(a,owner,input);finish(result);
        check(result->result()==dense_oracle(ramp,rows,cols,input),"recovered computation mismatch");
        // Produce a real next record, then fault-inject an incomplete final
        // append by retaining only its prefix. This models record truncation,
        // not a measured physical power failure or filesystem fault guarantee.
        (void)recovered.write(a,owner,0,std::vector<uint8_t>{42});
        std::cout<<"PASS persistent reopen, permissions, fresh capabilities, recovered compute\n";
    }
    const auto appended=fs::file_size(path)-committed_bytes;
    check(appended>80,"fault-injection record unexpectedly short");
    fs::resize_file(path,committed_bytes+appended/2);
    {
        nse::StorageService repaired(options,path);
        check(repaired.repaired_tail()&&repaired.journal_sequence()==sequence,"incomplete tail not recovered");
        auto cap=repaired.capability(ramp_handle,owner);
        check(repaired.read(cap,owner,0,ramp.size())==ramp,"uncommitted tail changed recovered content");
        cap=repaired.write(cap,owner,0,std::vector<uint8_t>{ramp[0]});
        check(repaired.journal_sequence()==sequence+1,"append after repair failed");
    }
    {
        nse::StorageService final(options,path);
        check(final.journal_sequence()==sequence+1&&!final.repaired_tail(),"repaired log does not reopen cleanly");
    }
    std::cout<<"PASS injected incomplete-record recovery and subsequent commit\n"
             <<"STORAGE_SIMULATION_PASS: single-thread CPU/POSIX reference; GPU execution and live OS integration unverified\n";
}
void usage(){
    std::cerr<<"nse_store [--delta] COMMAND ...  (opt-in journal v2 deltas)\n"
             <<"nse_store --demo\n"
             <<"nse_store init JOURNAL\n"
             <<"nse_store put JOURNAL ASID ROWS COLS INPUT\n"
             <<"nse_store import JOURNAL ASID ROWS COLS ARCHIVE\n"
             <<"nse_store ls JOURNAL ASID\n"
             <<"nse_store read JOURNAL ASID HANDLE OFFSET LENGTH OUTPUT\n"
             <<"nse_store write JOURNAL ASID HANDLE OFFSET INPUT\n"
             <<"nse_store matvec JOURNAL ASID HANDLE VECTOR OUTPUT [BUDGET]\n"
             <<"nse_store grant JOURNAL ASID HANDLE TARGET RIGHTS\n"
             <<"nse_store revoke JOURNAL ASID HANDLE TARGET\n"
             <<"nse_store erase JOURNAL ASID HANDLE\n"
             <<"nse_store optimize JOURNAL ASID HANDLE\n";
}
}
int main(int argc,char** argv){
    try{
        if(argc==2&&std::string_view(argv[1])=="--demo"){demo();return 0;}
        if(argc==2&&std::string_view(argv[1])=="--help"){usage();return 0;}
        const bool delta=argc>1&&std::string_view(argv[1])=="--delta";
        if(delta){--argc;++argv;}
        if(argc<3){usage();return 2;}
        const std::string_view command=argv[1];const fs::path path=argv[2];
        if(command=="init"){
            if(argc!=3)throw std::invalid_argument("init expects exactly one journal path");
            initialize_journal(path);std::cout<<"initialized=true\n";return 0;
        }
        const bool valid=(command=="put"&&argc==7)||(command=="import"&&argc==7)||
            (command=="ls"&&argc==4)||(command=="read"&&argc==8)||(command=="write"&&argc==7)||
            (command=="matvec"&&(argc==7||argc==8))||(command=="grant"&&argc==7)||
            (command=="revoke"&&argc==6)||((command=="erase"||command=="optimize")&&argc==5);
        if(!valid){usage();return 2;}
        const uint32_t asid=u32(argv[3]);require_journal(path);
        nse::StorageOptions options;options.journal_delta=delta;nse::StorageService store(options,path);
        if(command=="put"||command=="import"){
            const uint32_t rows=u32(argv[4],true),cols=u32(argv[5],true);
            const uint64_t length=uint64_t(rows)*cols;
            if(length>options.max_logical_bytes)throw std::length_error("matrix exceeds logical storage limit");
            if(command=="put")print_object(store,store.create_bytes(read_file(argv[6],length),rows,cols,asid),asid);
            else{
                nse::ArchiveReader archive(argv[6]);
                if(archive.info().original_bytes!=length)throw std::invalid_argument("archive shape mismatch");
                print_object(store,store.create(archive.packed_matrix(),rows,cols,asid),asid);
            }
        }else if(command=="ls"){
            std::cout<<"handle,content_version,rows,cols,logical_bytes,stored_bytes,rights\n";
            for(const auto& cap:store.list(asid)){
                const auto info=store.info(cap,asid);
                std::cout<<info.handle<<','<<info.content_version<<','<<info.rows<<','<<info.cols<<','
                         <<info.logical_bytes<<','<<info.stored_bytes<<','<<cap.rights<<'\n';
            }
        }else{
            auto cap=store.capability(number(argv[4]),asid);
            if(command=="read"){
                const auto bytes=store.read(cap,asid,number(argv[5]),number(argv[6]));
                write_file_exclusive(argv[7],bytes);std::cout<<"written_bytes="<<bytes.size()<<'\n';
            }else if(command=="write"){
                const auto offset=number(argv[5]),length=store.info(cap,asid).logical_bytes;
                if(offset>length)throw std::invalid_argument("write offset exceeds object");
                cap=store.write(cap,asid,offset,read_file(argv[6],length-offset));print_object(store,cap,asid);
            }else if(command=="matvec"){
                const auto cols=store.info(cap,asid).cols;
                const nse::DispatchOptions dispatch{argc==8?number(argv[7]):UINT64_MAX};
                auto job=store.submit(cap,asid,read_file(argv[5],cols),dispatch);finish(job);
                const auto bytes=little_endian_output(job->result());write_file_exclusive(argv[6],bytes);
                std::cout<<"route="<<nse::compute_route_name(job->route())<<"\noutput_rows="<<job->result().size()
                         <<"\nwritten_bytes="<<bytes.size()<<'\n';
            }else if(command=="grant"){
                const auto target=u32(argv[5]);const auto shared=store.grant(cap,asid,target,u32(argv[6]));
                print_object(store,shared,target);
            }else if(command=="revoke"){
                store.revoke(cap,asid,u32(argv[5]));std::cout<<"revoked=true\njournal_sequence="<<store.journal_sequence()<<'\n';
            }else if(command=="erase"){
                store.erase(cap,asid);std::cout<<"erased=true\njournal_sequence="<<store.journal_sequence()<<'\n';
            }else{
                const auto previous=cap.content_version;cap=store.optimize(cap,asid);
                std::cout<<"optimized="<<(cap.content_version!=previous)<<'\n';print_object(store,cap,asid);
            }
        }
        return 0;
    }catch(const std::exception& error){std::cerr<<"nse_store: "<<error.what()<<'\n';return 1;}
}
