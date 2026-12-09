#include "nse/journal.h"
#include "nse/codec.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
namespace fs=std::filesystem;
using Bytes=std::vector<uint8_t>;
void check(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
template<class Function> void rejects(Function&& function,const char* message){
    bool rejected=false;
    try{function();}catch(const std::exception&){rejected=true;}
    check(rejected,message);
}
struct Temp {
    fs::path path=fs::temp_directory_path()/
        ("nse-journal-"+std::to_string(::getpid())+"-"+
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Temp(){check(fs::create_directory(path),"create journal test directory");}
    ~Temp(){std::error_code error;fs::remove_all(path,error);}
};
void save(const fs::path& path,const Bytes& bytes){
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    if(!bytes.empty())out.write(reinterpret_cast<const char*>(bytes.data()),std::streamsize(bytes.size()));
    check(bool(out),"write independent journal fixture");
}
Bytes load(const fs::path& path){
    std::ifstream in(path,std::ios::binary);check(bool(in),"read journal fixture");
    return Bytes(std::istreambuf_iterator<char>(in),{});
}
void put(Bytes& bytes,size_t offset,uint64_t value,size_t count){
    for(size_t i=0;i<count;++i)bytes.at(offset+i)=uint8_t(value>>(8*i));
}
uint64_t get(const Bytes& bytes,size_t offset,size_t count){
    uint64_t value=0;
    for(size_t i=0;i<count;++i)value|=uint64_t(bytes.at(offset+i))<<(8*i);
    return value;
}

void round_trip_and_lock(){
    Temp temp;const auto path=temp.path/"snapshots.nsej";
    Bytes payload(257);
    for(size_t i=0;i<payload.size();++i)payload[i]=uint8_t(i*37);
    {
        nse::SnapshotJournal journal(path);
        check(journal.sequence()==0&&journal.recover().empty()&&!journal.repaired_tail(),"new empty journal");
        journal.append(payload);
        check(journal.sequence()==1&&journal.recover()==payload,"acknowledged snapshot");
        rejects([&]{nse::SnapshotJournal second(path);},"second writer must fail under held lock");
        check(journal.recover()==payload&&!journal.poisoned(),"failed second writer does not affect owner");
        journal.append({});
        check(journal.sequence()==2&&journal.recover().empty(),"empty committed snapshot distinct from no commits");
    }
    {
        nse::SnapshotJournal reopened(path);
        check(reopened.sequence()==2&&reopened.recover().empty()&&!reopened.repaired_tail(),"reopen last empty commit");
        reopened.append({9,8,7});
    }
    {
        nse::SnapshotJournal reopened(path);
        check(reopened.sequence()==3&&reopened.recover()==Bytes({9,8,7}),"append after reopen");
    }
    const auto bytes=load(path);
    const Bytes magic={'N','S','E','J','N','L','1','\n'};
    check(std::equal(magic.begin(),magic.end(),bytes.begin()),"normative file magic");
    check(get(bytes,8,4)==1&&get(bytes,12,4)==32&&get(bytes,16,4)==40&&get(bytes,20,4)==32,
          "explicit wire version and record sizes");
    check(get(bytes,40,8)==1&&get(bytes,48,8)==257,"first record sequence and little-endian length");
    const auto link=temp.path/"alias";
    fs::create_symlink(path,link);
    rejects([&]{nse::SnapshotJournal journal(link);},"symlink journal path rejected");
    std::cout<<"journal round trip: binary/empty snapshots, reopen, writer lock, wire fields PASS\n";
}

void exhaustive_crash_prefixes(){
    Temp temp;const auto original=temp.path/"complete",trial=temp.path/"prefix";
    const std::vector<Bytes> snapshots={{1,2,3},{},Bytes(17,0xa5)};
    {
        nse::SnapshotJournal journal(original);
        for(const auto& snapshot:snapshots)journal.append(snapshot);
    }
    const auto complete=load(original);
    // These commit boundaries derive independently from the documented wire
    // sizes: 32-byte file header and 72 framing bytes per payload.
    const std::array<size_t,4> ends{{32,107,179,268}};
    check(complete.size()==ends.back(),"independent complete-log length");
    size_t recoveries=0,header_rejections=0;
    for(size_t cut=0;cut<=complete.size();++cut){
        const Bytes prefix(complete.begin(),complete.begin()+cut);save(trial,prefix);
        if(cut<32){
            rejects([&]{nse::SnapshotJournal journal(trial);},"truncated file header must not be silently reset");
            check(load(trial)==prefix,"invalid file header preserved");++header_rejections;continue;
        }
        size_t committed=0;
        while(committed<snapshots.size()&&ends[committed+1]<=cut)++committed;
        {
            nse::SnapshotJournal journal(trial);
            check(journal.sequence()==committed,"crash recovery chooses last complete commit");
            check(journal.recover()==(committed?snapshots[committed-1]:Bytes{}),"crash prefix snapshot equality");
            check(journal.repaired_tail()==(cut!=ends[committed]),"only incomplete final record is repaired");
            check(fs::file_size(trial)==ends[committed],"tail repaired to exact previous boundary");
            journal.append({4,5,6,7});
            check(journal.sequence()==committed+1,"sequence continues after tail repair");
        }
        {
            nse::SnapshotJournal journal(trial);
            check(journal.sequence()==committed+1&&journal.recover()==Bytes({4,5,6,7}),
                  "new commit is recoverable after repaired prefix");
            check(!journal.repaired_tail(),"newly appended recovered log is canonical");
        }
        ++recoveries;
    }
    check(recoveries==237&&header_rejections==32,"complete deterministic crash-prefix coverage");
    std::cout<<"journal crash simulation: "<<recoveries<<" recovered suffix cuts, "
             <<header_rejections<<" incomplete file headers rejected PASS\n";
}

void corruption_and_bounds(){
    Temp temp;const auto original=temp.path/"complete",trial=temp.path/"altered";
    {
        nse::SnapshotJournal journal(original);
        journal.append({1,2,3});journal.append({});journal.append(Bytes(17,0xa5));
    }
    const auto complete=load(original);
    for(size_t byte=0;byte<complete.size();++byte){
        auto altered=complete;altered[byte]^=1;save(trial,altered);
        rejects([&]{nse::SnapshotJournal journal(trial);},"complete record corruption must fail closed");
        check(load(trial)==altered,"complete corruption must not truncate valid later records");
    }
    auto altered=complete;
    // Recompute the header checksum after altering sequence to ensure rejection
    // comes from canonical sequencing, not merely from an old header CRC.
    put(altered,40,2,8);put(altered,68,nse::crc32(altered.data()+32,36),4);save(trial,altered);
    rejects([&]{nse::SnapshotJournal journal(trial);},"valid-checksum sequence gap rejected");
    altered=complete;put(altered,40,UINT64_MAX,8);
    put(altered,68,nse::crc32(altered.data()+32,36),4);save(trial,altered);
    rejects([&]{nse::SnapshotJournal journal(trial);},"sequence cannot jump to wrapped/sentinel value");
    altered=complete;altered.push_back(0xff);save(trial,altered);
    rejects([&]{nse::SnapshotJournal journal(trial);},"noncanonical trailing junk rejected");
    check(load(trial)==altered,"rejected trailing junk preserved");
    save(trial,Bytes{1,2,3,4,5});
    rejects([&]{nse::SnapshotJournal journal(trial);},"unrelated file rejected");
    check(load(trial)==Bytes({1,2,3,4,5}),"unrelated file not overwritten");
    const auto bounded=temp.path/"bounded";
    {
        nse::SnapshotJournal journal(bounded,8);
        rejects([&]{journal.append(Bytes(9));},"oversized append rejected before I/O");
        check(!journal.poisoned()&&journal.sequence()==0&&fs::file_size(bounded)==32,
              "argument rejection does not poison or alter journal");
        journal.append(Bytes(8,7));journal.append({});
    }
    rejects([&]{nse::SnapshotJournal journal(bounded,7);},"recovery enforces configured record bound");
    {
        nse::SnapshotJournal journal(bounded,8);
        check(journal.sequence()==2,"failed stricter reopen did not alter journal");
    }
    rejects([&]{nse::SnapshotJournal journal(temp.path/"too-large",uint64_t(UINT32_MAX)+1);},
            "unsupported CRC length bound rejected");
    check(!fs::exists(temp.path/"too-large"),"invalid policy rejected before file creation");
    std::cout<<"journal integrity: "<<complete.size()<<" complete-byte corruptions, sequencing and bounds PASS\n";
}

void failed_append_poisoning(){
    Temp temp;const auto path=temp.path/"short-write";
    const pid_t child=::fork();check(child>=0,"fork failure-injection child");
    if(child==0){
        try{
            // This deterministic Linux test constrains only the child process.
            // A 44-byte file permits the 32-byte header and 12 bytes of the
            // first record, then pwrite fails with EFBIG; no large disk filling.
            struct rlimit limit{};
            if(::getrlimit(RLIMIT_FSIZE,&limit)<0)_exit(11);
            limit.rlim_cur=44;
            if(::setrlimit(RLIMIT_FSIZE,&limit)<0)_exit(12);
            std::signal(SIGXFSZ,SIG_IGN);
            nse::SnapshotJournal journal(path);
            rejects([&]{journal.append(Bytes(32,0x7f));},"injected short append must fail");
            check(journal.poisoned()&&journal.sequence()==0,"failed I/O poisons acknowledged journal state");
            rejects([&]{journal.append({1});},"poisoned append must reject");
            rejects([&]{journal.recover();},"poisoned cached recovery must reject");
            _exit(0);
        }catch(...){_exit(13);}
    }
    int status=0;check(::waitpid(child,&status,0)==child,"wait failure-injection child");
    check(WIFEXITED(status)&&WEXITSTATUS(status)==0,"short-write poisoning child succeeded");
    check(fs::file_size(path)==44,"actual partial record was written");
    {
        nse::SnapshotJournal recovered(path);
        check(recovered.repaired_tail()&&recovered.sequence()==0&&recovered.recover().empty(),
              "reopen recovers from real failed append");
        recovered.append({5,6});
    }
    {
        nse::SnapshotJournal recovered(path);
        check(recovered.sequence()==1&&recovered.recover()==Bytes({5,6}),"post-failure new commit persists");
    }
    std::cout<<"journal I/O failure: partial pwrite, poisoned instance, reopen and resumed append PASS\n";
}
}

int main(){
    try{
        round_trip_and_lock();exhaustive_crash_prefixes();corruption_and_bounds();failed_append_poisoning();
        std::cout<<"snapshot journal PASS\n";return 0;
    }catch(const std::exception& error){std::cerr<<"snapshot journal FAIL: "<<error.what()<<'\n';return 1;}
}
