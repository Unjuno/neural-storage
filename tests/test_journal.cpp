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

// Independently recompute outer checksums after changing a delta field, so
// malformed input is rejected by the delta parser rather than the framing CRC.
void reframe(Bytes& bytes,size_t at){
    const size_t length=size_t(get(bytes,at+16,8)),footer=at+40+length;
    put(bytes,at+24,nse::crc32(bytes.data()+at+40,uint32_t(length)),4);
    put(bytes,at+36,nse::crc32(bytes.data()+at,36),4);
    put(bytes,footer+24,nse::crc32(bytes.data()+at,uint32_t(40+length)),4);
    put(bytes,footer+28,nse::crc32(bytes.data()+footer,28),4);
}

void adaptive_delta(){
    Temp temp;const auto path=temp.path/"delta",trial=temp.path/"trial";
    Bytes base(4096);
    uint32_t rng=123456789;
    for(auto& b:base){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;b=uint8_t(rng);}
    auto changed=base;changed[10]^=1;changed[11]^=2;changed[1000]^=3;changed.back()^=4;
    size_t first_end=0,second_end=0;
    {
        nse::SnapshotJournal j(path,8192);
        j.append_delta(base);first_end=fs::file_size(path);
        j.append_delta(changed);second_end=fs::file_size(path);
        check(j.recover()==changed&&j.sequence()==2,"delta acknowledgement");
        check(second_end-first_end==72+16+3*8+4,"independent sparse delta byte count");
    }
    auto complete=load(path);
    check(get(complete,32+28,4)==1&&get(complete,first_end+28,4)==2,"full base, delta kind");
    const size_t payload=first_end+40;
    check(get(complete,payload,4)==base.size()&&get(complete,payload+4,4)==changed.size()&&
          get(complete,payload+12,4)==3,"independent delta payload fields");
    // Every possible cut of the new record, not just selected boundaries.
    for(size_t cut=first_end;cut<=second_end;++cut){
        save(trial,Bytes(complete.begin(),complete.begin()+cut));
        const bool committed=cut==second_end;
        nse::SnapshotJournal j(trial,8192);
        check(j.sequence()==(committed?2u:1u)&&j.recover()==(committed?changed:base),"delta suffix recovery");
        check(j.repaired_tail()==(cut!=first_end&&!committed),"delta repair classification");
        check(fs::file_size(trial)==(committed?second_end:first_end),"delta exact truncation");
        if(!committed){j.append_delta(changed);check(j.recover()==changed,"append after delta repair");}
    }
    // Every byte of a complete delta record, including both CRCs and kind.
    for(size_t at=first_end;at<second_end;++at){
        auto bad=complete;bad[at]^=1;save(trial,bad);
        rejects([&]{nse::SnapshotJournal j(trial,8192);},"complete delta corruption accepted");
        check(load(trial)==bad,"corrupt delta file changed");
    }
    const std::vector<std::pair<size_t,uint32_t>> fields={
        {0,4095}, // wrong base length
        {4,8193}, // reconstructed length exceeds configured bound
        {8,0},    // incorrect result CRC
        {12,0},   // count omits trailing bytes
        {12,UINT32_MAX},
        {16,4096},// out of bounds offset
        {20,0},   // zero run length
        {20,UINT32_MAX},
        {26,10},  // second run overlaps first
        {26,4095},// third run becomes non-monotonic
    };
    for(const auto& field:fields){
        auto bad=complete;put(bad,payload+field.first,field.second,4);
        reframe(bad,first_end);save(trial,bad);
        rejects([&]{nse::SnapshotJournal j(trial,8192);},"malformed rechecksummed delta accepted");
        check(load(trial)==bad,"malformed delta file changed");
    }
    // Grow, shrink, repeat, full fallback, empty payload and mixed writer API.
    auto grown=changed;grown.insert(grown.end(),{0,0,1,0,2});
    auto shrunk=grown;shrunk.resize(3000);
    auto different=shrunk;for(auto& b:different)b^=255;
    {
        nse::SnapshotJournal j(path,8192);
        auto at=fs::file_size(path);
        j.append_delta(grown);check(j.recover()==grown,"delta grow");
        auto after=fs::file_size(path);check(after-at==72+16+8+5,"growth includes literal zero bytes");
        j.append_delta(shrunk);at=fs::file_size(path);
        check(at-after==72+16&&j.recover()==shrunk,"delta shrink without runs");
        j.append_delta(shrunk);after=fs::file_size(path);
        check(after-at==72+16,"identical snapshot delta");
        j.append_delta(different);at=fs::file_size(path);
        check(at-after==72+different.size(),"dense changes must use full fallback");
        j.append_delta({});check(j.recover().empty(),"empty full fallback");
        j.append(base);check(j.recover()==base,"legacy append after deltas");
        check(j.sequence()==8,"mixed sequence");
        rejects([&]{j.append_delta(Bytes(8193));},"oversized adaptive append accepted");
        check(j.sequence()==8&&!j.poisoned(),"pre-I/O adaptive error changed state");
    }
    {
        nse::SnapshotJournal j(path,8192);
        check(j.sequence()==8&&j.recover()==base&&!j.repaired_tail(),"mixed chain replay");
    }
    // A growth delta with its final literal moved beyond the base must reject
    // even if the missing appended bytes would have been zero.
    const auto extension=temp.path/"extension";size_t start;
    {nse::SnapshotJournal j(extension,8192);j.append(base);
     grown=base;grown.insert(grown.end(),{0,0,0});
     start=fs::file_size(extension);j.append_delta(grown);}
    auto bad=load(extension);
    // Set result length one larger, and move the run one byte forward:
    // bounds still hold but the first new byte is uncovered.
    put(bad,start+40+4,grown.size()+1,4);put(bad,start+40+16,base.size()+1,4);
    reframe(bad,start);save(trial,bad);
    rejects([&]{nse::SnapshotJournal j(trial,8192);},"uncovered extension accepted");
    // First record may never be a delta, regardless of valid outer checksums.
    bad=complete;put(bad,32+28,2,4);reframe(bad,32);save(trial,bad);
    rejects([&]{nse::SnapshotJournal j(trial,8192);},"first delta without base accepted");
    std::cout<<"adaptive journal: "<<second_end-first_end+1<<" suffix cuts, "
             <<second_end-first_end<<" byte corruptions, "<<fields.size()
             <<" rechecksummed malformed fields, growth/shrink/fallback PASS\n";
}

void randomized_delta_chain(){
    Temp temp;const auto path=temp.path/"chain";
    Bytes expected(2048,0);
    uint32_t rng=20261210;
    auto random=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;};
    uint64_t sequence=0;
    for(unsigned batch=0;batch<16;++batch){
        nse::SnapshotJournal j(path,8192);
        check(j.sequence()==sequence&&j.recover()==(sequence?expected:Bytes{}),"random chain reopen");
        for(unsigned step=0;step<16;++step){
            switch(random()%6){
            case 0:
                expected.resize(random()%4097);break;
            case 1:
                for(auto& b:expected)b=uint8_t(random());
                break;
            case 2:
                expected.insert(expected.end(),random()%32,uint8_t(random()));break;
            case 3:
                if(!expected.empty()){
                    const size_t off=random()%expected.size();
                    const size_t n=std::min<size_t>(random()%64,expected.size()-off);
                    for(size_t i=off;i<off+n;++i)expected[i]=uint8_t(random());
                }
                break;
            case 4:
                if(!expected.empty())expected[random()%expected.size()]^=255;
                break;
            default: break;
            }
            const auto before=fs::file_size(path);
            j.append_delta(expected);++sequence;
            check(j.recover()==expected&&j.sequence()==sequence,"random chain append");
            check(fs::file_size(path)-before<=72+expected.size(),"adaptive record larger than full");
        }
    }
    nse::SnapshotJournal reopened(path,8192);
    check(reopened.sequence()==256&&reopened.recover()==expected,"random chain final reopen");
    std::cout<<"adaptive journal: 256 seeded mutation commits, 17 open/replay checks PASS\n";
}
void failed_delta_append(){
    Temp temp;const auto path=temp.path/"short-delta";
    Bytes base(4096,23),changed=base;changed[77]=11;
    {nse::SnapshotJournal j(path);j.append(base);}
    const auto end=fs::file_size(path);
    const pid_t child=::fork();check(child>=0,"fork delta failure child");
    if(child==0){
        try{
            struct rlimit limit{};
            if(::getrlimit(RLIMIT_FSIZE,&limit)<0)_exit(11);
            // Complete delta header plus only 5 payload bytes fit.
            limit.rlim_cur=end+45;
            if(::setrlimit(RLIMIT_FSIZE,&limit)<0)_exit(12);
            std::signal(SIGXFSZ,SIG_IGN);
            nse::SnapshotJournal j(path);
            rejects([&]{j.append_delta(changed);},"delta short write must fail");
            check(j.poisoned()&&j.sequence()==1,"delta write did not poison");
            rejects([&]{j.recover();},"poisoned delta recovery");
            rejects([&]{j.append_delta(changed);},"poisoned delta append");
            _exit(0);
        }catch(...){_exit(13);}
    }
    int status=0;check(::waitpid(child,&status,0)==child,"wait delta failure child");
    check(WIFEXITED(status)&&WEXITSTATUS(status)==0,"delta failure child did not pass");
    check(fs::file_size(path)==end+45,"actual partial delta written");
    {nse::SnapshotJournal j(path);check(j.repaired_tail()&&j.sequence()==1&&j.recover()==base,"recover failed delta");
     check(fs::file_size(path)==end,"truncate failed delta");j.append_delta(changed);}
    {nse::SnapshotJournal j(path);check(j.sequence()==2&&j.recover()==changed&&!j.repaired_tail(),"resume after failed delta");}
    std::cout<<"adaptive journal: actual short delta pwrite, poisoning, recovery and retry PASS\n";
}

void compaction_and_failure_safety(){
    Temp temp;const auto path=temp.path/"compact.nsej";
    Bytes snap(2048,0x3c);
    for(size_t i=0;i<snap.size();++i)snap[i]=uint8_t((i*17+5)&255);
    {
        nse::SnapshotJournal j(path,8192);
        check(!j.compact(),"empty journal compact must be no-op");
        j.append(snap);
        check(!j.compact(),"single canonical record compact must be no-op");
        for(unsigned step=0;step<8;++step){
            snap[step*100]^=0xff;
            j.append_delta(snap);
        }
        const uint64_t before_size=fs::file_size(path);
        check(j.sequence()==9&&before_size>32+72+snap.size(),"pre-compaction history present");
        check(j.compact(),"multi-record journal must compact");
        const uint64_t expected_size=32+72+snap.size();
        check(j.sequence()==1&&j.valid_end()==expected_size&&!j.repaired_tail()&&!j.poisoned(),
              "post-compaction in-memory state");
        check(fs::file_size(path)==expected_size,"post-compaction exact file size");
        check(!j.compact(),"second consecutive compact must be no-op");
        // Exclusive writer lock must remain active on the replaced inode.
        rejects([&]{nse::SnapshotJournal other(path,8192);},"lock lost after compaction");
        // Post-compaction appends (delta and full) must continue seamlessly.
        snap[0]^=0x55;
        j.append_delta(snap);
        check(j.sequence()==2&&j.recover()==snap,"delta append after compaction");
    }
    // Reopen and verify wire format is canonical v1 full at record 1.
    const auto wire=load(path);
    check(get(wire,32+8,8)==1&&get(wire,32+28,4)==1,"compacted first record is canonical v1 full");
    {
        nse::SnapshotJournal reopened(path,8192);
        check(reopened.sequence()==2&&reopened.recover()==snap&&!reopened.repaired_tail(),"reopen after compaction");
    }
    // Ensure no temporary compaction files remain in the parent directory.
    size_t file_count=0;
    for(const auto& entry:fs::directory_iterator(temp.path)){(void)entry;++file_count;}
    check(file_count==1,"leftover temporary file after compaction");

    // Pre-rename write failure (RLIMIT_FSIZE) must leave the original journal
    // healthy, intact, and free of temporary files.
    const uint64_t intact_size=fs::file_size(path);
    const pid_t child=::fork();check(child>=0,"fork compact failure child");
    if(child==0){
        try{
            struct rlimit limit{};
            if(::getrlimit(RLIMIT_FSIZE,&limit)<0)_exit(21);
            limit.rlim_cur=64; // smaller than 32+72+2048 so temp write fails with EFBIG
            if(::setrlimit(RLIMIT_FSIZE,&limit)<0)_exit(22);
            std::signal(SIGXFSZ,SIG_IGN);
            nse::SnapshotJournal j(path,8192);
            rejects([&]{j.compact();},"compact must fail when temp write hits EFBIG");
            check(!j.poisoned()&&j.sequence()==2&&j.recover()==snap,
                  "pre-rename compact failure must not poison or alter state");
            _exit(0);
        }catch(...){_exit(23);}
    }
    int status=0;check(::waitpid(child,&status,0)==child,"wait compact failure child");
    check(WIFEXITED(status)&&WEXITSTATUS(status)==0,"compact failure child did not pass");
    check(fs::file_size(path)==intact_size,"original journal altered on failed compact");
    file_count=0;
    for(const auto& entry:fs::directory_iterator(temp.path)){(void)entry;++file_count;}
    check(file_count==1,"leftover temp file after failed compact");
    {
        nse::SnapshotJournal reopened(path,8192);
        check(reopened.sequence()==2&&reopened.recover()==snap,"reopen after failed compact");
    }
    std::cout<<"journal compaction: exact v1 rewrite, lock continuity, post-compact delta and EFBIG rollback PASS\n";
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
        round_trip_and_lock();exhaustive_crash_prefixes();corruption_and_bounds();adaptive_delta();randomized_delta_chain();failed_delta_append();compaction_and_failure_safety();failed_append_poisoning();
        std::cout<<"snapshot journal PASS\n";return 0;
    }catch(const std::exception& error){std::cerr<<"snapshot journal FAIL: "<<error.what()<<'\n';return 1;}
}
