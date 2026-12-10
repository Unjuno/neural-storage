#include "nse/storage.h"
#include "nse/storage_image.h"
#include "nse/journal.h"
#include "compute_fixture.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <set>

namespace {
using compute_test::check;
using nse::JobStatus;
using nse::StorageCapability;
using nse::StorageService;

template<class F> void rejects(F&& f,const char* message){
    bool rejected=false;
    try{f();}catch(const std::exception&){rejected=true;}
    check(rejected,message);
}
nse::StorageOptions options(uint64_t arena=1u<<20,uint64_t logical=1u<<20,
                            uint32_t objects=8,uint32_t grants=8){
    nse::StorageOptions out;
    out.arena_bytes=arena;out.max_logical_bytes=logical;out.max_objects=objects;out.max_grants=grants;
    return out;
}
std::vector<int64_t> oracle(const std::vector<uint8_t>& bytes,uint32_t rows,uint32_t cols,
                            const std::vector<uint8_t>& x){
    check(bytes.size()==uint64_t(rows)*cols&&x.size()==cols,"test oracle shape");
    std::vector<int64_t> output(rows,0);
    for(uint32_t row=0;row<rows;++row)for(uint32_t col=0;col<cols;++col){
        const int a=int(bytes[size_t(row)*cols+col]),b=int(x[col]);
        output[row]+=int64_t(a<128?a:a-256)*(b<128?b:b-256);
    }
    return output;
}
std::vector<uint8_t> slice(const std::vector<uint8_t>& bytes,size_t offset,size_t length){
    return {bytes.begin()+offset,bytes.begin()+offset+length};
}
void complete(const std::shared_ptr<nse::ComputeJob>& job,const std::vector<int64_t>& expected){
    check(job->status()==JobStatus::Queued&&!job->terminal(),"new job must be queued");
    rejects([&]{job->route();},"route exposed before preparation");
    rejects([&]{job->result();},"result exposed before preparation");
    job->step();check(job->status()==JobStatus::Prepared,"prepare phase did not complete");
    (void)job->route();rejects([&]{job->result();},"result exposed after preparation");
    job->step();check(job->status()==JobStatus::Computed,"compute phase did not complete");
    rejects([&]{job->result();},"unpublished computed result exposed");
    job->step();check(job->status()==JobStatus::Completed&&job->terminal(),"publish phase did not complete");
    check(job->result()==expected&&job->error().empty(),"published result differs from dense oracle");
    job->step();job->cancel();
    check(job->status()==JobStatus::Completed&&job->result()==expected,"terminal completion changed");
}

struct TemporaryDirectory {
    std::filesystem::path path;
    TemporaryDirectory(){
        std::string pattern=(std::filesystem::temp_directory_path()/"nse-storage-test-XXXXXX").string();
        std::vector<char> name(pattern.begin(),pattern.end());name.push_back('\0');
        const auto result=::mkdtemp(name.data());
        if(!result)throw std::runtime_error("cannot create storage test directory");
        path=result;
    }
    ~TemporaryDirectory(){std::error_code ignored;std::filesystem::remove_all(path,ignored);}
};
std::vector<uint8_t> file_bytes(const std::filesystem::path& path){
    std::ifstream file(path,std::ios::binary);
    if(!file)throw std::runtime_error("test file read failed");
    return {std::istreambuf_iterator<char>(file),std::istreambuf_iterator<char>()};
}
void put_file(const std::filesystem::path& path,const std::vector<uint8_t>& bytes,size_t length){
    std::ofstream file(path,std::ios::binary|std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()),std::streamsize(length));
    file.close();if(!file)throw std::runtime_error("test file write failed");
}
nse::PackedMatrix raw_matrix(const std::vector<uint8_t>& plain){
    nse::PackedMatrix packed;packed.logical_bytes=plain.size();packed.payload=plain;
    for(uint64_t at=0;at<plain.size();at+=nse::kPageSize){
        const uint32_t n=uint32_t(std::min<uint64_t>(nse::kPageSize,plain.size()-at));
        packed.pages.push_back({at,n,0,nse::crc32(plain.data()+at,n),0});
    }
    return packed;
}

void storage_roundtrip_and_cow(){
    StorageService store(options());auto fixture=compute_test::mixed();
    const auto bytes=fixture.plain,x=fixture.x;
    auto cap=store.create(fixture.packed,fixture.rows,fixture.cols,11);
    fixture.packed=nse::PackedMatrix{};
    const auto info=store.info(cap,11);
    check(info.rows==fixture.rows&&info.cols==fixture.cols&&info.logical_bytes==bytes.size()&&
          info.owner==11&&!info.reserved&&info.stored_bytes>0,"import metadata mismatch");
    check(store.read(cap,11,0,bytes.size())==bytes,"mixed-codec import changed bytes");
    for(const auto& range:std::vector<std::pair<size_t,size_t>>{{0,0},{bytes.size(),0},{0,17},{4090,28},{8191,5000},{bytes.size()-3,3}})
        check(store.read(cap,11,range.first,range.second)==slice(bytes,range.first,range.second),"read range mismatch");
    rejects([&]{store.read(cap,11,bytes.size()+1,0);},"read beyond EOF accepted");
    rejects([&]{store.read(cap,11,1,UINT64_MAX);},"overflowing read accepted");
    rejects([&]{store.read(cap,11,UINT64_MAX,1);},"overflowing read offset accepted");
    check(store.write(cap,11,bytes.size(),{}).content_version==cap.content_version,"empty write created a version");

    auto submitted=x;auto pinned=store.submit(cap,11,submitted);submitted.clear();
    const auto old=cap;std::vector<uint8_t> patch(57);
    for(size_t i=0;i<patch.size();++i)patch[i]=uint8_t(211+i);
    auto changed=bytes;std::copy(patch.begin(),patch.end(),changed.begin()+4080);
    cap=store.write(cap,11,4080,patch);
    check(cap.handle==old.handle&&cap.content_version>old.content_version,"COW did not preserve identity and advance content");
    rejects([&]{store.read(old,11,0,1);},"old content capability remains readable");
    check(store.read(cap,11,0,changed.size())==changed,"cross-page COW changed wrong bytes");
    check(store.arena_used_bytes()>store.current_object_bytes(),"queued job did not pin old storage");
    complete(pinned,oracle(bytes,fixture.rows,fixture.cols,x));
    check(pinned->content_version()==old.content_version,"pinned job changed content version");
    check(store.arena_used_bytes()==store.current_object_bytes(),"old extent retained after job completion");
    complete(store.submit(cap,11,x),oracle(changed,fixture.rows,fixture.cols,x));
    rejects([&]{store.write(cap,11,changed.size(),{1});},"write beyond EOF accepted");
    rejects([&]{store.write(cap,11,UINT64_MAX,{1});},"overflowing write offset accepted");
    check(store.read(cap,11,0,changed.size())==changed,"rejected write modified current object");

    std::vector<uint8_t> zeros(16384,0);
    auto raw=store.create(raw_matrix(zeros),4,4096,12);
    const auto before=store.info(raw,12);
    const auto optimized=store.optimize(raw,12);
    const auto after=store.info(optimized,12);
    check(after.stored_bytes<before.stored_bytes&&optimized.content_version>raw.content_version,"optimization did not shrink raw zero pages");
    check(store.read(optimized,12,0,zeros.size())==zeros,"optimization changed logical bytes");
    rejects([&]{store.read(raw,12,0,1);},"pre-optimization capability remained current");
    check(store.optimize(optimized,12).content_version==optimized.content_version,"equal-size optimization created unnecessary version");
    auto trained=store.create_bytes(zeros,4,4096,13);
    check(store.info(trained,13).stored_bytes<zeros.size()&&store.read(trained,13,0,zeros.size())==zeros,
          "create_bytes failed lossless trained storage");
    std::cout<<"storage bytes: mixed import, ranges, cross-page COW, old pins and optimization PASS\n";
}

void capability_lifecycle(){
    StorageService store(options(8192,128,2,4));
    const std::vector<uint8_t> bytes{0,127,128,255,1,2,3,4,5,6,7,8,9,10,11,12},x{128,3,127,255};
    auto owner=store.create_bytes(bytes,4,4,1);
    auto guest=store.grant(owner,1,2,nse::Read|nse::Compute);
    check(store.read(guest,2,0,bytes.size())==bytes,"read grant ineffective");
    rejects([&]{store.write(guest,2,0,{1});},"read/compute grant permitted write");
    rejects([&]{store.grant(guest,2,3,nse::Read);},"guest granted management rights");
    rejects([&]{store.read(guest,1,0,1);},"caller ASID mismatch accepted");
    auto forged=guest;forged.rights|=nse::Write;
    rejects([&]{store.write(forged,2,0,{1});},"widened capability rights accepted");
    forged=guest;++forged.session;
    rejects([&]{store.read(forged,2,0,1);},"foreign capability session accepted");
    auto job=store.submit(guest,2,x);job->step();job->step();
    check(job->status()==JobStatus::Computed,"revocation fixture not computed");
    store.revoke(owner,1,2);job->step();
    check(job->status()==JobStatus::Cancelled&&!job->error().empty(),"revocation did not suppress publication");
    rejects([&]{job->result();},"revoked computed output published");
    rejects([&]{store.read(guest,2,0,1);},"revoked capability remained valid");
    rejects([&]{store.capability(owner.handle,2);},"revoked ASID received new capability");
    const auto regranted=store.grant(owner,1,2,nse::Read|nse::Compute);
    check(regranted.access_epoch>guest.access_epoch,"regrant reused old epoch");
    rejects([&]{store.read(guest,2,0,1);},"old capability revived after regrant");
    complete(store.submit(regranted,2,x),oracle(bytes,4,4,x));
    check(store.list(2).size()==1&&store.list(3).empty(),"list bypassed rights");
    rejects([&]{store.grant(owner,1,1,nse::Read);},"owner grant changed owner rights");
    rejects([&]{store.grant(owner,1,3,nse::Manage);},"management delegated to guest");
    rejects([&]{store.revoke(owner,1,1);},"owner revoked itself");

    auto cancelled=store.submit(owner,1,x);cancelled->cancel();cancelled->cancel();cancelled->step();
    check(cancelled->status()==JobStatus::Cancelled,"explicit cancellation not terminal");
    rejects([&]{cancelled->result();},"cancelled job published output");
    auto failed=store.submit(owner,1,x,{0});failed->step();
    check(failed->status()==JobStatus::Failed&&!failed->error().empty(),"infeasible compute budget did not fail");
    rejects([&]{failed->result();},"failed job published output");

    auto old_job=store.submit(owner,1,x);const auto old_handle=owner.handle;
    store.erase(owner,1);
    check(store.current_object_bytes()==0&&store.arena_used_bytes()>0,"erase reclaimed a pinned version");
    const std::vector<uint8_t> replacement(16,23);
    auto reused=store.create_bytes(replacement,4,4,1);
    check(uint32_t(reused.handle)==uint32_t(old_handle)&&(reused.handle>>32)>(old_handle>>32),"slot reuse did not advance generation");
    rejects([&]{store.capability(old_handle,1);},"old generation resolved after reuse");
    old_job->step();check(old_job->status()==JobStatus::Cancelled,"deleted job survived slot reuse");
    check(store.arena_used_bytes()==store.current_object_bytes(),"deleted job pin leaked");
    check(store.read(reused,1,0,16)==replacement,"old job changed reused slot");

    StorageService other(options(8192,128,2,4));
    const auto other_cap=other.create_bytes(replacement,4,4,1);
    check(other_cap.handle==reused.handle||other_cap.session!=reused.session,"session identity fixture");
    rejects([&]{other.read(reused,1,0,1);},"capability accepted by another service");
    std::shared_ptr<nse::ComputeJob> closed;
    {StorageService temporary(options(8192,128,2,4));auto c=temporary.create_bytes(bytes,4,4,1);closed=temporary.submit(c,1,x);}
    closed->step();check(closed->status()==JobStatus::Cancelled,"job executed after service destruction");
    auto moving_job=other.submit(other_cap,1,x);StorageService moved(std::move(other));
    complete(moving_job,oracle(replacement,4,4,x));
    rejects([&]{other.list(1);},"moved-from service remains active");
    std::cout<<"storage identity: rights/epochs, sessions, slot generations, cancellation and publication PASS\n";
}

void limits_and_scheduler(){
    const std::vector<uint8_t> bytes(16,7),x(4,128);
    // One 16-byte raw object image is 64 B header +24 B descriptor +16 B data.
    StorageService tight(options(104,128,2,2));
    auto cap=tight.create_bytes(bytes,4,4,1);
    check(tight.arena_used_bytes()==104,"independent object-image size mismatch");
    rejects([&]{tight.write(cap,1,0,{9});},"COW ignored simultaneous old/new extent requirement");
    rejects([&]{tight.create_bytes(bytes,4,4,1);},"arena overflow published object");
    check(tight.list(1).size()==1&&tight.info(cap,1).content_version==cap.content_version&&
          tight.read(cap,1,0,16)==bytes&&tight.arena_used_bytes()==104,"failed allocation changed live state");

    StorageService bounded(options(8192,128,1,2));auto b=bounded.create_bytes(bytes,4,4,1);
    rejects([&]{bounded.create_bytes(bytes,4,4,2);},"object table limit ignored");
    rejects([&]{bounded.create_bytes(std::vector<uint8_t>(129),1,129,1);},"logical byte bound ignored");
    auto grant=bounded.grant(b,1,2,nse::Read);
    rejects([&]{bounded.grant(b,1,3,nse::Read);},"grant table limit ignored");
    bounded.revoke(b,1,2);
    rejects([&]{bounded.grant(b,1,3,nse::Read);},"revoked epoch tombstone lost its bound");
    check(bounded.grant(b,1,2,nse::Read).access_epoch>grant.access_epoch,"existing grant could not be renewed");
    check(bounded.list(3).empty()&&bounded.read(b,1,0,16)==bytes,"failed grant partially published");
    StorageService empty(options(8192,128,1,2));
    auto corrupt=raw_matrix(bytes);corrupt.pages[0].crc^=1;
    rejects([&]{empty.create(corrupt,4,4,1);},"corrupt import published");
    check(empty.list(1).empty()&&empty.arena_used_bytes()==0,"invalid import leaked visible state");
    auto first=empty.create_bytes(bytes,4,4,1);
    check((first.handle>>32)==1&&first.content_version==1,"failed import consumed a published generation/version");
    rejects([&]{empty.submit(first,1,{});},"invalid compute input submitted");
    rejects([]{StorageService invalid(options(0,128,1,2));},"zero arena accepted");
    rejects([]{StorageService invalid(options(8192,128,0,2));},"zero object limit accepted");
    rejects([]{StorageService invalid(options(8192,128,1,0));},"zero grant limit accepted");

    nse::StorageScheduler scheduler(5);
    auto low=empty.submit(first,1,x),middle=empty.submit(first,1,x),other=empty.submit(first,1,x);
    auto high_a=empty.submit(first,1,x),high_b=empty.submit(first,1,x);
    scheduler.submit(low,3);scheduler.submit(other,2);scheduler.submit(middle,1);
    scheduler.submit(high_a,0);scheduler.submit(high_b,0);
    rejects([&]{scheduler.submit(high_a,1);},"duplicate scheduled job accepted");
    rejects([&]{scheduler.submit(empty.submit(first,1,x),0);},"scheduler capacity exceeded");
    rejects([&]{scheduler.submit(nullptr,0);},"null scheduler job accepted");
    rejects([&]{scheduler.submit(empty.submit(first,1,x),4);},"unknown priority accepted");
    check(scheduler.pending()==5,"scheduler pending count");
    scheduler.tick();check(high_a->status()==JobStatus::Prepared&&high_b->status()==JobStatus::Queued,"priority or first round-robin slot wrong");
    scheduler.tick();check(high_b->status()==JobStatus::Prepared&&high_a->status()==JobStatus::Prepared,"same-priority round-robin wrong");
    for(unsigned i=0;i<4;++i)check(scheduler.tick(),"high-priority work disappeared");
    check(high_a->status()==JobStatus::Completed&&high_b->status()==JobStatus::Completed&&middle->status()==JobStatus::Queued,
          "strict priority phases interleaved incorrectly");
    for(unsigned i=0;i<3;++i)scheduler.tick();
    check(middle->status()==JobStatus::Completed&&other->status()==JobStatus::Queued,"priority one order wrong");
    for(unsigned i=0;i<3;++i)scheduler.tick();
    check(other->status()==JobStatus::Completed&&low->status()==JobStatus::Queued,"priority two order wrong");
    for(unsigned i=0;i<3;++i)scheduler.tick();
    check(low->status()==JobStatus::Completed&&scheduler.pending()==0&&!scheduler.tick(),"scheduler did not drain");
    for(const auto& job:{low,middle,other,high_a,high_b})check(job->result()==oracle(bytes,4,4,x),"scheduled output mismatch");
    rejects([&]{scheduler.submit(low);},"terminal job rescheduled");
    auto cancelled=empty.submit(first,1,x);scheduler.submit(cancelled);cancelled->cancel();
    check(scheduler.pending()==0&&!scheduler.tick(),"cancelled queued job remained runnable");
    rejects([]{nse::StorageScheduler bad(0);},"zero scheduler capacity accepted");
    std::cout<<"storage limits: no partial publication, COW capacity and four-priority scheduling PASS\n";
}

void persistence_and_torn_commit(bool delta=false){
    TemporaryDirectory temp;const auto path=temp.path/"state.journal";
    auto configuration=options(8192,128,4,4);configuration.journal_delta=delta;
    std::vector<uint8_t> a(16,5),b(32,17),changed=a;changed[3]=255;
    StorageCapability old_a{},old_guest{},old_b{},current_c{};uint64_t sequence=0;
    {
        StorageService store(configuration,path);
        old_a=store.create_bytes(a,4,4,1);old_b=store.create_bytes(b,4,8,2);
        old_guest=store.grant(old_a,1,7,nse::Read|nse::Compute);
        store.erase(old_b,2);current_c=store.create_bytes(b,4,8,2);
        old_a=store.write(old_a,1,3,{255});store.revoke(old_a,1,7);
        const auto fresh=store.grant(old_a,1,7,nse::Read);
        check(fresh.access_epoch>old_guest.access_epoch,"persistent grant epoch fixture");
        sequence=store.journal_sequence();check(sequence==8,"unexpected commit count");
        rejects([&]{StorageService concurrent(configuration,path);},"journal permitted two writers");
    }
    {
        StorageService store(configuration,path);
        check(store.journal_sequence()==sequence&&!store.repaired_tail(),"complete state did not recover exactly");
        rejects([&]{store.read(old_a,1,0,1);},"old-session owner capability survived reopen");
        rejects([&]{store.read(old_guest,7,0,1);},"old-session guest capability survived reopen");
        const auto owner=store.capability(old_a.handle,1),guest=store.capability(old_a.handle,7);
        check(owner.content_version==old_a.content_version&&owner.session!=old_a.session&&guest.rights==nse::Read,
              "recovery lost version/session/rights state");
        check(store.read(owner,1,0,16)==changed&&store.read(guest,7,0,16)==changed,"recovery changed bytes");
        check(store.list(1).size()==1&&store.list(2).size()==1&&store.list(7).size()==1&&store.list(9).empty(),"recovered list rights mismatch");
        rejects([&]{store.capability(old_b.handle,2);},"recovery revived prior slot generation");
        const auto c=store.capability(current_c.handle,2);store.erase(c,2);
        const auto next=store.create_bytes(b,4,8,2);
        check(uint32_t(next.handle)==uint32_t(c.handle)&&(next.handle>>32)>(c.handle>>32),"generation not durable across reuse/reopen");
        check(store.arena_used_bytes()==store.current_object_bytes(),"recovered arena accounting mismatch");
    }

    const auto source=temp.path/"torn-source.journal";uint64_t first_end=0;StorageCapability original{};
    {
        StorageService store(configuration,source);original=store.create_bytes(a,4,4,1);
        first_end=std::filesystem::file_size(source);store.write(original,1,3,{255});
    }
    const auto complete_bytes=file_bytes(source);const size_t last_size=complete_bytes.size()-size_t(first_end);
    const std::vector<size_t> cuts={1,39,40,last_size/2,last_size-1};
    for(size_t i=0;i<cuts.size();++i){
        const auto torn=temp.path/("torn-"+std::to_string(i));put_file(torn,complete_bytes,size_t(first_end)+cuts[i]);
        {
            StorageService store(configuration,torn);
            check(store.repaired_tail()&&store.journal_sequence()==1,"incomplete commit was published or not repaired");
            auto cap=store.capability(original.handle,1);
            check(cap.content_version==original.content_version&&store.read(cap,1,0,16)==a,"torn commit changed recovered state");
            cap=store.write(cap,1,0,{91});
            check(cap.content_version==2&&store.journal_sequence()==2,"append after repaired tail failed");
        }
        StorageService reopened(configuration,torn);auto expected=a;expected[0]=91;
        check(reopened.read(reopened.capability(original.handle,1),1,0,16)==expected,"repaired journal did not persist subsequent update");
    }
    auto corrupt=complete_bytes;corrupt[size_t(first_end)+40]^=1;
    const auto bad=temp.path/"bad-committed.journal";put_file(bad,corrupt,corrupt.size());
    rejects([&]{StorageService rejected(configuration,bad);},"corrupt complete record was silently recovered");
    check(file_bytes(bad)==corrupt,"rejected corrupt log was rewritten");
    std::cout<<"storage persistence: reopen, rights/generations, exclusive writer and five torn-commit points PASS\n";
}

void persisted_generation_retirement(){
    TemporaryDirectory temp;const auto original=temp.path/"erased.journal";
    const auto configuration=options(8192,128,4,4);
    {
        StorageService store(configuration,original);
        const auto cap=store.create_bytes(std::vector<uint8_t>(16,7),4,4,1);store.erase(cap,1);
    }
    std::vector<uint8_t> state;
    {nse::SnapshotJournal journal(original);state=journal.recover();}
    check(state.size()>=68,"retirement snapshot fixture too short");
    // Explicit state layout: 24-byte header, then generation/live/retired/owner.
    // Alter only the dead slot's generation and retirement flag. The outer
    // journal record and inner state CRC remain valid, isolating canonicality.
    for(size_t i=24;i<28;++i)state[i]=255;
    auto checksum=[](std::vector<uint8_t>& bytes){
        const uint32_t crc=nse::storage_image_detail::crc(bytes.data(),bytes.size()-4);
        for(unsigned i=0;i<4;++i)bytes[bytes.size()-4+i]=uint8_t(crc>>(8*i));
    };
    checksum(state);const auto base=file_bytes(original);
    const auto invalid=temp.path/"unretired-max.journal";put_file(invalid,base,base.size());
    {nse::SnapshotJournal journal(invalid);journal.append(state);}
    const auto before=file_bytes(invalid);
    rejects([&]{StorageService store(configuration,invalid);},"exhausted dead generation recovered without retirement");
    check(file_bytes(invalid)==before,"invalid retirement snapshot was silently rewritten");

    state[32]=1;state[33]=state[34]=state[35]=0;checksum(state);
    const auto valid=temp.path/"retired-max.journal";put_file(valid,base,base.size());
    {nse::SnapshotJournal journal(valid);journal.append(state);}
    StorageService recovered(configuration,valid);
    check(recovered.list(1).empty()&&recovered.arena_used_bytes()==0,"canonical retired empty state did not recover");
    const auto created=recovered.create_bytes(std::vector<uint8_t>(16,9),4,4,1);
    check(uint32_t(created.handle)==1&&(created.handle>>32)==1,"retired slot reused or generation wrapped");
    check(created.content_version==2,"retirement altered next content version");
    std::cout<<"storage recovery: exhausted generation canonicality and permanent slot retirement PASS\n";
}

void compact_snapshot_and_cache(){
    TemporaryDirectory temp;const auto path=temp.path/"compact.journal";
    auto configuration=options(1u<<20,1u<<20,1024,8);
    configuration.max_prepared_cache_bytes=1u<<20;
    StorageCapability a{},b{};
    std::vector<uint8_t> plain(8192),x(256,7);
    for(size_t i=0;i<plain.size();++i)plain[i]=uint8_t(i);
    uint64_t stored=0;
    {
        StorageService store(configuration,path);
        a=store.create_bytes(plain,32,256,1);stored=store.info(a,1).stored_bytes;
        auto first=store.submit(a,1,x);complete(first,oracle(plain,32,256,x));
        check(!first->reused_preparation()&&store.prepared_cache_charge()>0&&
              store.prepared_cache_charge()<=configuration.max_prepared_cache_bytes,"cache first admission");
        x[0]^=255;auto second=store.submit(a,1,x);complete(second,oracle(plain,32,256,x));
        check(second->reused_preparation(),"same-version plan not reused");
        // A different execution budget cannot inherit another plan.
        auto limited=store.submit(a,1,x,{0});limited->step();
        check(limited->status()==JobStatus::Failed&&!limited->reused_preparation(),"budget bypass by cache");
        auto third=store.submit(a,1,x);complete(third,oracle(plain,32,256,x));
        check(third->reused_preparation(),"failed preparation destroyed valid cache");
    }
    {
        nse::SnapshotJournal j(path);const auto snapshot=j.recover();
        check(snapshot.size()==28+40+16+stored,"unused trailing slots serialized");
        check(nse::storage_image_detail::get(snapshot.data()+12,4)==1,"compact slot count");
        std::cout<<"COMPACT_SNAPSHOT old_B="<<28+40*1024+16+stored
                 <<" new_B="<<snapshot.size()<<" saved_B="<<40*1023<<'\n';
    }
    // Older reader already accepts short prefixes; reopen with either more or
    // fewer configured slots, but never drop a previously allocated slot.
    auto smaller=configuration;smaller.max_objects=2;
    {
        StorageService store(smaller,path);a=store.capability(a.handle,1);
        check(!store.prepared_cache_charge(),"cache persisted across sessions");
        auto old=store.submit(a,1,x);old->step();check(old->status()==JobStatus::Prepared,"old job not prepared");
        const auto expected=oracle(plain,32,256,x);
        a=store.write(a,1,4095,{128,127});
        plain[4095]=128;plain[4096]=127;
        check(!store.prepared_cache_charge(),"mutation retained old cache");
        old->step();old->step();
        check(old->status()==JobStatus::Completed&&old->result()==expected,"old prepared job lost version");
        auto current=store.submit(a,1,x);complete(current,oracle(plain,32,256,x));
        check(!current->reused_preparation(),"old plan reused after update");
        auto guest=store.grant(a,1,7,nse::Compute);
        check(!store.prepared_cache_charge(),"grant did not invalidate cache");
        auto shared=store.submit(guest,7,x);complete(shared,oracle(plain,32,256,x));
        auto revoked=store.submit(guest,7,x);revoked->step();
        check(revoked->reused_preparation(),"authorized cache hit missing");
        store.revoke(a,1,7);revoked->step();
        check(revoked->status()==JobStatus::Cancelled&&!store.prepared_cache_charge(),"revoked cached job published");
        b=store.create_bytes({9},1,1,1);store.erase(b,1);
        check(uint32_t(b.handle)==1,"high slot fixture");
    }
    {
        nse::SnapshotJournal j(path);const auto snapshot=j.recover();
        check(nse::storage_image_detail::get(snapshot.data()+12,4)==2,"dead generation omitted");
    }
    auto too_small=configuration;too_small.max_objects=1;
    rejects([&]{StorageService store(too_small,path);},"reopen discarded previously allocated slot");
    {
        StorageService store(configuration,path);
        const auto next=store.create_bytes({9},1,1,1);
        check(uint32_t(next.handle)==uint32_t(b.handle)&&(next.handle>>32)>(b.handle>>32),"dead slot generation lost on recovery");
        rejects([&]{store.capability(b.handle,1);},"stale handle revived");
    }
    auto disabled=configuration;disabled.max_prepared_cache_bytes=0;
    auto tiny=configuration;tiny.max_prepared_cache_bytes=1;
    for(const auto& limits:{disabled,tiny}){
        StorageService store(limits);auto cap=store.create_bytes(plain,32,256,1);
        for(int i=0;i<2;++i){auto j=store.submit(cap,1,x);complete(j,oracle(plain,32,256,x));
            check(!j->reused_preparation()&&!store.prepared_cache_charge(),"disabled/oversized cache retained a plan");}
    }
    std::cout<<"storage optimization: compact prefix, dead generation, fresh-vector cache, budget, revocation and update PASS\n";
}
void seeded_lifecycle_traces(){
    struct Object {StorageCapability cap;uint32_t owner,rows,cols;std::vector<uint8_t> bytes;};
    uint64_t checked_steps=0;
    for(uint32_t trace=0;trace<256;++trace){
        std::mt19937 random(0x91e7u+trace);
        StorageService store(options(8192,128,4,4));std::map<uint64_t,Object> objects;
        auto create=[&]{
            Object object{};object.owner=1+random()%3;object.rows=1+random()%4;object.cols=8;
            object.bytes.resize(size_t(object.rows)*object.cols);
            for(auto& byte:object.bytes)byte=uint8_t(random());
            object.cap=store.create_bytes(object.bytes,object.rows,object.cols,object.owner);
            objects.emplace(object.cap.handle,std::move(object));
        };
        for(uint32_t step=0;step<8;++step,++checked_steps){
            if(objects.empty())create();
            else{
                auto selected=objects.begin();std::advance(selected,random()%objects.size());auto& object=selected->second;
                const unsigned action=(trace+step)%8;
                if(action==0){
                    if(objects.size()<4)create();
                    else rejects([&]{store.create_bytes({1},1,1,1);},"trace object limit ignored");
                }else if(action==1){
                    const size_t at=random()%object.bytes.size(),n=1+random()%(object.bytes.size()-at);
                    std::vector<uint8_t> patch(n);for(auto& byte:patch)byte=uint8_t(random());
                    const auto old=object.cap;object.cap=store.write(old,object.owner,at,patch);
                    std::copy(patch.begin(),patch.end(),object.bytes.begin()+at);
                    check(object.cap.content_version>old.content_version,"trace update failed to advance version");
                    rejects([&]{store.read(old,object.owner,0,1);},"trace stale content accepted");
                }else if(action==2){
                    const size_t at=random()%(object.bytes.size()+1),n=random()%(object.bytes.size()-at+1);
                    check(store.read(object.cap,object.owner,at,n)==slice(object.bytes,at,n),"trace range mismatch");
                }else if(action==3){
                    std::vector<uint8_t> input(object.cols);for(auto& byte:input)byte=uint8_t(random());
                    const auto expected=oracle(object.bytes,object.rows,object.cols,input);
                    auto job=store.submit(object.cap,object.owner,input);input.clear();complete(job,expected);
                }else if(action==4){
                    const auto guest=store.grant(object.cap,object.owner,object.owner+10,nse::Read);
                    check(store.read(guest,guest.asid,0,object.bytes.size())==object.bytes,"trace granted read mismatch");
                    rejects([&]{store.write(guest,guest.asid,0,{1});},"trace read grant allowed write");
                }else if(action==5){
                    const auto guest=store.grant(object.cap,object.owner,object.owner+10,nse::Read|nse::Compute);
                    auto job=store.submit(guest,guest.asid,std::vector<uint8_t>(object.cols,128));job->step();job->step();
                    store.revoke(object.cap,object.owner,guest.asid);job->step();
                    check(job->status()==JobStatus::Cancelled,"trace revocation published computation");
                    rejects([&]{job->result();},"trace cancelled result exposed");
                    const auto new_guest=store.grant(object.cap,object.owner,guest.asid,nse::Read);
                    check(new_guest.access_epoch>guest.access_epoch,"trace epoch did not advance");
                    rejects([&]{store.read(guest,guest.asid,0,1);},"trace old grant revived");
                }else if(action==6){
                    const auto old=object.cap;const auto owner=object.owner;store.erase(old,owner);objects.erase(selected);
                    rejects([&]{store.capability(old.handle,owner);},"trace erased handle resolved");
                }else{
                    const auto before=store.info(object.cap,object.owner);object.cap=store.optimize(object.cap,object.owner);
                    check(store.info(object.cap,object.owner).stored_bytes<=before.stored_bytes,"trace optimization expanded object");
                    auto failed=store.submit(object.cap,object.owner,std::vector<uint8_t>(object.cols),{0});failed->step();
                    check(failed->status()==JobStatus::Failed,"trace infeasible job not failed");
                }
            }
            uint64_t expected_current=0;
            for(const auto& entry:objects){
                const auto& object=entry.second;
                check(store.read(object.cap,object.owner,0,object.bytes.size())==object.bytes,"trace plaintext oracle mismatch");
                const auto info=store.info(object.cap,object.owner);
                check(info.rows==object.rows&&info.cols==object.cols&&info.logical_bytes==object.bytes.size(),"trace shape mismatch");
                expected_current+=info.stored_bytes;
            }
            check(store.current_object_bytes()==expected_current&&store.arena_used_bytes()==expected_current,"trace leaked or prematurely freed arena bytes");
            for(uint32_t owner=1;owner<=3;++owner){
                std::set<uint64_t> expected,actual;
                for(const auto& entry:objects)if(entry.second.owner==owner)expected.insert(entry.first);
                for(const auto& cap:store.list(owner))actual.insert(cap.handle);
                check(actual==expected,"trace ownership list mismatch");
            }
        }
    }
    check(checked_steps==2048,"lifecycle traces stopped early");
    std::cout<<"storage lifecycle: 256 seeded traces, 2048 top-level steps, plaintext/list/arena oracle PASS\n";
}
}

int main(){
    try{
        storage_roundtrip_and_cow();capability_lifecycle();limits_and_scheduler();
        persistence_and_torn_commit();persistence_and_torn_commit(true);persisted_generation_retirement();compact_snapshot_and_cache();seeded_lifecycle_traces();
        std::cout<<"storage PASS\n";return 0;
    }catch(const std::exception& error){std::cerr<<"storage FAIL: "<<error.what()<<'\n';return 1;}
}
