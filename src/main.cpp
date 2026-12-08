#include "nse/archive.h"
#include "nse/optimize.h"
#include "nse/compute_plan.h"
#include <charconv>
#include <iostream>
#include <string_view>
#include <stdexcept>
#include <limits>
namespace {
uint64_t number(std::string_view s) {
    uint64_t n=0; auto result=std::from_chars(s.data(),s.data()+s.size(),n);
    if(result.ec!=std::errc{}||result.ptr!=s.data()+s.size()) throw std::runtime_error("invalid nonnegative integer");
    return n;
}
void info(const nse::ArchiveInfo& i) {
    std::cout<<"original_bytes="<<i.original_bytes<<"\narchive_bytes="<<i.archive_bytes
             <<"\npayload_bytes="<<i.payload_bytes<<"\npages="<<i.pages<<"\nneural_pages="<<i.neural_pages
             <<"\nformat_version="<<i.format_version<<"\nmodel_count="<<i.model_count<<"\nmodel_bank_bytes="<<i.model_bank_bytes
             <<"\ncoordinate_pages="<<i.coordinate_pages<<"\nzero_residual_pages="<<i.zero_residual_pages
             <<"\nheader_bytes="<<i.header_bytes<<"\ndirectory_bytes="<<i.directory_bytes
             <<"\ndirectory_encoding="<<i.directory_encoding<<'\n';
    if(i.original_bytes) std::cout<<"archive_ratio="<<double(i.archive_bytes)/double(i.original_bytes)<<'\n';
}
void usage() {
    std::cerr<<"nse pack INPUT OUTPUT [TRAIN_PAGES]\nnse pack-opt INPUT OUTPUT [TRAIN_PAGES [TRIALS [MAX_SCORE_BYTES]]]\nnse pack-multi INPUT OUTPUT [CANDIDATES [TRAIN_PAGES [MAX_SCORE_BYTES]]]\nnse pack-arch INPUT OUTPUT [CANDIDATES [TRAIN_PAGES [MAX_SCORE_BYTES]]]\nnse pack-memory INPUT OUTPUT [CANDIDATES [TRAIN_PAGES [MAX_SCORE_BYTES]]]\nnse pack-index INPUT OUTPUT [CANDIDATES [TRAIN_PAGES [MAX_SCORE_BYTES]]]\nnse unpack ARCHIVE OUTPUT\n"
             <<"nse read ARCHIVE OFFSET LENGTH OUTPUT\nnse info ARCHIVE\nnse verify ARCHIVE\nnse plan-matvec ARCHIVE ROWS COLS [MAX_DEVICE_BYTES]\n";
}
}
int main(int argc,char** argv) {
    try {
        if(argc<2) {usage();return 2;}
        const std::string_view cmd=argv[1];
        if(cmd=="pack"&&(argc==4||argc==5)) {
            const uint64_t t=argc==5?number(argv[4]):16;
            if(t>std::numeric_limits<uint32_t>::max()) throw std::runtime_error("TRAIN_PAGES out of range");
            info(nse::pack(argv[2],argv[3],uint32_t(t)));
        } else if(cmd=="pack-opt"&&argc>=4&&argc<=7) {
            const uint64_t t=argc>=5?number(argv[4]):16, trials=argc>=6?number(argv[5]):16;
            const uint64_t budget=argc==7?number(argv[6]):UINT64_MAX;
            if(t>std::numeric_limits<uint32_t>::max()||trials>nse::kMaxOptimizationTrials) throw std::runtime_error("optimization argument out of range");
            const auto r=nse::pack_optimized(argv[2],argv[3],uint32_t(t),uint32_t(trials),budget);
            info(r.archive);
            std::cout<<"baseline_payload_bytes="<<r.baseline_payload_bytes<<"\nselected_payload_bytes="<<r.selected_payload_bytes
                     <<"\noptimization_evaluations="<<r.evaluations<<"\ncharged_score_bytes="<<r.charged_score_bytes<<"\naccepted_moves="<<r.accepted_moves<<'\n';
        } else if((cmd=="pack-multi"||cmd=="pack-arch"||cmd=="pack-memory"||cmd=="pack-index")&&argc>=4&&argc<=7) {
            const uint64_t k=argc>=5?number(argv[4]):(cmd=="pack-multi"?4:8),t=argc>=6?number(argv[5]):16;
            const uint64_t budget=argc==7?number(argv[6]):UINT64_MAX;
            if(!k||k>nse::kMaxMultiCandidates||t>UINT32_MAX) throw std::runtime_error("multi-model argument out of range");
            const auto r=cmd=="pack-index"?nse::pack_index(argv[2],argv[3],uint32_t(k),uint32_t(t),budget):
                         cmd=="pack-memory"?nse::pack_memory(argv[2],argv[3],uint32_t(k),uint32_t(t),budget):
                         cmd=="pack-arch"?nse::pack_arch(argv[2],argv[3],uint32_t(k),uint32_t(t),budget):
                         nse::pack_multi(argv[2],argv[3],uint32_t(k),uint32_t(t),budget);
            info(r.archive);
            std::cout<<"baseline_archive_bytes="<<r.baseline_archive_bytes<<"\nselected_archive_bytes="<<r.selected_archive_bytes
                     <<"\nmemory_alternative_bytes="<<r.memory_alternative_bytes
                     <<"\nentropy_alternative_bytes="<<r.entropy_alternative_bytes<<"\ndense_alternative_bytes="<<r.dense_alternative_bytes<<"\ncandidates="<<r.candidates<<"\nevaluated_subsets="<<r.evaluated_subsets
                     <<"\nselected_mask="<<r.selected_mask<<"\ncharged_score_bytes="<<r.charged_score_bytes<<'\n';
        } else if(cmd=="plan-matvec"&&(argc==5||argc==6)){
            const uint64_t rows=number(argv[3]),cols=number(argv[4]),budget=argc==6?number(argv[5]):UINT64_MAX;
            if(!rows||!cols||rows>UINT32_MAX||cols>UINT32_MAX)throw std::runtime_error("invalid matrix shape");
            nse::ArchiveReader reader(argv[2]);const auto& a=reader.info();
            if(rows*cols!=a.original_bytes)throw std::runtime_error("matrix shape does not match archive bytes");
            const auto p=nse::plan_matvec(uint32_t(rows),uint32_t(cols),a.payload_bytes,a.model_count);
            std::cout<<"packed_bytes="<<p.packed_bytes<<"\ndescriptor_bytes="<<p.descriptor_bytes
                     <<"\nfused_bytes="<<p.fused_bytes<<"\nexpanded_bytes="<<p.expanded_bytes
                     <<"\ndense_bytes="<<p.dense_bytes<<"\nbudget_bytes="<<budget
                     <<"\nfused_fits="<<(p.fused_bytes<=budget)<<"\nexpanded_fits="<<(p.expanded_bytes<=budget)
                     <<"\ndense_fits="<<(p.dense_bytes<=budget)<<'\n';
        } else if(cmd=="unpack"&&argc==4) {
            nse::ArchiveReader r(argv[2]); nse::extract(argv[2],argv[3],0,r.info().original_bytes);
        } else if(cmd=="read"&&argc==6) {
            nse::extract(argv[2],argv[5],number(argv[3]),number(argv[4]));
        } else if(cmd=="info"&&argc==3) { nse::ArchiveReader r(argv[2]); info(r.info()); }
        else if(cmd=="verify"&&argc==3) { nse::ArchiveReader r(argv[2]); r.verify(); std::cout<<"verified\n"; }
        else {usage();return 2;}
        return 0;
    } catch(const std::exception& e) {std::cerr<<"nse: "<<e.what()<<'\n';return 1;}
}

