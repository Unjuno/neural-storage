#include "nse/archive.h"
#include "nse/direct_compute.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
enum class Pattern { Ramp, PatchedRamp, Random, Nonlinear };

struct RowDictionaryStats {
    uint64_t unique_rows=0,macs=0,working_bytes=0;
};
struct OracleResult {
    std::vector<int64_t> dense;
    RowDictionaryStats dictionary;
};

uint32_t dimension(std::string_view text) {
    uint32_t value=0;
    const auto parsed=std::from_chars(text.data(),text.data()+text.size(),value);
    if(parsed.ec!=std::errc{}||parsed.ptr!=text.data()+text.size()||!value)
        throw std::invalid_argument("shape dimensions must be positive uint32 integers");
    return value;
}

// An independent byte interpretation for the dense oracle. No signed-char cast
// or direct-program helper participates in the reference accumulation.
int64_t signed_value(uint8_t value) {
    return int64_t(value)-((value&0x80u)?256:0);
}

// These fixtures are defined directly as bytes, independently of the coordinate
// predictor and the compiled bit program. Random is a fixed counter-based mixer.
uint8_t fixture_byte(Pattern pattern,uint64_t address) {
    if(pattern==Pattern::Random) {
        uint64_t z=address+UINT64_C(0x9e3779b97f4a7c15);
        z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
        z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
        return uint8_t((z^(z>>31))>>56);
    }
    if(pattern==Pattern::Nonlinear)
        return uint8_t((address&0x7fu)|((address&3u)==3u?0x80u:0u));
    uint8_t value=uint8_t(address&0xffu);
    if(pattern==Pattern::PatchedRamp&&address%nse::kPageSize==0)value^=0xffu;
    return value;
}

nse::Model fixture_model(Pattern pattern) {
    nse::Model model{};
    for(uint32_t bit=0;bit<nse::kBits;++bit)model.w[bit][8-bit]=1;
    if(pattern==Pattern::Nonlinear) {
        for(auto& weight:model.w[0])weight=0;
        // Strict-positive threshold: sign bit is the AND of address bits 0,1.
        model.w[0][0]=-1;model.w[0][1]=1;model.w[0][2]=1;
    }
    return model;
}

nse::PackedMatrix encoded_fixture(uint32_t rows,uint32_t cols,Pattern pattern) {
    nse::PackedMatrix packed;
    packed.logical_bytes=uint64_t(rows)*cols;
    packed.models.push_back(fixture_model(pattern));
    packed.types.push_back(nse::kCoordinateModel);
    std::array<uint8_t,nse::kPageSize> plain{},encoded{};
    bool used_model=false;
    for(uint64_t address=0;address<packed.logical_bytes;address+=nse::kPageSize) {
        const uint32_t length=uint32_t(std::min<uint64_t>(nse::kPageSize,packed.logical_bytes-address));
        for(uint32_t i=0;i<length;++i)plain[i]=fixture_byte(pattern,address+i);
        const auto meta=nse::encode_coordinate(packed.models[0],address,plain.data(),length,encoded.data());
        const uint32_t selector=meta.mode==nse::kNeural?1u:0u;
        used_model=used_model||selector!=0;
        packed.pages.push_back({uint64_t(packed.payload.size()),meta.size,selector,meta.crc,0});
        packed.payload.insert(packed.payload.end(),encoded.begin(),encoded.begin()+meta.size);
    }
    if(!used_model){packed.models.clear();packed.types.clear();}
    return packed;
}

std::vector<uint8_t> input_vector(uint32_t cols) {
    std::vector<uint8_t> input(cols);
    for(uint32_t col=0;col<cols;++col)
        input[col]=uint8_t((uint64_t(col)*73+(uint64_t(col)>>2)*19+0x95u)&0xffu);
    return input;
}

// The dense oracle streams one checked page at a time without using any direct
// program. A separate conventional row dictionary interns whole rows by exact
// byte equality; in the worst case it retains the entire plaintext matrix.
// Demo bytes are also checked against their independent pattern definition.
OracleResult dense_oracle(const nse::PackedMatrix& packed,uint32_t rows,uint32_t cols,
                          const std::vector<uint8_t>& input,const Pattern* pattern) {
    const auto view=packed.view();
    if(!nse::valid_packed_view(view,rows,cols)||input.size()!=cols)
        throw std::invalid_argument("dense oracle shape mismatch");
    OracleResult result;
    result.dense.resize(rows,0);
    std::map<std::vector<uint8_t>,uint32_t> dictionary;
    std::vector<uint32_t> row_ids(rows,0);
    std::vector<uint8_t> row_bytes(cols,0);
    std::array<uint8_t,nse::kPageSize> tile{};
    for(uint64_t page=0;page<view.page_count;++page) {
        nse::TileAccess access{};
        if(!nse::access_tile(view,page,access)||!nse::decode_tile(access,tile.data()))
            throw std::runtime_error("dense oracle rejected page structure or CRC");
        for(uint32_t i=0;i<access.length;++i) {
            const uint64_t address=access.address+i;
            const uint8_t value=pattern?fixture_byte(*pattern,address):tile[i];
            if(tile[i]!=value)throw std::runtime_error("encoded fixture byte differs from independent pattern");
            const auto row=size_t(address/cols),col=size_t(address%cols);
            result.dense[row]+=signed_value(value)*signed_value(input[col]);
            row_bytes[col]=value;
            if(col+1==cols) {
                auto found=dictionary.find(row_bytes);
                if(found==dictionary.end()) {
                    const auto id=uint32_t(dictionary.size());
                    found=dictionary.emplace(row_bytes,id).first;
                }
                row_ids[row]=found->second;
            }
        }
    }
    // Evaluate one ordinary signed INT8 dot product per actual distinct row.
    // The map is preparation machinery; the logical hot arrays are unique row
    // bytes, uint32 row IDs, cached INT64 results, input bytes and output INT64s.
    std::vector<int64_t> dictionary_values(dictionary.size(),0);
    for(const auto& entry:dictionary) {
        int64_t dot=0;
        for(uint32_t col=0;col<cols;++col)
            dot+=signed_value(entry.first[col])*signed_value(input[col]);
        dictionary_values[entry.second]=dot;
    }
    for(uint32_t row=0;row<rows;++row)
        if(dictionary_values[row_ids[row]]!=result.dense[row])
            throw std::runtime_error("row dictionary differs from dense oracle");
    auto& stats=result.dictionary;
    stats.unique_rows=dictionary.size();stats.macs=stats.unique_rows*cols;
    stats.working_bytes=stats.macs; // Each unique INT8 matrix element occupies one byte.
    for(uint64_t bytes:{uint64_t(rows)*4,stats.unique_rows*8,uint64_t(cols),uint64_t(rows)*8})
        stats.working_bytes=nse::checked_byte_add(stats.working_bytes,bytes);
    return result;
}

void print_header() {
    std::cout<<"# CPU_FUNCTIONAL_SIMULATION_NOT_GPU_TIMING\n"
             <<"# Exact signed INT8, scale=1, zero_point=0, INT64 accumulation; one current input vector per case.\n"
             <<"# All pages undergo CRC verification at admission. Prepared execution trusts its private immutable snapshot; hot CRC bytes are counted separately.\n"
             <<"# Footprints are logical array sizes, not allocator capacity or total process/device memory. Work counts are not instruction counts or speed ratios.\n"
             <<"# Row dictionary baseline uses exact whole-row byte equality and one dense dot per unique row; map nodes/capacity/preparation peaks are excluded, as for direct arrays.\n"
             <<"case,rows,cols,logical_B,payload_B,verified_B,verified_pages,direct_pages,fallback_pages,programs,queries,corrections,packed_B,resident_B,workspace_B,working_set_B,dense_working_set_B,query_index_B,query_runs,prefix_elements,interval_sums,coefficient_macs,correction_macs,fallback_macs,decoded_B,crc_B,partials,collect_reads,dense_macs,row_dictionary_unique_rows,row_dictionary_macs,row_dictionary_working_B,verified_rows\n"<<std::flush;
}

void run_case(const char* name,const nse::PackedMatrix& packed,uint32_t rows,uint32_t cols,
              const Pattern* pattern=nullptr) {
    auto prepared=nse::PreparedMatvec::prepare(packed,rows,cols);
    const auto input=input_vector(cols);
    const auto expected=dense_oracle(packed,rows,cols,input,pattern);
    nse::DirectStats work{};
    const auto actual=prepared.matvec(input,&work);
    if(actual.size()!=expected.dense.size())throw std::runtime_error("output length mismatch");
    for(size_t row=0;row<expected.dense.size();++row)
        if(actual[row]!=expected.dense[row])
            throw std::runtime_error(std::string(name)+": exact output mismatch at row "+std::to_string(row));
    const auto& info=prepared.preparation();
    std::cout<<name<<','<<rows<<','<<cols<<','<<packed.logical_bytes<<','<<packed.payload.size()<<','
             <<info.verified_bytes<<','<<info.verified_pages<<','<<info.direct_pages<<','<<info.fallback_pages<<','
             <<info.programs<<','<<info.queries<<','<<info.corrections<<','<<info.packed_bytes<<','
             <<info.resident_bytes<<','<<info.workspace_bytes<<','<<info.working_set_bytes<<','<<info.dense_working_set_bytes<<','
             <<info.query_index_bytes<<','<<info.query_runs<<','
             <<work.prefix_elements<<','<<work.interval_sums<<','<<work.coefficient_macs<<','<<work.correction_macs<<','
             <<work.fallback_macs<<','<<work.decoded_bytes<<','<<work.crc_bytes<<','<<work.partials<<','<<work.collect_reads<<','<<work.dense_macs<<','
             <<expected.dictionary.unique_rows<<','<<expected.dictionary.macs<<','<<expected.dictionary.working_bytes<<','
             <<actual.size()<<'\n'<<std::flush;
}

void demo_case(const char* name,uint32_t rows,uint32_t cols,Pattern pattern) {
    const auto packed=encoded_fixture(rows,cols,pattern);
    run_case(name,packed,rows,cols,&pattern);
}
}

int main(int argc,char** argv) {
    try {
        if(argc==2&&std::string_view(argv[1])=="--help") {
            std::cout<<"nse_direct_matvec --demo | ARCHIVE ROWS COLS\n";return 0;
        }
        if(argc>=2&&std::string_view(argv[1])=="--demo") {
            if(argc!=2)throw std::invalid_argument("--demo accepts no additional arguments");
            print_header();
            demo_case("ramp_narrow",65536,256,Pattern::Ramp);
            demo_case("ramp_square",4096,4096,Pattern::Ramp);
            demo_case("patched_ramp_narrow",65536,256,Pattern::PatchedRamp);
            demo_case("ramp_odd",521,31,Pattern::Ramp);
            demo_case("raw_random",256,256,Pattern::Random);
            demo_case("nonlinear_coordinate",256,256,Pattern::Nonlinear);
            return 0;
        }
        if(argc!=4) {
            std::cerr<<"nse_direct_matvec --demo | ARCHIVE ROWS COLS\n";return 2;
        }
        const uint32_t rows=dimension(argv[2]),cols=dimension(argv[3]);
        nse::ArchiveReader reader(argv[1]);
        if(reader.info().original_bytes!=uint64_t(rows)*cols)
            throw std::invalid_argument("archive byte length differs from rows times columns");
        const auto packed=reader.packed_matrix();
        print_header();run_case("archive",packed,rows,cols);
        return 0;
    }catch(const std::exception& error) {
        std::cerr<<"nse_direct_matvec: "<<error.what()<<'\n';return 1;
    }
}
