#include "compute_fixture.h"
#include "nse/archive.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
using namespace compute_test;
namespace fs=std::filesystem;
void round(const Fixture& f){
    const auto expected=dense_oracle(f);std::vector<int64_t> y(f.rows);
    std::vector<uint8_t> status(f.rows);
    check(nse::matvec_packed_cpu(f.packed.view(),f.x.data(),f.rows,f.cols,y.data(),status.data()),"CPU packed matvec");
    check(y==expected&&std::all_of(status.begin(),status.end(),[](uint8_t s){return s==1;}),"exact signed matvec");
}
void corrupt(Fixture f){
    std::vector<int64_t> y(f.rows);std::vector<uint8_t> status(f.rows);
    // Page 2 intersects rows 2,3,4 for the mixed shape.
    auto bad=[&]{
        check(!nse::matvec_packed_cpu(f.packed.view(),f.x.data(),f.rows,f.cols,y.data(),status.data()),"reject bad packed page");
        check(status[2]==0&&status[3]==0&&status[4]==0&&status[0]==1&&y[2]==0&&y[3]==0&&y[4]==0,"invalid row isolation");
    };
    const auto saved=f.packed.pages[2];
    f.packed.pages[2].crc^=1;bad();f.packed.pages[2]=saved;
    f.packed.pages[2].offset=UINT64_MAX;bad();f.packed.pages[2]=saved;
    f.packed.pages[2].size=4097;bad();f.packed.pages[2]=saved;
    f.packed.pages[2].selector=9;bad();f.packed.pages[2]=saved;
    f.packed.pages[2].reserved=1;bad();f.packed.pages[2]=saved;
    f.packed.types[1]=9;bad();f.packed.types[1]=nse::kCoordinateModel;
    auto v=f.packed.view();v.page_count--;
    check(!nse::valid_packed_view(v,f.rows,f.cols),"reject invalid shape page count");
    check(!nse::valid_packed_view(f.packed.view(),0,f.cols),"reject zero rows");
    check(!nse::valid_packed_view(f.packed.view(),f.rows,f.cols+1),"reject wrong shape");
    v=f.packed.view();v.payload=nullptr;check(!nse::valid_packed_view(v,f.rows,f.cols),"reject missing payload");
}
void archive_bridge(){
    const auto root=fs::temp_directory_path()/("nse-compute-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(fs::create_directory(root),"temp directory");
    struct Cleanup{fs::path p;~Cleanup(){std::error_code e;fs::remove_all(p,e);}} cleanup{root};
    auto f=weight_only();f.rows=16;f.plain.resize(size_t(f.rows)*f.cols);
    for(size_t i=0;i<f.plain.size();++i)f.plain[i]=uint8_t(i);
    const auto input=root/"matrix";
    {std::ofstream s(input,std::ios::binary);s.write(reinterpret_cast<const char*>(f.plain.data()),f.plain.size());check(bool(s),"write matrix");}
    const auto base=root/"v1",mem=root/"memory",idx=root/"index";
    nse::pack(input,base,1);nse::pack_memory(input,mem,8,1);nse::pack_index(input,idx,8,1);
    for(const auto& path:{base,mem,idx}){
        nse::ArchiveReader reader(path);f.packed=reader.packed_matrix();
        const auto& info=reader.info();
        check(f.packed.payload.size()==info.payload_bytes&&f.packed.pages.size()==info.pages&&f.packed.models.size()==info.model_count,"archive upload accounting");
        round(f);
        if(path==idx)check(info.format_version==5&&f.packed.payload.empty(),"v5 packed weight-only bridge");
        std::cout<<"COMPUTE_BRIDGE wire="<<info.format_version<<" dense_bytes="<<f.plain.size()
                 <<" packed_payload="<<f.packed.payload.size()<<" runtime_descriptors="<<f.packed.pages.size()*sizeof(nse::PackedPage)
                 <<" runtime_weights="<<f.packed.models.size()*sizeof(nse::Model)
                 <<" runtime_types="<<f.packed.types.size()<<'\n';
    }
}
int main(){
    try{
        auto f=mixed();round(f);corrupt(f);round(weight_only());
        // INT8 endpoints and int64 accumulation beyond INT32_MAX.
        Fixture edge;edge.rows=1;edge.cols=131073;edge.plain.resize(edge.cols,128);edge.x=edge.plain;
        edge.packed.logical_bytes=edge.plain.size();edge.packed.payload=edge.plain;
        for(uint64_t at=0;at<edge.plain.size();at+=4096){
            uint32_t n=uint32_t(std::min<uint64_t>(4096,edge.plain.size()-at));
            edge.packed.pages.push_back({at,n,0,nse::crc32(edge.plain.data()+at,n),0});
        }
        round(edge);check(dense_oracle(edge)[0]>INT32_MAX,"int64 required");
        archive_bridge();
        std::cout<<"compute CPU: mixed raw/rANS/zero/list/bitmap, row/page crossings, corruption, int64 and archive staging PASS\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
