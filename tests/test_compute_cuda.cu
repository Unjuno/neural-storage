#include "compute_fixture.h"
#include "nse/compute_cuda.h"
#include "nse/runtime_cuda.h"
#include <cuda_runtime.h>
#include <iostream>
using namespace compute_test;
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>struct Device{
    T* p=nullptr;size_t n;
    explicit Device(size_t size):n(size){if(n)ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Device(){if(p)cudaFree(p);}
    Device(const Device&)=delete;Device& operator=(const Device&)=delete;
    void upload(const std::vector<T>& v){check(v.size()==n,"upload length");if(n)ck(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));}
    std::vector<T> download(){std::vector<T> v(n);if(n)ck(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
};
void round(Fixture f,bool malformed){
    auto& p=f.packed;
    Device<uint8_t> payload(p.payload.size()),types(p.types.size()),x(f.x.size()),dense(f.plain.size()),ps(p.pages.size()),rs(f.rows);
    Device<nse::PackedPage> pages(p.pages.size());Device<nse::Model> models(p.models.size());
    Device<int64_t> y(f.rows);
    payload.upload(p.payload);types.upload(p.types);pages.upload(p.pages);models.upload(p.models);x.upload(f.x);
    nse::PackedView v{payload.p,pages.p,models.p,types.p,p.payload.size(),p.logical_bytes,p.pages.size(),uint32_t(p.models.size())};
    auto expected=dense_oracle(f);dense.upload(f.plain);
    ck(nse::matvec_dense_cuda(dense.p,x.p,f.rows,f.cols,y.p,0));ck(cudaDeviceSynchronize());
    check(y.download()==expected,"dense CUDA parity");
    ck(nse::unpack_packed_cuda(v,f.rows,f.cols,dense.p,ps.p,0));ck(cudaDeviceSynchronize());
    check(ps.download()==std::vector<uint8_t>(p.pages.size(),1)&&dense.download()==f.plain,"unpack CUDA parity");
    ck(nse::matvec_dense_cuda(dense.p,x.p,f.rows,f.cols,y.p,0));ck(cudaDeviceSynchronize());
    check(y.download()==expected,"unpacked matvec parity");
    ck(nse::matvec_packed_cuda(v,x.p,f.rows,f.cols,y.p,rs.p,0));ck(cudaDeviceSynchronize());
    check(rs.download()==std::vector<uint8_t>(f.rows,1)&&y.download()==expected,"fused CUDA parity");
    const auto plan=nse::plan_page_shared(f.rows,f.cols,v.payload_bytes,v.model_count);
    Device<int64_t> partials(size_t(plan.partial_slots));
    ck(nse::matvec_page_shared_cuda(v,x.p,f.rows,f.cols,y.p,rs.p,partials.p,plan.partial_slots,ps.p,v.page_count,0));
    ck(cudaDeviceSynchronize());
    check(rs.download()==std::vector<uint8_t>(f.rows,1)&&y.download()==expected,"page shared CUDA parity");
    check(nse::matvec_page_shared_cuda(v,x.p,f.rows,f.cols,y.p,rs.p,partials.p,plan.partial_slots-1,ps.p,v.page_count,0)==cudaErrorInvalidValue,"reject insufficient partial scratch");
    if(malformed){
        auto bad=p.pages;bad[2].crc^=1;pages.upload(bad);
        ck(nse::matvec_packed_cuda(v,x.p,f.rows,f.cols,y.p,rs.p,0));ck(cudaDeviceSynchronize());
        auto s=rs.download();auto out=y.download();
        check(s[2]==0&&s[3]==0&&s[4]==0&&s[0]==1&&out[2]==0&&out[3]==0&&out[4]==0,"bad row CRC");
        // The serial rANS path must also fail uniformly across the CTA.
        bad=p.pages;bad[1].crc^=1;pages.upload(bad);
        ck(nse::matvec_packed_cuda(v,x.p,f.rows,f.cols,y.p,rs.p,0));ck(cudaDeviceSynchronize());
        s=rs.download();out=y.download();
        check(s[1]==0&&s[2]==0&&s[0]==1&&s[3]==1&&out[1]==0&&out[2]==0,"bad rANS row CRC");
        bad=p.pages;bad[3].crc^=1;pages.upload(bad);
        ck(nse::unpack_packed_cuda(v,f.rows,f.cols,dense.p,ps.p,0));ck(cudaDeviceSynchronize());
        check(ps.download()[3]==0,"bad residual CRC");
        bad=p.pages;bad[2].offset=UINT64_MAX;pages.upload(bad);
        ck(nse::unpack_packed_cuda(v,f.rows,f.cols,dense.p,ps.p,0));ck(cudaDeviceSynchronize());
        check(ps.download()[2]==0,"bad page offset");
        for(size_t pindex=0;pindex<p.pages.size();++pindex){
            bad=p.pages;bad[pindex].crc^=1;pages.upload(bad);
            auto corrupted=p;corrupted.pages=bad;
            std::vector<int64_t> ref(f.rows);std::vector<uint8_t> flags(f.rows);
            check(!nse::matvec_page_shared_cpu(corrupted.view(),f.x.data(),f.rows,f.cols,ref.data(),flags.data()),"CPU page failure");
            ck(nse::matvec_page_shared_cuda(v,x.p,f.rows,f.cols,y.p,rs.p,partials.p,plan.partial_slots,ps.p,v.page_count,0));
            ck(cudaDeviceSynchronize());
            check(rs.download()==flags&&y.download()==ref,"page-shared CUDA bad page parity");
        }
        pages.upload(p.pages);
    }
    check(nse::matvec_packed_cuda(v,x.p,0,f.cols,y.p,rs.p,0)==cudaErrorInvalidValue,"zero rows rejection");
}
void owner_test(Fixture f){
    const auto p=nse::plan_upload(f.packed,f.rows,f.cols);
    bool rejected=false;
    try{nse::DevicePackedMatrix no(f.packed,f.rows,f.cols,p.packed_bytes-1);}
    catch(const std::runtime_error&){rejected=true;}
    check(rejected,"budget rejected before allocation");
    nse::DevicePackedMatrix owner(f.packed,f.rows,f.cols,p.packed_bytes);
    check(owner.bytes()==p.packed_bytes,"owner byte accounting");
    nse::DeviceArray<uint8_t> x(f.cols),status(f.rows);
    nse::DeviceArray<int64_t> y(f.rows);
    x.upload(f.x.data(),f.x.size());
    // Host staging may be released immediately after the synchronous upload.
    f.packed=nse::PackedMatrix{};
    ck(nse::matvec_packed_cuda(owner.view(),x.data(),f.rows,f.cols,y.data(),status.data(),0));
    ck(cudaDeviceSynchronize());
    std::vector<int64_t> out(f.rows);std::vector<uint8_t> s(f.rows);
    y.download(out.data(),out.size());status.download(s.data(),s.size());
    check(out==dense_oracle(f)&&s==std::vector<uint8_t>(f.rows,1),"owned packed fusion parity");
}
int main(){
    int count=0;auto e=cudaGetDeviceCount(&count);
    if(e==cudaErrorNoDevice||e==cudaErrorInsufficientDriver||(!count&&e==cudaSuccess))return 77;
    try{
        ck(e);round(mixed(),true);round(weight_only(),false);owner_test(mixed());owner_test(weight_only());
        std::cout<<"compute CUDA: dense, expand-then-matvec, fused packed matvec and error paths PASS\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
