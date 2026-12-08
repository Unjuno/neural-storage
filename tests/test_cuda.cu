#include "nse/cuda_backend.h"
#include "nse/train.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <random>
#include <array>
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void check(bool v,const char* why){if(!v)throw std::runtime_error(why);}
template<class T> struct Device {
    T* p=nullptr; size_t n;
    explicit Device(size_t n_):n(n_){ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Device(){cudaFree(p);} Device(const Device&)=delete;Device& operator=(const Device&)=delete;
    void upload(const T* src){ck(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice));}
    void download(T* dst){ck(cudaMemcpy(dst,p,n*sizeof(T),cudaMemcpyDeviceToHost));}
};
int main(){
    int devices=0;const auto probe=cudaGetDeviceCount(&devices);
    if(probe!=cudaSuccess){if(probe==cudaErrorNoDevice||probe==cudaErrorInsufficientDriver)return 77;std::cerr<<cudaGetErrorString(probe)<<'\n';return 1;}
    if(!devices)return 77;
    try{
        constexpr uint32_t count=137,P=nse::kPageSize;const size_t N=size_t(count)*P;
        std::vector<uint8_t> in(N),cpu(N),gpu(N),decoded(N),status(count);
        std::vector<uint32_t> lens(count,P);lens[0]=1;lens[1]=17;lens[2]=4095;
        std::vector<nse::PageMeta> cm(count),gm(count);nse::Model m{};std::mt19937 gen(17);
        for(uint32_t j=0;j<count;++j)for(uint32_t i=0;i<P;++i)in[size_t(j)*P+i]=uint8_t(j%2?gen():i%8);
        for(uint32_t j=0;j<8;j+=2)nse::train_page(m,in.data()+size_t(j)*P,lens[j]);
        for(uint32_t j=0;j<count;++j)cm[j]=nse::encode_page(m,in.data()+size_t(j)*P,lens[j],cpu.data()+size_t(j)*P);
        Device<nse::Model> dm(1);Device<uint8_t> di(N),de(N),dd(N),ds(count);Device<uint32_t> dl(count);Device<nse::PageMeta> dmeta(count);
        dm.upload(&m);di.upload(in.data());dl.upload(lens.data());
        ck(nse::encode_cuda(dm.p,di.p,dl.p,de.p,dmeta.p,ds.p,count,0));ck(cudaDeviceSynchronize());
        dmeta.download(gm.data());ds.download(status.data());de.download(gpu.data());
        for(uint32_t j=0;j<count;++j){
            check(status[j]==1,"GPU encode status");check(cm[j].size==gm[j].size&&cm[j].mode==gm[j].mode&&cm[j].crc==gm[j].crc,"CPU/GPU metadata mismatch");
            auto at=size_t(j)*P;check(std::equal(cpu.begin()+at,cpu.begin()+at+cm[j].size,gpu.begin()+at),"CPU/GPU code mismatch");
        }
        // Decode CPU-produced pages on GPU.
        de.upload(cpu.data());dmeta.upload(cm.data());
        ck(nse::decode_cuda(dm.p,de.p,dl.p,dmeta.p,dd.p,ds.p,count,0));ck(cudaDeviceSynchronize());dd.download(decoded.data());ds.download(status.data());
        for(uint32_t j=0;j<count;++j){auto at=size_t(j)*P;check(status[j]==1&&std::equal(in.begin()+at,in.begin()+at+lens[j],decoded.begin()+at),"GPU decode mismatch");}
        cm[0].crc^=1;dmeta.upload(cm.data());ck(nse::decode_cuda(dm.p,de.p,dl.p,dmeta.p,dd.p,ds.p,count,0));ck(cudaDeviceSynchronize());ds.download(status.data());check(status[0]==0,"GPU CRC rejection");
        // Score multiple frozen models against the same batch; compare actual CPU encoding.
        constexpr uint32_t K=3;
        std::array<nse::Model,K> models{};models[1]=m;
        for(auto& row:models[2].w)for(auto& w:row)w=int16_t(int(gen()%65536)-32768);
        Device<nse::Model> dmodels(K);Device<nse::ScoreTotal> dtotals(K);Device<uint32_t> dinvalid(1);
        dmodels.upload(models.data());std::array<nse::ScoreTotal,K> expected{},actual{};uint32_t invalid=0;
        for(uint32_t k=0;k<K;++k)for(uint32_t j=0;j<count;++j)
            expected[k]+=nse::encode_page(models[k],in.data()+size_t(j)*P,lens[j],cpu.data()+size_t(j)*P).size;
        ck(nse::score_cuda(dmodels.p,K,di.p,dl.p,count,dtotals.p,dinvalid.p,0));ck(cudaDeviceSynchronize());
        dtotals.download(actual.data());dinvalid.download(&invalid);check(!invalid&&actual==expected,"GPU score parity");
        // Repeated scoring resets totals, including a zero-page call.
        ck(nse::score_cuda(dmodels.p,K,nullptr,nullptr,0,dtotals.p,dinvalid.p,0));ck(cudaDeviceSynchronize());
        dtotals.download(actual.data());dinvalid.download(&invalid);check(!invalid&&actual==std::array<nse::ScoreTotal,K>{},"GPU empty score");
        lens[0]=P+1;dl.upload(lens.data());
        ck(nse::score_cuda(dmodels.p,K,di.p,dl.p,count,dtotals.p,dinvalid.p,0));ck(cudaDeviceSynchronize());
        dinvalid.download(&invalid);check(invalid==1,"GPU invalid length rejection");
        check(nse::score_cuda(dmodels.p,0,di.p,dl.p,count,dtotals.p,dinvalid.p,0)==cudaErrorInvalidValue,"GPU invalid model count");
        std::cout<<"CUDA/CPU bitstream parity, GPU round trip, and candidate scores PASS\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
