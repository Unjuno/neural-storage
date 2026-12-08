#include "nse/archive.h"
#include "nse/compute_cuda.h"
#include "nse/runtime_cuda.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string_view>
using nse::cuda_check;
using Clock=std::chrono::steady_clock;
namespace {
uint64_t number(std::string_view s){
    uint64_t v=0;auto r=std::from_chars(s.data(),s.data()+s.size(),v);
    if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size())throw std::invalid_argument("expected unsigned integer");
    return v;
}
double milliseconds(Clock::time_point begin){return std::chrono::duration<double,std::milli>(Clock::now()-begin).count();}
struct Stream{
    cudaStream_t s=nullptr;
    Stream(){cuda_check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}
    ~Stream(){if(s)(void)cudaStreamDestroy(s);}
    Stream(const Stream&)=delete;Stream& operator=(const Stream&)=delete;
};
struct Event{
    cudaEvent_t e=nullptr;
    Event(){cuda_check(cudaEventCreate(&e));}
    ~Event(){if(e)(void)cudaEventDestroy(e);}
    Event(const Event&)=delete;Event& operator=(const Event&)=delete;
};
void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
void valid(const std::vector<uint8_t>& v){
    require(std::all_of(v.begin(),v.end(),[](uint8_t s){return s==1;}),"GPU page/row validation failed");
}
void report(const char* label,std::vector<double> a){
    std::sort(a.begin(),a.end());const size_t n=a.size();
    double median=n%2?a[n/2]:(a[n/2-1]+a[n/2])*0.5;
    std::cout<<label<<"_median_ms="<<median<<'\n'<<label<<"_min_ms="<<a.front()<<'\n'<<label<<"_max_ms="<<a.back()<<'\n';
}
// Device-span is elapsed event time, including idle gaps in the checked
// expand/compute sequence; host_checked includes completion, copies and comparison.
// Allocations and initial uploads happen outside both timing windows.
template<class Launch,class Check>
void measure(const char* name,uint32_t warm,uint32_t repeats,cudaStream_t stream,Launch launch,Check check){
    Event start,stop;std::vector<double> device,host;
    device.reserve(repeats);host.reserve(repeats);
    for(uint32_t i=0;i<warm+repeats;++i){
        const auto begin=Clock::now();
        cuda_check(cudaEventRecord(start.e,stream));launch();
        cuda_check(cudaEventRecord(stop.e,stream));cuda_check(cudaEventSynchronize(stop.e));
        float ms=0;cuda_check(cudaEventElapsedTime(&ms,start.e,stop.e));
        check();const double elapsed=milliseconds(begin);
        if(i>=warm){device.push_back(ms);host.push_back(elapsed);}
    }
    std::cout<<"path="<<name<<" samples="<<repeats<<" verified=1\n";
    const std::string prefix(name);
    report((prefix+"_device_span").c_str(),device);report((prefix+"_host_checked").c_str(),host);
}
}
int main(int argc,char** argv){
    try{
        if(argc<4||argc>7){
            std::cerr<<"nse_gpu_bench ARCHIVE ROWS COLS [REPEATS [WARMUPS [MAX_DEVICE_BYTES]]]\n";return 2;
        }
        const uint64_t r=number(argv[2]),c=number(argv[3]),reps=argc>=5?number(argv[4]):20,
                       warm=argc>=6?number(argv[5]):3,budget=argc>=7?number(argv[6]):UINT64_MAX;
        if(!r||!c||r>UINT32_MAX||c>UINT32_MAX||!reps||reps>1000||warm>100)
            throw std::invalid_argument("shape or trial count out of range");
        const uint32_t rows=uint32_t(r),cols=uint32_t(c);
        int gpu_count=0;cuda_check(cudaGetDeviceCount(&gpu_count));require(gpu_count>0,"no CUDA device");
        int device=0,driver=0,runtime=0;cudaDeviceProp prop{};
        cuda_check(cudaGetDevice(&device));cuda_check(cudaGetDeviceProperties(&prop,device));
        cuda_check(cudaDriverGetVersion(&driver));cuda_check(cudaRuntimeGetVersion(&runtime));
        std::cout<<std::setprecision(9)<<"gpu="<<prop.name<<"\nsm="<<prop.major<<'.'<<prop.minor
                 <<"\ndriver_version="<<driver<<"\nruntime_version="<<runtime
                 <<"\nnominal_core_clock_khz="<<prop.clockRate<<"\ntotal_device_bytes="<<prop.totalGlobalMem
                 <<"\nrows="<<rows<<"\ncols="<<cols<<"\nrepeats="<<reps<<"\nwarmups="<<warm
                 <<"\nstreams=1\nthreads_per_block=128\nbatch=1\nbudget_bytes="<<budget<<'\n';
        // No host plaintext matrix is staged by the benchmark.
        const auto read_begin=Clock::now();
        nse::ArchiveReader reader(argv[1]);
        require(reader.info().original_bytes==r*c,"archive shape mismatch");
        const auto plan=nse::plan_matvec(rows,cols,reader.info().payload_bytes,reader.info().model_count);
        std::cout<<"packed_bytes="<<plan.packed_bytes<<"\nfused_bytes="<<plan.fused_bytes
                 <<"\nexpanded_bytes="<<plan.expanded_bytes<<"\ndense_bytes="<<plan.dense_bytes<<'\n';
        require(plan.fused_bytes<=budget,"fused path exceeds explicit array budget");
        auto packed=reader.packed_matrix();
        std::cout<<"host_archive_stage_ms="<<milliseconds(read_begin)<<'\n';
        const auto validated=nse::plan_upload(packed,rows,cols);
        require(validated.packed_bytes==plan.packed_bytes,"plan mismatch");
        std::vector<uint8_t> x(cols),row_status(rows);
        std::vector<int64_t> expected(rows),actual(rows);
        std::mt19937 rng(2026);for(auto& b:x)b=uint8_t(rng());
        require(nse::matvec_packed_cpu(packed.view(),x.data(),rows,cols,expected.data(),row_status.data()),"CPU oracle failed");
        Stream stream;
        nse::DeviceArray<uint8_t> dx(cols);nse::DeviceArray<int64_t> dy(rows);
        dx.upload(x.data(),x.size());
        auto check_output=[&]{dy.download(actual.data(),actual.size());require(actual==expected,"GPU/CPU dot product mismatch");};
        {
            const auto upload_begin=Clock::now();
            nse::DevicePackedMatrix matrix(packed,rows,cols,plan.packed_bytes);
            std::cout<<"packed_allocation_and_upload_ms="<<milliseconds(upload_begin)<<'\n';
            nse::DeviceArray<uint8_t> status(rows);
            const auto view=matrix.view();
            measure("fused",uint32_t(warm),uint32_t(reps),stream.s,
                [&]{cuda_check(nse::matvec_packed_cuda(view,dx.data(),rows,cols,dy.data(),status.data(),stream.s));},
                [&]{status.download(row_status.data(),row_status.size());valid(row_status);check_output();});
            cuda_check(cudaStreamSynchronize(stream.s));
        }
        if(plan.expanded_bytes>budget){
            std::cout<<"expanded_and_dense=SKIPPED\nskip_reason=expanded_setup_exceeds_budget\n";
            return 0;
        }
        // Dense baseline is obtained once from the same validated packed data.
        // Release the compressed arrays before timing resident dense-only work.
        nse::DeviceArray<uint8_t> dense(size_t(plan.logical_bytes));
        {
            nse::DevicePackedMatrix matrix(packed,rows,cols,plan.packed_bytes);
            nse::DeviceArray<uint8_t> status(size_t(plan.page_count));
            std::vector<uint8_t> page_status(size_t(plan.page_count));
            const auto view=matrix.view();
            measure("expand_then_dense",uint32_t(warm),uint32_t(reps),stream.s,
                [&]{
                    cuda_check(nse::unpack_packed_cuda(view,rows,cols,dense.data(),status.data(),stream.s));
                    // Explicitly check validity before launching any consumer.
                    cuda_check(cudaStreamSynchronize(stream.s));
                    status.download(page_status.data(),page_status.size());valid(page_status);
                    cuda_check(nse::matvec_dense_cuda(dense.data(),dx.data(),rows,cols,dy.data(),stream.s));
                },check_output);
            cuda_check(cudaStreamSynchronize(stream.s));
        }
        measure("resident_dense",uint32_t(warm),uint32_t(reps),stream.s,
            [&]{cuda_check(nse::matvec_dense_cuda(dense.data(),dx.data(),rows,cols,dy.data(),stream.s));},
            check_output);
        cuda_check(cudaStreamSynchronize(stream.s));
        return 0;
    }catch(const std::exception& e){std::cerr<<"nse_gpu_bench: "<<e.what()<<'\n';return 1;}
}
