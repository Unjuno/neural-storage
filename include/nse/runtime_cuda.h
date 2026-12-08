#pragma once
#include "compute_plan.h"
#include <cuda_runtime_api.h>
#include <type_traits>
#include <stdexcept>
namespace nse {
inline void cuda_check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
// Synchronous allocation and host copies. No implicit stream synchronization
// on access: caller must finish all work using an array before copying/freeing.
// Keep the same CUDA device current for the complete ownership scope.
template<class T>class DeviceArray {
    static_assert(std::is_trivially_copyable<T>::value,"device upload type must be trivially copyable");
public:
    explicit DeviceArray(size_t count):count_(count){
        if(count>SIZE_MAX/sizeof(T))throw std::overflow_error("device allocation size");
        if(count)cuda_check(cudaMalloc(reinterpret_cast<void**>(&ptr_),count*sizeof(T)));
    }
    ~DeviceArray(){if(ptr_)(void)cudaFree(ptr_);}
    DeviceArray(const DeviceArray&)=delete;DeviceArray& operator=(const DeviceArray&)=delete;
    T* data(){return ptr_;}const T* data()const{return ptr_;}
    size_t size()const{return count_;}
    uint64_t bytes()const{return uint64_t(count_)*sizeof(T);}
    void upload(const T* src,size_t count){
        if(count!=count_||(count&&!src))throw std::invalid_argument("device upload length");
        if(count)cuda_check(cudaMemcpy(ptr_,src,count*sizeof(T),cudaMemcpyHostToDevice));
    }
    void download(T* dst,size_t count)const{
        if(count!=count_||(count&&!dst))throw std::invalid_argument("device download length");
        if(count)cuda_check(cudaMemcpy(dst,ptr_,count*sizeof(T),cudaMemcpyDeviceToHost));
    }
private:
    T* ptr_=nullptr;size_t count_;
};
// Immutable resident packed matrix; frees successful partial allocations on
// exception. No dense allocation and no implicit CPU decode or CPU fallback.
// The budget is for the four owned arrays only; use MatvecPlan for whole-path
// accounting. Upload is synchronous, not direct storage DMA.
class DevicePackedMatrix {
public:
    DevicePackedMatrix(const PackedMatrix& src,uint32_t rows,uint32_t cols,uint64_t max_bytes=UINT64_MAX)
        :DevicePackedMatrix(src,checked_plan(src,rows,cols,max_bytes)){}
    DevicePackedMatrix(const DevicePackedMatrix&)=delete;
    DevicePackedMatrix& operator=(const DevicePackedMatrix&)=delete;
    PackedView view()const{
        int active=-1;cuda_check(cudaGetDevice(&active));
        if(active!=device_)throw std::runtime_error("packed matrix belongs to a different CUDA device");
        return {payload_.data(),pages_.data(),models_.data(),types_.data(),
                plan_.payload_bytes,plan_.logical_bytes,plan_.page_count,uint32_t(types_.size())};
    }
    const MatvecPlan& plan()const{return plan_;}
    uint64_t bytes()const{return plan_.packed_bytes;}
    int device()const{return device_;}
private:
    static MatvecPlan checked_plan(const PackedMatrix& src,uint32_t rows,uint32_t cols,uint64_t budget){
        auto p=plan_upload(src,rows,cols);
        if(p.packed_bytes>budget)throw std::runtime_error("packed device budget exceeded");
        return p;
    }
    static int current_device(){int d=-1;cuda_check(cudaGetDevice(&d));return d;}
    DevicePackedMatrix(const PackedMatrix& src,MatvecPlan p)
        :plan_(p),device_(current_device()),payload_(src.payload.size()),pages_(src.pages.size()),
         models_(src.models.size()),types_(src.types.size()){
        payload_.upload(src.payload.data(),src.payload.size());
        pages_.upload(src.pages.data(),src.pages.size());
        models_.upload(src.models.data(),src.models.size());
        types_.upload(src.types.data(),src.types.size());
    }
    MatvecPlan plan_;int device_;
    DeviceArray<uint8_t> payload_;
    DeviceArray<PackedPage> pages_;
    DeviceArray<Model> models_;
    DeviceArray<uint8_t> types_;
};
}
