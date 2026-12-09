// Explicit CUDA example: identical CPU/GPU 8-bit image inversion.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>
#include <algorithm>
#define CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){std::cerr<<#x<<": "<<cudaGetErrorString(e)<<'\n'; std::exit(1);} } while(0)
__global__ void invert(const uint8_t* in,uint8_t* out,size_t n){
    size_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) out[i]=255-in[i];
}
using clock_timing=std::chrono::steady_clock;
double ms(clock_timing::time_point t){return std::chrono::duration<double,std::milli>(clock_timing::now()-t).count();}
void save(const char* file,const std::vector<uint8_t>& v,int w,int h){
    std::ofstream f(file,std::ios::binary); f<<"P5\n"<<w<<" "<<h<<"\n255\n";
    f.write(reinterpret_cast<const char*>(v.data()),v.size());
    if(!f) std::exit(2);
}
int main(int argc,char**argv){
    int w=argc>1?std::atoi(argv[1]):1920,h=argc>2?std::atoi(argv[2]):1080,reps=argc>3?std::atoi(argv[3]):500;
    if(w<=0||h<=0||w>8192||h>8192||reps<=0) return 2;
    size_t n=size_t(w)*h; std::vector<uint8_t> in(n),cpu(n),gpu(n);
    for(size_t i=0;i<n;i++) in[i]=uint8_t((i%w+i/w)%256);
    uint8_t *di,*dout; CHECK(cudaMalloc(&di,n)); CHECK(cudaMalloc(&dout,n));
    cudaEvent_t a,b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    auto gpu_once=[&](){CHECK(cudaMemcpy(di,in.data(),n,cudaMemcpyHostToDevice));
        invert<<<(n+255)/256,256>>>(di,dout,n); CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize()); CHECK(cudaMemcpy(gpu.data(),dout,n,cudaMemcpyDeviceToHost));};
    auto cpu_once=[&](){for(size_t i=0;i<n;i++) cpu[i]=255-in[i];};
    for(int i=0;i<10;i++){cpu_once();gpu_once();}
    double cpu_ms=0,gpu_ms=0,kernel_ms=0; volatile unsigned sink=0;
    for(int i=0;i<reps;i++){
        in[i%n]=uint8_t(i); auto t=clock_timing::now();cpu_once();cpu_ms+=ms(t);sink+=cpu[i%n];
    }
    // Restore identical per-iteration input evolution for GPU.
    for(size_t i=0;i<n;i++) in[i]=uint8_t((i%w+i/w)%256);
    for(int i=0;i<reps;i++){
        in[i%n]=uint8_t(i);auto t=clock_timing::now();gpu_once();gpu_ms+=ms(t);sink+=gpu[i%n];
    }
    // Separate device-only timing, excludes copies and host overhead.
    for(int i=0;i<reps;i++){
        CHECK(cudaEventRecord(a));invert<<<(n+255)/256,256>>>(di,dout,n);CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(b));CHECK(cudaEventSynchronize(b));float elapsed;CHECK(cudaEventElapsedTime(&elapsed,a,b));kernel_ms+=elapsed;
    }
    bool ok=cpu==gpu;
    save("cuda_input.pgm",in,w,h);save("cuda_cpu.pgm",cpu,w,h);save("cuda_gpu.pgm",gpu,w,h);
    std::cout<<"resolution="<<w<<"x"<<h<<" repetitions="<<reps<<"\nCPU single-thread mean ms="<<cpu_ms/reps
        <<"\nGPU completed operation (copies included) mean ms="<<gpu_ms/reps<<"\nGPU kernel-only mean ms="<<kernel_ms/reps
        <<"\nEnd-to-end speedup="<<cpu_ms/gpu_ms<<"x\nExact pixel agreement="<<(ok?"PASS":"FAIL")<<"\n";
    CHECK(cudaEventDestroy(a));CHECK(cudaEventDestroy(b));CHECK(cudaFree(di));CHECK(cudaFree(dout));return ok?0:1;
}
