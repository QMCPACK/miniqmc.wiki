#Programming Model Pushdown Branch

Includes "movers" based batching

# Known working builds:

## With CUDA
Just clang 7.0.0 cuda 9.2.88 library in LD_LIBRARY_PATH and LIBRARY_PATH 
```shell
rm -rf *; LDFLAGS="-L/usr/local/cuda-9.2/lib64 -Wl,-rpath,/usr/local/cuda-9.2/lib64" CUDACXX=clang++ cmake -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_COMPILER=clang -DKOKKOS_ENABLE_CUDA=true -DQMC_USE_KOKKOS=1 -DKOKKOS_ENABLE_OPENMP=false -DKOKKOS_ARCH="SNB;Kepler35" -DKOKKOS_ENABLE_CUDA_UVM=true -DKOKKOS_ENABLE_CUDA_LAMBDA=true -DENABLE_MKL=1 -DMKL_ROOT="/opt/intel2018/mkl" -DKOKKOS_PREFIX=/scratch/epd/KOKKOS/kokkos -GNinja -DCMAKE_BUILD_TYPE=Release -DKOKKOS_CUDA_DIR=/usr/local/cuda-9.2 -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-9.2 -DKOKKOS_DEVICE=Cuda ..
```

Clang 4.0.1 and nvcc
```shell
CXX=/scratch/epd/KOKKOS/kokkos/bin/nvcc_wrapper LDFLAGS="-L/usr/local/cuda-9.2/lib64 -Wl,-rpath,/usr/local/cuda-9.2/lib64" cmake -DKOKKOS_ENABLE_CUDA=true -DQMC_USE_KOKKOS=1 -DKOKKOS_ENABLE_OPENMP=false -DKOKKOS_ARCH="SNB;Kepler35" -DKOKKOS_ENABLE_CUDA_UVM=true -DKOKKOS_ENABLE_CUDA_LAMBDA=true -DENABLE_MKL=1 -DMKL_ROOT="/opt/intel2018/mkl" -DKOKKOS_PREFIX=/scratch/epd/KOKKOS/kokkos -GNinja -DCMAKE_BUILD_TYPE=Release -DKOKKOS_CUDA_DIR=/usr/local/cuda-9.2 -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-9.2 -DKOKKOS_DEVICE=Cuda ..
```

No CUDA:
So far any working C++14 compiler I've tried.

# Non working builds:
this worked once, now dies in linking
