# Build instructions
To build with Kokkos, first checkout github.com/kokkos/kokkos.git .  Let's assume you've placed the top level Kokkos directory in ${KOKKOS_ROOT}.  Then, navigate to the miniqmc/build directory.  The following cmake command will build for a Power8 based CPU with OpenMP threading, assuming the GCC compiler is used:
```
> cmake -DQMC_USE_KOKKOS=1 \
      -DKOKKOS_PREFIX=${KOKKOS_ROOT} \
      -DKOKKOS_ARCH="Power8" \
      -DKOKKOS_ENABLE_OPENMP=true \
      -DKOKKOS_ENABLE_EXPLICIT_INSTANTIATION=false \
      -DCMAKE_CXX_FLAGS="-Drestrict=__restrict__ -D__forceinline=inline" .. 
```
The CMAKE_CXX_FLAGS are to deal with the handling of the "restrict" and "__forceinline" keywords that appear in miniqmc.  Analogous flags for different compilers can be found in their reference.

For CUDA, assuming a Power8 host and a P100 Nvidia Card, we use the following:
```
> cmake -DQMC_USE_KOKKOS=1 \
      -DKOKKOS_PREFIX=${KOKKOS_ROOT} \
      -DKOKKOS_ENABLE_CUDA=true \
      -DKOKKOS_ENABLE_OPENMP=false \
      -DKOKKOS_ARCH="Power8;Pascal60" \
      -DKOKKOS_ENABLE_CUDA_UVM=true \
      -DKOKKOS_ENABLE_CUDA_LAMBDA=true \
      -DKOKKOS_ENABLE_EXPLICIT_INSTANTIATION=false \
      -DCMAKE_CXX_COMPILER=${KOKKOS_ROOT}/bin/nvcc_wrapper \
      -DCMAKE_CXX_FLAGS="-Drestrict=__restrict__ -D__forceinline=inline " .. 
```
KOKKOS_ENABLE_CUDA=true and KOKKOS_ENABLE_CUDA_UVM=true must be set.  Notice also that the compiler CMAKE_CXX_COMPILER is hijacked by the Kokkos nvcc wrapper.  
# Runtime Instructions
## OpenMP
It is recommended that the following run time variables be set:
* export OMP_PROC_BIND=spread
* export OMP_PLACES=threads
* export OMP_NUM_THREADS=[put available/desired number of threads here]

Moreover, for asynchronous multi-walker moves using the partition_master construct, nested threading must be enabled.  This is done with the following:
* export OMP_NESTED=true
* export OMP_NUM_THREADS=[comma separated list]

See https://gcc.gnu.org/onlinedocs/libgomp/OMP_005fNUM_005fTHREADS.html
 
# Known Issues/Limitations

_Notes about the limitations of either the miniapp or Kokkos_

