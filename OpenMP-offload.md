Welcome to the miniqmc for OpenMP offload wiki!
### Build
Check out `OMP_offload` branch
```
git co OMP_offload
```
See build options in miniQMC [How-to](https://github.com/QMCPACK/miniqmc/wiki/How-to-build-and-run-miniQMC) Guides.

We introduce a new option `ENABLE_OFFLOAD` in the current CMake setting to turn on/off offloading.
```
 -DENABLE_OFFLOAD=1  # offload to accelerators like GPU
 -DENABLE_OFFLOAD=0  # default, offload to CPU host
```
Currently, the offload feature is supported on XL and Clang compilers.
Clang requires `OLCF_CUDA_ROOT` environment variable pointing to the CUDA install folder.

For the moment, XL is identified as Clang by CMake (<3.11), the following workaround solves the issue.
```cmake -DCMAKE_CXX_COMPILER="mpixlC" -DCMAKE_CXX_COMPILER_ID='XL' -DENABLE_OFFLOAD=1 ..```

### Run
Offload feature is currently implemented on `check_spo` miniapp.
It accepts command line arguments `-a, -g, -w, -a, -m, -n`
```
-a size of each spline tile
-g adjusts supercell size
-w number of walkers. Equal to the number of CPU threads if not specified.
-a tiling (cache blocking) size. Equal to the number of splines if not specified.
-m spline mesh "px py pz"
-n number of iterations
```

The old check_spo is renamed as check_spo_batched. The following option is only available with check_spo_batched
```
-f avoid transfer back data for checking. Must be used when measuring performance.
```
### Benchmark example
```OMP_NUM_THREADS=10 ./bin/check_spo -g "2 2 2" -w 128 -n 5```

## Known Issues/Limitations
1. When offloading is enabled, the code is verified on Summit (Power9+Volta) with the IBM XL compiler.
1. X86+Nvidia GPU verification is pending due to the [patch](https://reviews.llvm.org/D47849) of llvm.