# Building with kokkos
Please refer to [Nick's](https://github.com/QMCPACK/miniqmc/wiki/KOKKOS-Branch) and [Ray's](https://github.com/rcclay/miniqmc/wiki/Build-Instructions) build instructions. 

# Current status of Jastrow kernel
In the current version relevant data structures have been converted into Views which is the Kokkos abstraction for multidimensional arrays with template parameters controlling in which memory space (host or device) the data resides and which data layout is imposed.
The relevant changes are made to ``src/QMCWaveFunctions/Jastrow/TwoBodyJastrow.h`` and  ``src/QMCWaveFunctions/Jastrow/BsplineFunctor.h``.

In general, we first add the Kokkos header:
```
#include <Kokkos_Core.hpp>
```

## Overview of ``src/QMCWaveFunctions/Jastrow/TwoBodyJastrow.h``:
The most relevant change is to replace the array ``Uat`` with a Kokkos view by replacing
```
Vector<valT> Uat;
```
with 
```
Kokkos::View<valT*,Kokkos::HostSpace> Uat;
```

As a consequence of introducing Kokkos views we need to adjust the syntax from brackets to parentheses when we access Kokkos views, i.e., ``Uat[iat]`` is replaced by ``Uat(iat)`` everywhere.

## Overview of ``src/QMCWaveFunctions/Jastrow/BsplineFunctor.h``: 
Here, the most relevant change is to replace the arrays representing the spline coefficients with Kokkos views:
```
const TinyVector<real_type, 16> A, dA, d2A, d3A;
aligned_vector<real_type> SplineCoefs;
std::vector<real_type> Parameters;
```
is replaced with
```
const Kokkos::Array<real_type, 16> A, dA, d2A, d3A;
Kokkos::View<real_type*,Kokkos::HostSpace> SplineCoefs;
Kokkos::View<real_type*[3],Kokkos::HostSpace> SplineDerivs;
Kokkos::View<real_type*,Kokkos::HostSpace> Parameters;
```
Again, we need to switch to parentheses when working with Kokkos Views, i.e., we replace ``SplineCoefs[i]``, ``SplineDerivs[i]``, ``and Parameters[i]`` with ``SplineCoefs(i)``, ``SplineDerivs(i)``, ``and Parameters(i)``. 