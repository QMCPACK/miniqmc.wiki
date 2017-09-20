# **Introduction**
In this report we develop and port two QMCPACK kernels of the miniqmc miniapp (spline and Jastrow evaluations) to the Kokkos C++ programming model, and at least one CPU and one GPU based architecture. We make an initial assessment of:
1. Capability (expressiveness, ability to achieve required levels of parallelization)
2. Performance (achieved time to solution on multiple architectures)
3. Portability (extent of modification required for performance on multiple architectures)
4. Suitability (deviation from desired application abstractions required to port or to obtain performance,    complexity, difficulty of learning curve)
5. Support (compiler, tools, documentation)

Desired improvements and extensions to improve the objective (1-3) and subjective (4,5) measures will be identified and communicated with the Kokkos team.

In this initial assessment we concentrate on objective (1,3,4) with only a partial performance evaluation. Objective 5 is at this stage not a specific issue, since only production level compilers and tools are required for using Kokkos. A particular goal of this first porting approach to Kokkos is to leave the code structure of QMCPACK intact, and provide a minimally invasive implementation. As a consequence some possible optimization strategies, such as kernels which work on multiple walkers at the same time were not attempted. If this allows ultimately for satisfying performance, the approach would minimize the effort necessary to adopt Kokkos in QMCPACK. The work corresponds to the second stage porting effort outlined in the Sandia Technical Report INSERT REPORT LINK HERE for an initial portable version. 

# **Implementation**

## Build System 

Integrating Kokkos into the existing CMake build system is straight forward. Kokkos supports inclusion of its own CMake files into existing projects. 

In the top level CMakeLists.txt we add: 
```
######################################################
#KOKKOS Interaction
######################################################
set(CMAKE_CXX_EXTENSIONS OFF)

SET( KOKKOS_PATH "/home/crtrott/Kokkos/kokkos" )
add_subdirectory( ${KOKKOS_PATH} ${qmcpack_BINARY_DIR}/kokkos )
include_directories(${Kokkos_INCLUDE_DIRS_RET})
LINK_LIBRARIES(kokkos)
```

We also need to remove QMCPACKs internal settings for architecture flags, which 
 * didn't work on all platforms in the first place
 * are now provided through Kokkos' CMake logic.

The net effect is a reduction of complexity of the build system. 
To provide architecture setting simply use the Kokkos options such as:
```
-DKOKKOS_HOST_ARCH=Power8
-DKOKKOS_GPU_ARCH=Pascal60
```

Currently for CUDA we require UVM as the memory space, which allows us to leave memory staging to the GPU memory to the driver runtime system. To configure on the Summit like testbeds use:
```
cmake -DKOKKOS_ENABLE_CUDA=true -DKOKKOS_ENABLE_OPENMP=false -DKOKKOS_ENABLE_CUDA_UVM=true -DCMAKE_CXX_COMPILER=${KOKKOS_PATH}/bin/nvcc_wrapper -DKOKKOS_GPU_ARCH=Pascal60 -DKOKKOS_HOST_ARCH=Power8 ../
```

On KNL use:
```
cmake -DKOKKOS_ENABLE_OPENMP=true -DCMAKE_CXX_COMPILER=icpc -DKOKKOS_HOST_ARCH=KNL ../
```

## Walker Parallelization Strategy

For the walker parallelization strategy a new capability in Kokkos called partitioning was utilized. It allows splitting of resources owned by the process over multiple master threads. For the Kokkos OpenMP backend this capability is implemented using OpenMP nested parallel execution. The outer level is utilized for walkers, while the inner levels are doing the parallelization for kernels acting on the data of each individual walker. Currently this approach is only available for the OpenMP backend, we expect it to be ready for CUDA in mid 2018. The fallback for CUDA compilation is to use a single walker per process, but launching multiple processes per GPU using the NVIDIA MPS server. The drawback of this approach is that otherwise shared data such as the spline arrays are duplicated in each process, similar to MPI only parallelization in the current QMCPACK production application. 

The code change to achieve the partitioning is to take the openMP parallel section in main() and change it into a C++11 lambda which is provided to the partition_master function of Kokkos:

```c++
// Old code
int main () {
  ...
  #pragma omp parallel 
  {
     // Walker Code Body 
  }
  ...
}

// New code
int main () {
  ...
  auto main_function = [&] (int partition_id, int num_partitions) {
     // Walker Code Body 
  }

  Kokkos::partition_master(main_function,num_threads/ncrews,ncrews);
}
```
Due to the above mentioned limitations in Kokkos the current partition_master call is implemented as: 
```c++
#if defined(KOKKOS_ENABLE_OPENMP) && !defined(KOKKOS_ENABLE_CUDA)
  int num_threads = Kokkos::OpenMP::thread_pool_size();
  printf("Partitioning\n");
  Kokkos::OpenMP::partition_master(main_function,num_threads/ncrews,ncrews);
#else
  main_function(0,1);
#endif

```

## Spline kernel
Each Monte Carlo step requires the evaluation of single particle orbitals (SPOs). The miniqmc miniapp uses a 3D tricubic B-spline based orbital representation for the evaluation of the SPOs. The 3D tricubic B-spline basis is a highly efficient representation for SPOs requiring only 64 elements at any given point in space. 
The Kokkos implementation of the spline kernel requires modifications to the data structures and expression of parallelism in the mini-app. 

### Data structures
The spline kernel evaluates the wavefunction, its gradient (a 3D vector containing the first derivative with respect to particle positions) and its hessian (a 3D tensor containing the second derivative with respect to particle positions). We convert several data structures related to these into _Views_ which is the Kokkos abstraction for multidimensional arrays with template parameters controlling in which memory space (host or device) the data resides and which data layout is imposed. Generally all _aligned_vector_ objects which are accesses inside of _parallel_for_ regions need to be replaced. The same is true for the _VectorSoaContainer_ which is replaced with a 2D _View_. Note that the Layout of the 2D _View_ is fixed to correspond with the legacy data layout for interoperability purposes during incremental Kokkos adoption. 

For example in _einspline_spo.hpp_ we replace:
```c++
  using vContainer_type = aligned_vector<T>;
  using gContainer_type = VectorSoaContainer<T, 3>;
  using hContainer_type = VectorSoaContainer<T, 6>;
```
with
```c++
  using vContainer_type = Kokkos::View<T*>;
  using gContainer_type = Kokkos::View<T*[3],Kokkos::LayoutLeft>;
  using hContainer_type = Kokkos::View<T*[6],Kokkos::LayoutLeft>;
```

Furthermore the spline class utilizes vectors of vectors for the _psi_ _grad_ and _hess_ members, which are now replaced with _Views_ of _Views_. 
```c++
// Old
  aligned_vector<vContainer_type *> psi;
  aligned_vector<gContainer_type *> grad;
  aligned_vector<hContainer_type *> hess;

// New
  Kokkos::View<vContainer_type*> psi;
  Kokkos::View<gContainer_type*> grad;
  Kokkos::View<hContainer_type*> hess;
```
This necessitates a particular way of allocation though using a `placement new` strategy:
```c++
// Old
 psi.resize(nBlocks);
 grad.resize(nBlocks);
 hess.resize(nBlocks);
 #pragma omp parallel for
 for (int i = 0; i < nBlocks; ++i)
 {
   psi[i]  = new vContainer_type(nSplinesPerBlock);
   grad[i] = new gContainer_type(nSplinesPerBlock);
   hess[i] = new hContainer_type(nSplinesPerBlock);
 }
// New
 psi = Kokkos::View<vContainer_type*>("Psi",nBlocks) ;
 grad = Kokkos::View<gContainer_type*>("Grad",nBlocks) ;
 hess = Kokkos::View<hContainer_type*>("Hess",nBlocks);
 for(int i=0; i<psi.extent(0); i++) {
   new (&psi(i)) vContainer_type("Psi_i",nSplinesPerBlock);
   new (&grad(i)) gContainer_type("Grad_i",nSplinesPerBlock);
   new (&hess(i)) hContainer_type("Hess_i",nSplinesPerBlock);
 }

```

For the actual bspline struct we add an additional _View_ member, but keep the old data handles available for interoperability purposes during an incremental Kokkos adoption. This again necessitates fixing the layout to the legacy layout, which in this case is not an issue since it is already optimal for the chosen parallelization strategy, which explicitly exploits vectorization on all architectures. 

```c++
// Old
typedef struct
{
  ...
  double *restrict coefs;
  ...
} multi_UBspline_3d_d;


// New
typedef struct
{
  ...
  typedef Kokkos::View<double****, Kokkos::LayoutRight> coefs_view_t;
  coefs_view_t coefs_view;
  double *restrict coefs;
  ...
} multi_UBspline_3d_d;
```
To allocate the splines we allocate the _View_ first and then extract the raw data pointer:
```c++
  spline->coefs_view = multi_UBspline_3d_d::coefs_view_t("Multi_UBspline_3d_d",Nx,Ny,Nz,N);
  spline->coefs = spline->coefs_view.data();
```

Deallocation generally relies on Kokkos' reference counting, and thus simply involves assigning a default constructure _View_:
```c++
// Old
    class Allocator
    {
      template <typename SplineType> void destroy(SplineType *spline)
      {
        einspline_free(spline->coefs);
        free(spline);
      }
    }
// New
    class Allocator
    {
      template <typename SplineType> void destroy(SplineType *spline)
      {
        // Delete View by setting it to an empty view and rely on reference counting of views.
        spline->coefs_view = typename SplineType::coefs_view_t();
        free(spline);
      }
    }

```

A last data structure issue are static global variables utilized for the interpolation in MultiBsplineData. Such as global static variables are not supported on some architectures. We instead make them non-static members of the MultiBspline class, and initialize them before launching parallel kernels. At the same time we move the free compute\_prefactor functions into the MultiBspline class as member functions. 

## Parallel Kernels

By using the partitioning strategy for Walkers the parallel kernels actually look like top-level parallel dispatches in Kokkos, eliminating the need to think about that extra level while implementing the code for each Walker. 

### Spline Kernel

The basic approach is to parallelize over data blocks in the _einspline\_spo_ class. The original code looped over those blocks in its _evaluate_ functions. For Kokkos parallelization we utilize its _tagged operator_ capability, which enables a single class to act as the functor for multiple kernels. This is a strategy utilized in a number of class based applications for example in LAMMPS. What this entails is to copy the body of each parallel loop into its own _operator_ member functions, which take a tag class as their first argument. These tag classes are defined as nested class definitions and are accompanied by corresponding execution policy typedefs:

```c++
struct einspline_spo {
  ...
  struct EvaluateVTag {};
  typedef Kokkos::TeamPolicy<EvaluateVTag> policy_v_t;
  typedef typename policy_v_t::member_type team_v_t;
  ...
};
```

The function split up into dispatch function and operator then becomes:
```c++
// Old
struct einspline_spo {
  ...
    inline void evaluate_v(const pos_type &p)
    {
      auto u = Lattice.toUnit(p);
      for (int i = 0; i < nBlocks; ++i)
        compute_engine.evaluate_v(einsplines[i], u[0], u[1], u[2], psi[i]->data(), psi[i]->size());
    }
 };
// New

struct einspline_spo {
  ...
    inline void evaluate_v(const pos_type &p)
    {
      pos = p;
      is_copy = true;
      compute_engine.copy_A44();
      Kokkos::parallel_for("EinsplineSPO::evalute_v",policy_v_t(nBlocks,1,32),*this);
      is_copy = false;
    }
    KOKKOS_INLINE_FUNCTION
    void operator() (const EvaluateVTag&, const team_v_t& team ) const {
      int block = team.league_rank();
      // Need KokkosInlineFunction on Tensor and TinyVector ....
      auto u = Lattice.toUnit(pos);
      //
      compute_engine.evaluate_v(team,&einsplines[block], u[0], u[1], u[2],
                                psi(block).data(), psi(block).extent(0));
    }
 };
```

The attentive reader will notice some new things in the dispatch function. In particular arguments to the function need to be made members of the class, so that they are captured in the functor and accessible in the parallel code section. Furthermore, the functor (i.e. the _einspline\_spo_ class instance) will be captured by value and copy constructed. Since the class has _View of Views_ data members which need to be manually deallocated, 
a _is\_copy_ flag needs to be added to prevent premature deallocation of data. 

```c++
  ~einspline_spo()
  {
    if(! is_copy) {
      if (psi.extent(0)) clean();
      einsplines = Kokkos::View<spline_type *>() ;
    }
  }
```

Another necessary change is the replacement of _inline_ with _KOKKOS\_INLINE\_FUNCTION_ for all functions which are subsequently called inside of the _operator_. For example:
```c++
template <typename T> struct MultiBspline
{
  ...
  template<class TeamType>
  KOKKOS_INLINE_FUNCTION
  void evaluate_v(const TeamType& team, const spliner_type *restrict spline_m, T x, T y, T z, T *restrict vals, size_t num_splines) const;
  ...
}
```

Furthermore, the team handle needs to be passed on for utilization of nested parallelism (including vector parallelism) in the evaluate function. In those functions loops decorated with `#pragma omp simd` are replaced with nested `parallel_for` calls using the `Kokkos::ThreadVectorRange` execution policy. 

```c++
// Old
  #pragma omp simd
  for(int n=0; n<num_splines; n++) {
    ...
  }
// New
  Kokkos::parallel_for(Kokkos::ThreadVectorRange(team,num_splines),
       [&](const int& n) {
    ...
  });
```
In this first pass through, we did not use Kokkos _Views_ all the way down to the lowest level. The previous strategy of extracting the pointers from the `aligned_vector` class was kept in place. 


 struct einspline_spo
  {
    //
    /** evaluate psi */
    inline void evaluate_v(const pos_type &p)
    {
      pos = p;
      is_copy = true;
      compute_engine.copy_A44();
      if(nSplines > nSplinesSerialThreshold_V)
        Kokkos::parallel_for("EinsplineSPO::evalute_v_parallel",policy_v_parallel_t(nBlocks,1,32),*this);
      else
        Kokkos::parallel_for("EinsplineSPO::evalute_v_serial",policy_v_serial_t(nBlocks,1,32),*this);
      is_copy = false;
    }
    KOKKOS_INLINE_FUNCTION
    void operator() (const EvaluateVTag&, const team_v_serial_t& team ) const {
      int block = team.league_rank();
      // Need KokkosInlineFunction on Tensor and TinyVector ....
      auto u = Lattice.toUnit(pos);
      //
      compute_engine.evaluate_v(team,&einsplines[block], u[0], u[1], u[2],
                                psi(block).data(), psi(block).extent(0));
    }
    //
    KOKKOS_INLINE_FUNCTION
    void operator() (const EvaluateVTag&, const team_v_parallel_t& team ) const {
      int block = team.league_rank();
      // Need KokkosInlineFunction on Tensor and TinyVector ....
      auto u = Lattice.toUnit(pos);
    //
     compute_engine.evaluate_v(team,&einsplines[block], u[0], u[1], u[2],
                               psi(block).data(), psi(block).extent(0));
    }

In _src/QMCWaveFunctions/einspline_spo.hpp_:
- Add _Kokkos::parallel_for_ to _evaluate_v_, _evaluate_vgl_ and tidy up data structures in _evaluate_v_, _evaluate_vgh_, _evaluate_vgl_
  <table>
  <tr>
  <td>

  ```c++
  struct einspline_spo
  {
    //
    /** evaluate psi */
    inline void evaluate_v(const pos_type &p)
    {
      //
      auto u = Lattice.toUnit(p);
      for (int i = 0; i < nBlocks; ++i)
        compute_engine.evaluate_v(einsplines[i], u[0], u[1], u[2], psi[i]->data(), psi[i]->size());
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
    }
    /** evaluate psi */
    inline void evaluate_v_pfor(const pos_type &p)
    {
      auto u = Lattice.toUnit(p);
      #pragma omp for nowait
      for (int i = 0; i < nBlocks; ++i)
        compute_engine.evaluate_v(einsplines[i], u[0], u[1], u[2], psi[i]->data(), psi[i]->size());
    }
    /** evaluate psi, grad and lap */
    inline void evaluate_vgl(const pos_type &p)
    {
      auto u = Lattice.toUnit(p);
      for (int i = 0; i < nBlocks; ++i)
        compute_engine.evaluate_vgl(einsplines[i], u[0], u[1], u[2],
                                    psi[i]->data(), grad[i]->data(), hess[i]->data(),
                                    psi[i]->size());
    }
    /** evaluate psi, grad and lap */
    inline void evaluate_vgl_pfor(const pos_type &p)
    {
      auto u = Lattice.toUnit(p);
      #pragma omp for nowait
      for (int i = 0; i < nBlocks; ++i)
        compute_engine.evaluate_vgl(einsplines[i], u[0], u[1], u[2],
                                    psi[i]->data(), grad[i]->data(), hess[i]->data(),
                                    psi[i]->size());
    }    
    //
    /** evaluate psi, grad and hess */
    inline void evaluate_vgh(const pos_type &p)
    {
      auto u = Lattice.toUnit(p);
      //
      //
      for (int i = 0; i < nBlocks; ++i)
        einsplines[i]->evaluate_vgh(u, *psi[i], *grad[i], *hess[i]);
        //     
        //
        //
        //      
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
    }
    /** evaluate psi, grad and hess */
    inline void evaluate_vgh_pfor(const pos_type &p)
    {
      auto u = Lattice.toUnit(p);
      #pragma omp for nowait
      for (int i = 0; i < nBlocks; ++i)
        compute_engine.evaluate_vgh(einsplines[i], u[0], u[1], u[2],
                                    psi[i]->data(), grad[i]->data(), hess[i]->data(),
                                    psi[i]->size());
    }
    //
  }
  ```  
  
  </td>
  <td>

  ```c++
  struct einspline_spo
  {
    //
    /** evaluate psi */
    inline void evaluate_v(const pos_type &p)
    {
      pos = p;
      is_copy = true;
      compute_engine.copy_A44();
      if(nSplines > nSplinesSerialThreshold_V)
        Kokkos::parallel_for("EinsplineSPO::evalute_v_parallel",policy_v_parallel_t(nBlocks,1,32),*this);
      else
        Kokkos::parallel_for("EinsplineSPO::evalute_v_serial",policy_v_serial_t(nBlocks,1,32),*this);
      is_copy = false;
    }
    KOKKOS_INLINE_FUNCTION
    void operator() (const EvaluateVTag&, const team_v_serial_t& team ) const {
      int block = team.league_rank();
      // Need KokkosInlineFunction on Tensor and TinyVector ....
      auto u = Lattice.toUnit(pos);
      //
      compute_engine.evaluate_v(team,&einsplines[block], u[0], u[1], u[2],
                                psi(block).data(), psi(block).extent(0));
    }
    //
    KOKKOS_INLINE_FUNCTION
    void operator() (const EvaluateVTag&, const team_v_parallel_t& team ) const {
      int block = team.league_rank();
      // Need KokkosInlineFunction on Tensor and TinyVector ....
      auto u = Lattice.toUnit(pos);
    //
     compute_engine.evaluate_v(team,&einsplines[block], u[0], u[1], u[2],
                               psi(block).data(), psi(block).extent(0));
    }
    /** evaluate psi */
    inline void evaluate_v_pfor(const pos_type &p)
    {
      auto u = Lattice.toUnit(p);
      #pragma omp for nowait
      for (int i = 0; i < nBlocks; ++i)
        compute_engine.evaluate_v(&einsplines[i], u[0], u[1], u[2], &psi(i,0), psi.extent(0));
    }
    /** evaluate psi, grad and lap */
    inline void evaluate_vgl(const pos_type &p)
    {
      auto u = Lattice.toUnit(p);
      for (int i = 0; i < nBlocks; ++i)
        compute_engine.evaluate_vgl(&einsplines[i], u[0], u[1], u[2],
                                    psi(i).data(), grad(i).data(), hess(i).data(),
                                    psi(i).extent(0));
    }
    /** evaluate psi, grad and lap */
    inline void evaluate_vgl_pfor(const pos_type &p)
    {
      auto u = Lattice.toUnit(p);
      #pragma omp for nowait
      for (int i = 0; i < nBlocks; ++i)
        compute_engine.evaluate_vgl(&einsplines[i], u[0], u[1], u[2],
                                    psi(i).data(), grad(i).data(), hess(i).data(),
                                    psi(i).extent(0));
    }    
    //    
    /** evaluate psi, grad and hess */
    inline void evaluate_vgh(const pos_type &p)
    {
      pos = p;
      is_copy = true;
      compute_engine.copy_A44();
      if(nSplines > nSplinesSerialThreshold_VGH)
        Kokkos::parallel_for("EinsplineSPO::evalute_vgh",policy_vgh_parallel_t(nBlocks,1,32),*this);
      else
        Kokkos::parallel_for("EinsplineSPO::evalute_vgh",policy_vgh_serial_t(nBlocks,1,32),*this);
      is_copy = false;
    }
    //
    KOKKOS_INLINE_FUNCTION
    void operator() (const EvaluateVGHTag&, const team_vgh_parallel_t& team ) const {
      int block = team.league_rank();
      auto u = Lattice.toUnit(pos);
      compute_engine.evaluate_vgh(team,&einsplines[block], u[0], u[1], u[2],
                                        psi(block).data(), grad(block).data(), hess(block).data(),
                                        psi(block).extent(0));
    }
    //
    KOKKOS_INLINE_FUNCTION
    void operator() (const EvaluateVGHTag&, const team_vgh_serial_t& team ) const {
      int block = team.league_rank();
      auto u = Lattice.toUnit(pos);
      compute_engine.evaluate_vgh(team,&einsplines[block], u[0], u[1], u[2],
                                       psi(block).data(), grad(block).data(), hess(block).data(),
                                       psi(block).extent(0));
    }    
    /** evaluate psi, grad and hess */
    inline void evaluate_vgh_pfor(const pos_type &p)
    {
      auto u = Lattice.toUnit(p);
      #pragma omp for nowait
      for (int i = 0; i < nBlocks; ++i)
        compute_engine.evaluate_vgh(&einsplines[i], u[0], u[1], u[2],
                                    psi(i).data(), grad(i).data(), hess(i).data(),
                                    psi(i).extent(0));
    }
    //
  }
  ```
  
  </td>
  </tr>
  </table>
***   

## Jastrow kernel


### Data structures
***
In _src/Numerics/LinearFit.h_: Add new function _LinearFit_ for _Kokkos::vector_.
<table>
<tr>
<td>

```c++
//
//
#include "Numerics/DeterminantOperators.h"
//
//
namespace qmcplusplus
{
  //
  //
  //
  //
  //
  //
  //
  //
  //
  //
  //  
  //  
  //  
  //  
  //  
  //  
  //  
  //  
  //    
  //  
  //  
  //  
  //    
  //  
  //  
  //  
  //  
  //  
  //
}
//
```
</td>
<td>

```c++
//
//
#include "Numerics/DeterminantOperators.h"
#include <Kokkos_Vector.hpp>
//
namespace qmcplusplus
{
  template <typename T>
  inline void LinearFit(std::vector<T> &y, Matrix<T> &A, Kokkos::vector<T> &coefs)
  {
    int N = A.size(0);
    int M = A.size(1);
    if (y.size() != N)
    {
      app_error() << "Differernt number of rows in basis functions that in data "
                  << "points in LinearFit.  Exitting.\n";
      abort();
    }
    // Construct alpha matrix
    Matrix<T> alpha(M, M);
    alpha = 0.0;
    for (int j = 0; j < M; j++)
      for (int k = 0; k < M; k++)
        for (int i = 0; i < N; i++)
          alpha(k, j) += A(i, j) * A(i, k);
    // Next, construct beta vector
    std::vector<T> beta(M, 0.0);
    for (int k = 0; k < M; k++)
      for (int i = 0; i < N; i++)
        beta[k] += y[i] * A(i, k);
    invert_matrix(alpha, false);
    coefs.resize(M, 0.0);
    for (int i = 0; i < M; i++)
      for (int j = 0; j < M; j++)
        coefs[i] += alpha(i, j) * beta[j];
  }
}
//
```
</td>
</tr>
</table>

***

In _src/QMCWaveFunctions/Jastrow/BsplineFunctor.h_:
<table>
<tr>
<td>
  
```c++
#include <cstdio>
//
//  
 /*!
  * @file BsplineFunctor.h
 */
//
namespace qmcplusplus
{
//
template <class T> struct BsplineFunctor : public OptimizableFunctorBase
{
  typedef real_type value_type;
  int NumParams;
  int Dummy;
  const TinyVector<real_type, 16> A, dA, d2A, d3A;
  aligned_vector<real_type> SplineCoefs;
  //
  // static const real_type A[16], dA[16], d2A[16];
  real_type DeltaR, DeltaRInv;
  real_type CuspValue;
  real_type Y, dY, d2Y;
  // Stores the derivatives w.r.t. SplineCoefs
  // of the u, du/dr, and d2u/dr2
  std::vector<TinyVector<real_type, 3>> SplineDerivs;
  std::vector<real_type> Parameters;
  std::vector<std::string> ParameterNames;
  std::string elementType, pairType;
  std::string fileName;
  //
  int ResetCount;
  bool notOpt;
  bool periodic;
  //
  //
  //
  void evaluateVGL(const int iStart, const int iEnd, 
                   const T* _distArray,  T* restrict _valArray,
                   T* restrict _gradArray, T* restrict _laplArray, 
                   T* restrict distArrayCompressed, int* restrict distIndices ) const;
};
//
//
}
```
</td>
<td>
  
```c++
#include <cstdio>
#include <Kokkos_Vector.hpp>
//  
 /*!
  * @file BsplineFunctor.h
 */
//
namespace qmcplusplus
{
//
template <class T> struct BsplineFunctor : public OptimizableFunctorBase
{
  typedef real_type value_type;
  int NumParams;
  int Dummy;
  TinyVector<real_type, 16> A, dA, d2A, d3A;
  Kokkos::vector<real_type> SplineCoefs;
  //
  // static const real_type A[16], dA[16], d2A[16];
  real_type DeltaR, DeltaRInv;
  real_type CuspValue;
  real_type Y, dY, d2Y;
  // Stores the derivatives w.r.t. SplineCoefs
  // of the u, du/dr, and d2u/dr2
  Kokkos::vector<TinyVector<real_type, 3>> SplineDerivs;
  Kokkos::vector<real_type> Parameters;
  Kokkos::vector<std::string> ParameterNames;
  std::string elementType, pairType;
  std::string fileName;
  //
  int ResetCount;
  bool notOpt;
  bool periodic;
  //
  //
  template <typename TeamType>
  void evaluateVGL(const TeamType& team, const int iStart, const int iEnd,
                   const T* _distArray,  T* restrict _valArray,
                   T* restrict _gradArray, T* restrict _laplArray, 
                   T* restrict distArrayCompressed, int* restrict distIndices ) const;
};
//
//
}
```
</td>
</tr>  
</table>


### Parallel execution



# **Assessment**
We assess our Kokkos implementation of the spline and Jastrow kernels on the following architectures.
- Many-core architecture: Intel Xeon Phi (KNL)
- GPU: Nvidia K40 

## Spline kernel



## Jastrow kernel





# **Conclusions and Future Work**




# **Acknowledgements**
This research was supported by the Exascale Computing Project (ECP), Project Number: 17-SC-20-SC, a collaborative effort of two DOE organizations—the Office of Science and the National Nuclear Security Administration responsible for the planning and preparation of a capable exascale ecosystem including software, applications, hardware, advanced system engineering, and early testbed platforms to support the nation’s exascale computing imperative.