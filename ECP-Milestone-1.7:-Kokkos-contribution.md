# **Introduction**
In this report we develop and port two QMCPACK kernels of the miniqmc miniapp (spline and Jastrow evaluations) to the Kokkos C++ programming model, and at least one CPU and one GPU based architecture. We make an initial assessment of:
1. Capability (expressiveness, ability to achieve required levels of parallelization)
2. Performance (achieved time to solution on multiple architectures)
3. Portability (extent of modification required for performance on multiple architectures)
4. Suitability (deviation from desired application abstractions required to port or to obtain performance,    complexity, difficulty of learning curve)
5. Support (compiler, tools, documentation)

Desired improvements and extensions to improve the objective (1-3) and subjective (4,5) measures will be identified and communicated with the Kokkos team.


# **Implementation**
We implement the Kokkos C++ programming model in the spline and Jastrow kernels in order to achieve portability on multiple architectures.

## Spline kernel
Each Monte Carlo step requires the evaluation of single particle orbitals (SPOs). The miniqmc miniapp uses a 3D tricubic B-spline based orbital representation for the evaluation of the SPOs. The 3D tricubic B-spline basis is a highly efficient representation for SPOs requiring only 64 elements at any given point in space. 
The Kokkos implementation of the spline kernel requires modifications to the data structures and expression of parallelism in the mini-app. 

### Data structures
The spline kernel evaluates the wavefunction, its gradient (a 3D vector containing the first derivative with respect to particle positions) and its hessian (a 3D tensor containing the second derivative with respect to particle positions). We convert several data structures related to these into _Views_ which is the Kokkos abstraction for multidimensional arrays with template parameters controlling in which memory space (host or device) the data resides and which data layout is imposed.
***  

In _src/einspline/multi_bspline_create.cpp_ (renamed _src/einspline/multi_bspline_create.c_):
<table border="0">
<tr>
<td>
<pre lang="c++">
void set_multi_UBspline_3d_s_d(multi_UBspline_3d_s *spline, int num, double *data)
{
  ...
  double *spline_tmp = malloc(sizeof(double) * Nx * Ny * Nz);
  ...
}
</pre>
</td>
<td>
<pre lang="c++">
void set_multi_UBspline_3d_s_d(multi_UBspline_3d_s *spline, int num, double *data)
{
  ...
  double *spline_tmp = (double*) malloc(sizeof(double) * Nx * Ny * Nz);
  ...
}
</pre>
</td>
</tr>
</table>

***  

In _src/einspline/multi_bspline_structs.h_:  
- Add Kokkos header file  
  ```c++
  ...
  #include <Kokkos_Core.hpp>
  ...
  ```  
- Create Kokkos views
  <table border="0">
  <tr>
  <td>
  <pre lang="c++">
  typedef struct
  {
    <br>
    spline_code spcode;
    type_code tcode;
    double *restrict coefs;
    <br>
    intptr_t x_stride, y_stride, z_stride;
    Ugrid x_grid, y_grid, z_grid;
    BCtype_d xBC, yBC, zBC;
    int num_splines;
    size_t coefs_size;
  } multi_UBspline_3d_d;
  </pre>  
  </td>
  <td>
  <pre lang="c++">
  typedef struct
  {
    typedef Kokkos::View<double****, Kokkos::LayoutRight> coefs_view_t;
    spline_code spcode;
    type_code tcode;
    double *restrict coefs;
    coefs_view_t coefs_view;
    intptr_t x_stride, y_stride, z_stride;
    Ugrid x_grid, y_grid, z_grid;
    BCtype_d xBC, yBC, zBC;
    int num_splines;
    size_t coefs_size;
  } multi_UBspline_3d_d;
  </pre>
  </td>
  </tr>
  </table> 

***   

In _src/spline2/bspline_allocator.cpp_:  
- Remove functions.  
  <table border="0">
  <tr>
  <td>
  <pre lang="c++">
  extern "C" {    
  
  void set_multi_UBspline_3d_d(multi_UBspline_3d_d *spline, int spline_num, double *data);
  void set_multi_UBspline_3d_s(multi_UBspline_3d_s *spline, int spline_num, float *data);

  multi_UBspline_3d_s 
  *einspline_create_multi_UBspline_3d_s(Ugrid x_grid, Ugrid y_grid, Ugrid z_grid, BCtype_s xBC, BCtype_s yBC, BCtype_s zBC, int num_splines);

  UBspline_3d_s 
  *einspline_create_UBspline_3d_s(Ugrid x_grid, Ugrid y_grid, Ugrid z_grid, BCtype_s xBC, BCtype_s yBC, BCtype_s zBC, float *data);

  multi_UBspline_3d_d 
  *einspline_create_multi_UBspline_3d_d(Ugrid x_grid, Ugrid y_grid, Ugrid z_grid, BCtype_d xBC, BCtype_d yBC, BCtype_d zBC, int num_splines);

  UBspline_3d_d 
  *einspline_create_UBspline_3d_d(Ugrid x_grid, Ugrid y_grid, Ugrid z_grid, BCtype_d xBC, BCtype_d yBC, BCtype_d zBC, double *data);
  }
  </pre>  
  </td>
  <td>
  <pre lang="c++">
  extern "C" {
  void set_multi_UBspline_3d_d(multi_UBspline_3d_d *spline, int spline_num, double *data);
  void set_multi_UBspline_3d_s(multi_UBspline_3d_s *spline, int spline_num, float *data);
  <br>
  <br>
  <br>
  <br>
  <br>
  <br>
  <br>
  <br>
  }
  </pre>
  </td>
  </tr>
  </table>   

- Changes in deallocation.  
  <table border="0">
  <tr>
  <td>
  <pre lang="c++">
  void Allocator::set(double *indata, multi_UBspline_3d_s *spline, int i)
  {
    ...
    einspline_free(singleS->coefs);
    ...
  }
  </pre>  
  </td>
  <td>
  <pre lang="c++">
  void Allocator::set(double *indata, multi_UBspline_3d_s *spline, int i)
  {
    ...
    einspline_free((void*)singleS->coefs);
    ...
  }
  </pre>
  </td>
  </tr>
  </table>

***     

In _src/spline2/bspline_allocator.hpp_:  
  - Delete Kokkos view by setting it to an empty view and relying on reference counting of views.  
    <table border="0">
    <tr>
    <td>
    <pre lang="c++">
    class Allocator
    {
      ...
      template <typename SplineType> void destroy(SplineType *spline)
      {
        <br>
        einspline_free(spline->coefs);
        free(spline);
      }
      ...
    }
    </pre>  
    </td>
    <td>
    <pre lang="c++">
    class Allocator
    {
      ...
      template <typename SplineType> void destroy(SplineType *spline)
      {
        // Delete View by setting it to an empty view and rely on reference counting of views.
        spline->coefs_view = typename SplineType::coefs_view_t();
        free(spline);
      }
      ...
    }
    </pre>
    </td>
    </tr>
    </table> 

***   

In _src/spline2/einspline_allocator.cpp_ (Renamed _src/spline2/einspline_allocator.c_):  
- Add Kokkos header file  
  ```c++
  #include <Kokkos_Core.hpp>
  ```
- Remove _inline_ specifier for all _einspline_alloc_ and _einspline_free_.
  Modify multi_Bspline creation:  
  <table border="0">
  <tr>
  <td>
  <pre lang="c++">
  multi_UBspline_3d_s *
  einspline_create_multi_UBspline_3d_s(Ugrid x_grid, Ugrid y_grid, Ugrid z_grid,
                                       BCtype_s xBC, BCtype_s yBC, BCtype_s zBC,
                                        int num_splines)
  {
     // Create new spline
     multi_UBspline_3d_s *restrict spline = malloc(sizeof(multi_UBspline_3d_s));
     ...
  }
  ...
  <br>
  multi_UBspline_3d_d *
  einspline_create_multi_UBspline_3d_d(Ugrid x_grid, Ugrid y_grid, Ugrid z_grid,
                                       BCtype_d xBC, BCtype_d yBC, BCtype_d zBC,
                                       int num_splines)
  {
    // Create new spline
    multi_UBspline_3d_d *restrict spline = malloc(sizeof(multi_UBspline_3d_d));
    ...
  }
  ...  
  </pre>  
  </td>
  <td>
  <pre lang="c++">
  multi_UBspline_3d_s *
  einspline_create_multi_UBspline_3d_s(Ugrid x_grid, Ugrid y_grid, Ugrid z_grid,
                                       BCtype_s xBC, BCtype_s yBC, BCtype_s zBC,
                                        int num_splines)
  {
    // Create new spline
    multi_UBspline_3d_s *restrict spline = (multi_UBspline_3d_s *)malloc(sizeof(multi_UBspline_3d_s));
    ...
  }
  ...
  <br>
  multi_UBspline_3d_d *
  einspline_create_multi_UBspline_3d_d(Ugrid x_grid, Ugrid y_grid, Ugrid z_grid,
                                       BCtype_d xBC, BCtype_d yBC, BCtype_d zBC,
                                       int num_splines)
  {
     // Create new spline
     multi_UBspline_3d_d *restrict spline = new multi_UBspline_3d_d;
  ...
  }
  ...
  </pre>
  </td>
  </tr>
  </table>
- Create Kokkos view  
  <table border="0">
  <tr>
  <td>
  <pre lang="c++">
  <br>
  spline->coefs_size = (size_t)Nx * spline->x_stride;
  <br>
  <br>
  spline->coefs = (double *)einspline_alloc(sizeof(double) * spline->coefs_size, QMC_CLINE);  
  <br>
  <br>
  <br>
  <br>
  <br>
  <br>
  <br>
  <br>
  <br>
  <br>
  <br>
  </pre>  
  </td>
  <td>
  <pre lang="c++">
  // Create KokkosView
  spline->coefs_view = multi_UBspline_3d_d::coefs_view_t("Multi_UBspline_3d_d",Nx,Ny,Nz,N);
  // Check data layout is as expected
  int strides[4];
  spline->coefs_view.stride(strides);
  if(spline->x_stride!=strides[0] ||
    spline->y_stride!=strides[1] ||
    spline->z_stride!=strides[2] ||
    1!=strides[3])
    fprintf(stderr, "Kokkos View has non-compatible strides %i %i | %i %i | %i %i\n",
        spline->x_stride,strides[0],
        spline->y_stride,strides[1],
        spline->z_stride,strides[2]
        );
  spline->coefs = spline->coefs_view.data();
  </pre>
  </td>
  </tr>
  </table> 

- Modify Bspline creation  
  <table border="0">
  <tr>
  <td>
  <pre lang="c++">
  UBspline_3d_d *einspline_create_UBspline_3d_d(Ugrid x_grid, Ugrid y_grid,
                                                Ugrid z_grid, BCtype_d xBC,
                                                BCtype_d yBC, BCtype_d zBC,
                                                double *data)
  {
    // Create new spline
    UBspline_3d_d *restrict spline = malloc(sizeof(UBspline_3d_d));
    ...
  }
  ...

  UBspline_3d_s *einspline_create_UBspline_3d_s(Ugrid x_grid, Ugrid y_grid,
                                                Ugrid z_grid, BCtype_s xBC,
                                                BCtype_s yBC, BCtype_s zBC,
                                                float *data)
  {
    // Create new spline
    UBspline_3d_s *spline = malloc(sizeof(UBspline_3d_s));
    ...
  }
  ...  
  </pre>  
  </td>
  <td>
  <pre lang="c++">
  UBspline_3d_d *einspline_create_UBspline_3d_d(Ugrid x_grid, Ugrid y_grid,
                                                Ugrid z_grid, BCtype_d xBC,
                                                BCtype_d yBC, BCtype_d zBC,
                                                double *data)
  {
    // Create new spline
    UBspline_3d_d *restrict spline = (UBspline_3d_d *)malloc(sizeof(UBspline_3d_d));
    ...
  }
  ...

  UBspline_3d_s *einspline_create_UBspline_3d_s(Ugrid x_grid, Ugrid y_grid,
                                                Ugrid z_grid, BCtype_s xBC,
                                                BCtype_s yBC, BCtype_s zBC,
                                                float *data)
  {
    // Create new spline
    UBspline_3d_s *spline = (UBspline_3d_s *)malloc(sizeof(UBspline_3d_s));
    ...
  }
  ...
  </pre>
  </td>
  </tr>
  </table>

***  
In _src/spline2/einspline_allocator.h_:  
- Add multi_Bspline and Bspline functions  
  <table border="0">
  <tr>
  <td>
  <pre lang="c++">
  extern "C" {
    #endif
    <br>
    void *einspline_alloc(size_t size, size_t alignment);
    <br>
    void einspline_free(void *ptr); 
    <br>
    <br>
    <br>
    <br>
    <br>
    <br>
    <br>
    <br>
    <br>
    <br>
    <br>
    <br>
    #ifdef __cplusplus
  }  
  </pre>  
  </td>
  <td>
  <pre lang="c++">
  extern "C" {
    <br>
    <br> 
    void *einspline_alloc(size_t size, size_t alignment);
    <br>
    void einspline_free(void *ptr);
    <br>
    multi_UBspline_3d_s 
    *einspline_create_multi_UBspline_3d_s(Ugrid x_grid, Ugrid y_grid, Ugrid z_grid, BCtype_s xBC, BCtype_s yBC, BCtype_s zBC, int num_splines);
    <br>
    multi_UBspline_3d_d 
    *einspline_create_multi_UBspline_3d_d(Ugrid x_grid, Ugrid y_grid, Ugrid z_grid, BCtype_d xBC, BCtype_d yBC, BCtype_d zBC, int num_splines);
    <br>
    UBspline_3d_s 
    *einspline_create_UBspline_3d_s(Ugrid x_grid, Ugrid y_grid, Ugrid z_grid, BCtype_s xBC, BCtype_s yBC, BCtype_s zBC, float *data);
    <br>
    UBspline_3d_d 
    *einspline_create_UBspline_3d_d(Ugrid x_grid, Ugrid y_grid, Ugrid z_grid, BCtype_d xBC, BCtype_d yBC, BCtype_d zBC, double *data);
    <br>
  }
  </pre>
  </td>
  </tr>
  </table>

*** 



### Parallel execution
In _src/QMCWaveFunctions/einspline_spo.hpp_:
- Add _Kokkos::parallel_for_ to evaluate_vgh
  <table border="0">
  <tr>
  <td>
  <pre lang="c++">
  struct einspline_spo
  {
    <br>
    <br>
    <br>
    <br>
    <br>
    <br>
    <br> 
    // using spline_type=MultiBspline<T>;
    using pos_type        = TinyVector<T, 3>;
    using vContainer_type = aligned_vector<T>;
    ...
    <br>
    lattice_type Lattice;
    <br>
    <br>
    <br>
    <br>
    <br>
    <br>
    <br>
    aligned_vector<spline_type *> einsplines;
    ...
    // default constructor
    einspline_spo()
        : nBlocks(0), nSplines(0), firstBlock(0), lastBlock(0), Owner(false)
    {
    }
    // disable copy constructor
    einspline_spo(const einspline_spo &in) = delete;
    // disable copy operator
    einspline_spo &operator=(const einspline_spo &in) = delete;
    ...
    einspline_spo(einspline_spo &in, int ncrews, int crewID)
        : Owner(false), Lattice(in.Lattice)
    {
      nSplines         = in.nSplines;
      nSplinesPerBlock = in.nSplinesPerBlock;
      ...
    }
    ...
    ~einspline_spo()
    {
      <br>
      if (psi.size()) clean();
      if (Owner)
        for (int i = 0; i < nBlocks; ++i)
          delete einsplines[i];
    <br>
    }
    ...
    /** evaluate psi */
    inline void evaluate_v(const pos_type &p)
    {
 -    auto u = Lattice.toUnit(p);
 -    for (int i = 0; i < nBlocks; ++i)
 -      compute_engine.evaluate_v(einsplines[i], u[0], u[1], u[2], psi[i]->data(), psi[i]->size());
 +    pos = p;
 +    is_copy = true;
 +    Kokkos::parallel_for(policy_v_t(nBlocks,1),*this);
 +    is_copy = false;
 +  }
 +  KOKKOS_INLINE_FUNCTION
 +  void operator() (const EvaluateVTag&, const team_t& team ) const {
 +    int block = team.league_rank();
 +    auto u = Lattice.toUnit(pos);
 +    compute_engine.evaluate_v(einsplines[block], u[0], u[1], u[2],
 +                              psi[block]->data(), psi[block]->size());
    }
    ...
    /** evaluate psi, grad and hess */
    inline void evaluate_vgh(const pos_type &p)
    {
      auto u = Lattice.toUnit(p);
      <br>
      for (int i = 0; i < nBlocks; ++i)
        einsplines[i]->evaluate_vgh(u, *psi[i], *grad[i], *hess[i]);
      <br>
      <br>
      <br>
      <br>
      <br>
      <br>
      <br>
    }
    ...
  </pre>  
  </td>
  <td>
  <pre lang="c++">
  struct einspline_spo
  {
    struct EvaluateVTag {};
    struct EvaluateVGHTag {};
    typedef Kokkos::TeamPolicy<EvaluateVTag> policy_v_t;
    typedef Kokkos::TeamPolicy<EvaluateVGHTag> policy_vgh_t;


    <br>
    typedef typename Kokkos::TeamPolicy<>::member_type team_t;
    <br>
    // using spline_type=MultiBspline<T>;
    using pos_type        = TinyVector<T, 3>;
    using vContainer_type = aligned_vector<T>;
    ...
    <br>
    lattice_type Lattice;
    <br>
    // Needed to be stored in class since we use it as the functor
    pos_type pos;
    <br>
    // mark instance as copy
    bool is_copy;
    <br> 
    aligned_vector<spline_type *> einsplines;
    ...
    // default constructor
    einspline_spo()
        : nBlocks(0), nSplines(0), firstBlock(0), lastBlock(0), Owner(false), is_copy(false)
    {
    }
    // disable copy constructor
    // einspline_spo(const einspline_spo &in) = delete;
    // disable copy operator
    einspline_spo &operator=(const einspline_spo &in) = delete;
    ...
    einspline_spo(einspline_spo &in, int ncrews, int crewID)
        : Owner(false), Lattice(in.Lattice), is_copy(false)
    {
      nSplines         = in.nSplines;
      nSplinesPerBlock = in.nSplinesPerBlock;
      ...
    }
    ...
    ~einspline_spo()
    {
      if(! is_copy) {
      if (psi.size()) clean();
      if (Owner)
        for (int i = 0; i < nBlocks; ++i)
          delete einsplines[i];
      }
    }
    ...
    /** evaluate psi */
    inline void evaluate_v(const pos_type &p)
    {
 -    auto u = Lattice.toUnit(p);
 -    for (int i = 0; i < nBlocks; ++i)
 -      compute_engine.evaluate_v(einsplines[i], u[0], u[1], u[2], psi[i]->data(), psi[i]->size());
 +    pos = p;
 +    is_copy = true;
 +    Kokkos::parallel_for(policy_v_t(nBlocks,1),*this);
 +    is_copy = false;
 +  }
 +  KOKKOS_INLINE_FUNCTION
 +  void operator() (const EvaluateVTag&, const team_t& team ) const {
 +    int block = team.league_rank();
 +    auto u = Lattice.toUnit(pos);
 +    compute_engine.evaluate_v(einsplines[block], u[0], u[1], u[2],
 +                              psi[block]->data(), psi[block]->size());
    ...    
    /** evaluate psi, grad and hess */
    inline void evaluate_vgh(const pos_type &p)
    {
      pos = p;
      is_copy = true;
      Kokkos::parallel_for(policy_vgh_t(nBlocks,1),*this);
      is_copy = false;
    }
    <br>
    KOKKOS_INLINE_FUNCTION
    void operator() (const EvaluateVGHTag&, const team_t& team ) const {
      int block = team.league_rank();
      auto u = Lattice.toUnit(pos);
      einsplines[block]->evaluate_vgh(u, *psi[block], *grad[block], *hess[block]);
    }
    ...
  </pre>
  </td>
  </tr>
  </table>



## Jastrow kernel




# **Assessment**
We assess our Kokkos implementation of the spline and Jastrow kernels on the following architectures.
- Many-core architecture: Intel Xeon Phi (KNL)
- GPU: Nvidia K40 

## Spline kernel



## Jastrow kernel





# **Conclusions and Future Work**




# **Acknowledgements**
This research was supported by the Exascale Computing Project (ECP), Project Number: 17-SC-20-SC, a collaborative effort of two DOE organizations—the Office of Science and the National Nuclear Security Administration—responsible for the planning and preparation of a capable exascale ecosystem—including software, applications, hardware, advanced system engineering, and early testbed platforms—to support the nation’s exascale computing imperative.|