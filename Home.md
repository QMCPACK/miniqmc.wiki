# Welcome to the miniQMC wiki!

# Introduction
This miniapp contains a simplified but computationally accurate implementation of the real space quantum Monte Carlo algorithms implemented in the full production [QMCPACK](https://github.com/QMCPACK/qmcpack) application. The miniapp is designed to enable tests of different programming methodologies, optimizations and algorithms.

## [How to build and run miniQMC](https://github.com/QMCPACK/miniqmc/wiki/How-to-build-and-run-miniQMC)
## [miniQMC computational overview](https://github.com/QMCPACK/miniqmc/wiki/miniqmc-computational-overview)

## Basic quantum Monte Carlo and miniQMC
The basic task of quantum Monte Carlo is to obtain the total energy 
of a quantum mechanical system composed of mobile electrons and immobile 
atoms.  The simulated system miniQMC is based on is bulk nickel oxide (NiO), in which 
nickel and oxygen atoms are arranged in a 3D checkerboard pattern (crystal). 
A fixed number of immobile atoms (e.g. 16 nickel and 16 oxygen) are set 
inside a box with periodic boundary conditions along with the physically 
relevant electrons--18 per nickel and 6 per oxygen. The remaining 10 and 2 electrons,
for nickel and oxygen respectively, are represented abstractly by effective force fields called 
"pseudopotentials".

Each electron in the system is represented explicitly as a point charge 
in 3-dimensional space.  If there are N electrons, we can list the 3D 
positions as ![f1].  The quantum mechanical wavefunction ![f2] describes the 
probability ![f3] of finding the electrons at any given set of positions:

![f4]

The QMC simulation process amounts to performing an integral over the 
electronic coordinates.  The total energy is just the sum of the local 
energy of each particular set of electronic coordinates weighted by its 
probability of occurrence:

![f5]

In Monte Carlo, a sequence of electron positions (![f6]) are sampled randomly with 
probability ![f3] and the integral is approximated statistically by the sum

![f7]

The computationally costly parts of the simulation are the generation of the 
sample positions ![f8] and the evaluation of the local energy ![f9].  

The sample positions are generated from each other in sequence in the following way:

![f10]

![f11]

Here, ![f12] is a list of 3N gaussian distributed random numbers, ![f13] is a uniformly 
distributed random number, and ![f14] is a ratio that depends on the value and the 
gradient of the wavefunction ![f15].  The repeated calculation of the wavefunction's value, gradient, laplacian as well as ratios of wavefunction values dominate the cost of QMC calculations. 

The analytic form of the wavefunction used in the miniapp is a product of a symmetric term (identical under exchange of like-spin electrons), known as the Jastrow factor, and an antisymmetric term (changes sign with exchange) called a Slater determinant:

<img src="https://latex.codecogs.com/svg.latex?\Large&space;\Psi(R)=e^{-J(R)}D^\uparrow(R^\uparrow)D^\downarrow(R^\downarrow)"/>

The Jastrow factor is split into one-, two-, and three-body terms

<img src="https://latex.codecogs.com/svg.latex?\Large&space;J(R)=J_1(R)+J_2(R)+J_3(R)"/>

The Slater determinant is actually a product of two determinants, one for up electrons and one for down electrons.  The determinants are composed of single particle orbitals <img src="https://latex.codecogs.com/svg.latex?\Large&space;\phi_i"/>, which are each (complex) scalar valued functions of three spatial variables:

<img src="https://latex.codecogs.com/svg.latex?\Large&space;D^\uparrow=det(\{\phi^\uparrow_i(r_{\uparrow{j}})\})"/>
<br>
<img src="https://latex.codecogs.com/svg.latex?\Large&space;D^\uparrow=det(\{\phi^\uparrow_i(r_{\uparrow{j}})\})"/>

The [miniQMC computational overview](https://github.com/QMCPACK/miniqmc/wiki/miniqmc-computational-overview) page describes the overall computational algorithm of QMC and provides a finer level of detail regarding the form of each wavefunction component. 

[f1]: http://chart.apis.google.com/chart?cht=tx&chl=R=[r_1,r_2,\ldots,r_N]
[f2]: http://chart.apis.google.com/chart?cht=tx&chl=\Psi
[f3]: http://chart.apis.google.com/chart?cht=tx&chl=P
[f4]: http://chart.apis.google.com/chart?cht=tx&chl=P(R)=|\Psi(R)|^2
[f5]: http://chart.apis.google.com/chart?cht=tx&chl=E_{tot}=\int~dR|\Psi(R)|^2E_{loc}(R)
[f6]: http://chart.apis.google.com/chart?cht=tx&chl=R_1,R_2,\ldots,R_M
[f7]: http://chart.apis.google.com/chart?cht=tx&chl=E_{tot}\approx\frac{1}{M}\sum_{m=1}^ME_{loc}(R_m)
[f8]: http://chart.apis.google.com/chart?cht=tx&chl=R_m
[f9]: http://chart.apis.google.com/chart?cht=tx&chl=E_{loc}(R_m)
[f10]: http://chart.apis.google.com/chart?cht=tx&chl=R_{tmp}=R_m%2B\tau\nabla\log\Psi(R_m)%2B\sqrt{\tau}\eta
[f11]: http://chart.apis.google.com/chart?cht=tx&chl=R_{m%2B1}=R_{tmp}\quad~if\quad~A(R_{tmp},R_m)>u,\quad~R_{m%2B1}=R_m\quad~otherwise
[f12]: http://chart.apis.google.com/chart?cht=tx&chl=\eta
[f13]: http://chart.apis.google.com/chart?cht=tx&chl=u
[f14]: http://chart.apis.google.com/chart?cht=tx&chl=A(R',R)
[f15]: http://chart.apis.google.com/chart?cht=tx&chl=A(R',R)=f(\Psi(R'),\Psi(R),\nabla\Psi(R'),\nabla\Psi(R))