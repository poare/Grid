/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./examples/Example_pvdagm_multigrid.cc

    Copyright (C) 2026

Author: Peter Boyle <pboyle@bnl.gov>

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    See the full license in the file "LICENSE" in the top level distribution
    directory
*************************************************************************************/
/*  END LEGAL */

//
// The canonical three-level mrhs PVdagM multigrid driver, on the library
// objects (Grid/algorithms/multigrid/PVdagMMultiGrid.h).
//
// Every parameter is in ONE serialisable struct, read from XML:
//
//   ./Example_pvdagm_multigrid --grid 48.48.48.96 --mpi ... \
//                              --pvdagm-params params.xml
//
// With no --pvdagm-params the built-in defaults run (hot-start gauge field
// unless Config is set in the file).  A missing file gets a template
// written next to it and the program exits: the template documents every
// parameter.  The effective parameters are always printed, so the log
// describes its own run.
//
// Compile-time: NBASIS defaults to 60, the production basis; a subspace file
// may hold more vectors, the load reads only the first NBASIS.  -DNBASIS=8
// cuts it down for laptop runs.
//
// Basis tests (Shamir):
//   --krein                 Krein Petrov-Galerkin coarsening on the same basis
//   --leftbasis [--pv-tol t] Galerkin on the left basis eta V (eta v = PV^{-1} G5R5 v),
//                           on {V[:n/2], eta V[:n/2]}, and on V[:n/2], same sources
// examples/Makefile.am builds the fp32-coarse and fp32-dense-inversion
// variants below as their own binaries.
//
#include <Grid/Grid.h>
#include <Grid/lattice/PaddedCell.h>
#include <Grid/stencil/GeneralLocalStencil.h>
#include <Grid/algorithms/iterative/PrecGeneralisedConjugateResidualNonHermitian.h>
#include <Grid/algorithms/multigrid/PVdagMMultiGrid.h>

using namespace std;
using namespace Grid;

#ifndef NBASIS
#define NBASIS 60
#endif

// Precision of the coarse + coarse-coarse sector is a compile-time
// instantiation: -DCOARSE_SINGLE builds the fp32 coarse space (the dense
// bottom's apply slab is fp32 either way; its inversion is a configure
// option).  Both levels carry the same site type iVector<CoarseScalar,NBASIS>.
#ifdef COARSE_SINGLE
typedef sTComplexF CoarseScalar_t;
#else
typedef sTComplexD CoarseScalar_t;
#endif

struct PVdagMDriverParams : Serializable {
  GRID_SERIALIZABLE_CLASS_MEMBERS(PVdagMDriverParams,
                                  int,         Ls,
                                  RealD,       Mass,
                                  RealD,       M5,
                                  RealD,       MobiusB,
                                  RealD,       MobiusC,
                                  std::string, Config,          // empty: hot start
                                  int,         Nrhs,
                                  int,         SolveSingleRHS,  // also run Nrhs=1 through the same objects
                                  PVdagMMultiGridParams, MultiGrid);
  PVdagMDriverParams()
    : Ls(24), Mass(0.00078), M5(1.8), MobiusB(1.5), MobiusC(0.5),
      Config(""), Nrhs(12), SolveSingleRHS(1) {};
};

// Nulliness of the raw basis as right vectors of A = PV^dag M, and of its images
// w = G5R5 M v (= eta A v, Shamir) as left vectors.  For unit v and unit w:
//   rq_R = <v|A|v>, nul_R = |A v|,   rq_L = <w|A|w>, nul_L = |A^dag w| .
template<class AOp,class BOp,class Field>
void KreinBasisNulliness(AOp &A, BOp &B, std::vector<Field> &basis)
{
  GridBase *g = basis[0].Grid();
  Field v(g), w(g), t(g);
  RealD sR=0.0, sL=0.0, snR=0.0, snL=0.0;
  int n = basis.size();
  for(int k=0;k<n;k++){
    v = basis[k] * (1.0/std::sqrt(norm2(basis[k])));
    A.Op(v,t);
    ComplexD rqR = innerProduct(v,t);  RealD nulR = std::sqrt(norm2(t));
    B.EtaA(v,w);
    w = w * (1.0/std::sqrt(norm2(w)));
    A.Op(w,t);
    ComplexD rqL = innerProduct(w,t);
    A.AdjOp(w,t);                      RealD nulL = std::sqrt(norm2(t));
    std::cout << GridLogMessage << "KREIN BASIS " << k << " rq_R " << rqR << " nul_R " << nulR
              << "  rq_L " << rqL << " nul_L " << nulL << std::endl;
    sR += abs(rqR); sL += abs(rqL); snR += nulR; snL += nulL;
  }
  std::cout << GridLogMessage << "KREIN BASIS mean |rq_R| " << sR/n << " nul_R " << snR/n
            << "  |rq_L| " << sL/n << " nul_L " << snL/n << std::endl;
}

// Nulliness of a basis for A = PV^dag M as right and as left vectors.  For unit u:
//   rq = <u|A|u>,  nul_R = |A u|,  nul_L = |A^dag u| .
template<class AOp,class Field>
void BasisNulliness(AOp &A, std::vector<Field> &basis, const std::string &label)
{
  GridBase *g = basis[0].Grid();
  Field u(g), t(g);
  RealD sq=0.0, snR=0.0, snL=0.0;
  int n = basis.size();
  for(int k=0;k<n;k++){
    u = basis[k] * (1.0/std::sqrt(norm2(basis[k])));
    A.Op(u,t);    ComplexD rq = innerProduct(u,t);  RealD nulR = std::sqrt(norm2(t));
    A.AdjOp(u,t); RealD nulL = std::sqrt(norm2(t));
    std::cout << GridLogMessage << "BASIS " << label << " " << k << " rq " << rq
              << " nul_R " << nulR << " nul_L " << nulL << std::endl;
    sq += abs(rq); snR += nulR; snL += nulL;
  }
  std::cout << GridLogMessage << "BASIS " << label << " mean |rq| " << sq/n
            << " nul_R " << snR/n << " nul_L " << snL/n << std::endl;
}

int main (int argc, char ** argv)
{
  Grid_init(&argc,&argv);

  PVdagMDriverParams P;
  {
    std::string pfile("");
    if( GridCmdOptionExists(argv,argv+argc,"--pvdagm-params") )
      pfile = GridCmdOptionPayload(argv,argv+argc,"--pvdagm-params");
    if ( pfile.length() ) {
      bool good; { std::ifstream f(pfile); good = f.good(); }
      if ( !good ) {
        if ( GlobalSharedMemory::WorldRank == 0 ) {
          XmlWriter WR(pfile+".templ");
          write(WR, "PVdagMDriver", P);
          std::cout << GridLogMessage << pfile << " does not exist; template written to "
                    << pfile << ".templ" << std::endl;
        }
        Grid_finalize(); return 0;
      }
      XmlReader RD(pfile);
      read(RD, "PVdagMDriver", P);
    }
    CheckValidity(P.MultiGrid);
    std::cout << GridLogMessage << "PVdagMDriver parameters ("
              << (pfile.length() ? pfile : std::string("defaults")) << "):" << std::endl;
    std::cout << P << std::endl;
  }

  // --krein: after the Galerkin solve(s), the Krein Petrov-Galerkin solve(s)
  // (left space W = G5R5 M P, coarse operator P^dag B P) on the SAME basis
  // and the SAME sources.  Shamir only (MobiusB 1, MobiusC 0).
  bool krein = GridCmdOptionExists(argv,argv+argc,"--krein");
  if ( krein ) {
    GRID_ASSERT( P.MultiGrid.Setup.FinePrecision == MGPrecision::fp64 );  // hook is on the fp64 V-cycle only
    for(int d=0;d<4;d++) GRID_ASSERT( P.MultiGrid.Setup.Block1[d] >= 3 ); // B reaches 3 fine hops
    if ( P.MobiusC != 0.0 ) std::cout << GridLogMessage << "WARNING: --krein with MobiusC != 0: no eta exists" << std::endl;
  }

  // --leftbasis: after the Galerkin solve(s) on the right basis V, Galerkin solves on
  //   the left basis eta V, the paired basis {V[:n/2], eta V[:n/2]}, and V[:n/2] alone,
  //   all on the SAME sources.  eta v = G5R5 PV^{-dag} v = PV^{-1} G5R5 v (Shamir:
  //   G5R5 PV G5R5 = PV^dag), one red-black PV solve per vector, tolerance --pv-tol.
  bool leftbasis = GridCmdOptionExists(argv,argv+argc,"--leftbasis");
  RealD pvtol = 1e-6;
  if ( GridCmdOptionExists(argv,argv+argc,"--pv-tol") ) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--pv-tol");
    GridCmdOptionFloat(arg,pvtol);
  }
  if ( leftbasis ) {
    GRID_ASSERT( !krein );
    GRID_ASSERT( P.MobiusB == 1.0 && P.MobiusC == 0.0 );   // eta = PV^{-1} G5R5 needs Shamir
    static_assert( NBASIS % 2 == 0, "--leftbasis splits the basis in half" );
  }

  Coordinate latt = GridDefaultLatt();
  Coordinate mpi  = GridDefaultMpi();
  Coordinate fsimd= GridDefaultSimd(Nd,vComplex::Nsimd());

  GridCartesian         * UGrid   = SpaceTimeGrid::makeFourDimGrid(latt,fsimd,mpi);
  GridRedBlackCartesian * UrbGrid = SpaceTimeGrid::makeFourDimRedBlackGrid(UGrid);
  GridCartesian         * FGrid   = SpaceTimeGrid::makeFiveDimGrid(P.Ls,UGrid);
  GridRedBlackCartesian * FrbGrid = SpaceTimeGrid::makeFiveDimRedBlackGrid(P.Ls,UGrid);

  GridParallelRNG RNG4(UGrid); RNG4.SeedFixedIntegers({1,2,3,4});
  GridParallelRNG RNG5(FGrid); RNG5.SeedFixedIntegers({5,6,7,8});

  LatticeGaugeField Umu(UGrid);
  if ( P.Config.length() ) {
    std::cout << GridLogMessage << "Reading gauge field " << P.Config << std::endl;
    FieldMetaData header;
    NerscIO::readConfiguration(Umu,header,P.Config);
  } else {
    std::cout << GridLogMessage << "Hot start gauge field" << std::endl;
    SU<Nc>::HotConfiguration(RNG4,Umu);
  }

  MobiusFermionD Ddwf(Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,P.Mass,P.M5,P.MobiusB,P.MobiusC);
  MobiusFermionD Dpv (Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,1.0,   P.M5,P.MobiusB,P.MobiusC);

  typedef PVdagMLinearOperator<MobiusFermionD,LatticeFermionD> PVdagM_t;
  PVdagM_t PVdagM(Ddwf,Dpv);
  typedef KreinPVdagMLinearOperator<MobiusFermionD,LatticeFermionD> KreinOp_t;
  KreinOp_t KreinOp(Ddwf,Dpv);

  //////////////////////////////////////////////////////////////////////
  // Grids -> coarsening -> dense bottom.  Scope order is lifetime order.
  //
  // The fine operator applied during setup is always fp64, on the fp64
  // basis.  Everything the coarsening produces -- the Galerkin matrix
  // elements and the transfer operator's store -- takes the coarse precision
  // (CoarseScalar_t, a compile-time choice).
  //
  // There is exactly ONE fine transfer operator.  Its STORE follows the
  // coarse sector, since the coarse space is what it feeds, while its import
  // and export accept either fine precision: they are already a layout
  // transformation, and a scalar conversion inside one is free.  So the fp64
  // setup and an fp32 V-cycle share the same object and the same basis store.
  // FinePrecision selects only the fine operator and smoother; the outer
  // Krylov and its true-residual check stay fp64 throughout.
  //////////////////////////////////////////////////////////////////////
  typedef PVdagMMultiGridCoarsening<vSpinColourVector,CoarseScalar_t,NBASIS> Coarsening_t;
  std::cout << GridLogMessage << "Coarse sector precision (compiled): "
            << (sizeof(typename GridTypeMapper<CoarseScalar_t>::scalar_type)==sizeof(ComplexF) ? "fp32" : "fp64")
            << ", nbasis " << NBASIS << std::endl;

  MGCoarseGrids CGrids(FGrid, P.MultiGrid.Setup);
  MGFineGridsF  FGridsF(FGrid);

  LatticeGaugeFieldF UmuF(FGridsF.UGridF);
  precisionChange(UmuF,Umu);
  MobiusFermionF DdwfF(UmuF,*FGridsF.FGridF,*FGridsF.FrbGridF,*FGridsF.UGridF,*FGridsF.UrbGridF,P.Mass,P.M5,P.MobiusB,P.MobiusC);
  MobiusFermionF DpvF (UmuF,*FGridsF.FGridF,*FGridsF.FrbGridF,*FGridsF.UGridF,*FGridsF.UrbGridF,1.0,   P.M5,P.MobiusB,P.MobiusC);

  Coarsening_t  Coarsening(CGrids, FGridsF, P.MultiGrid.Setup);

  GridStopWatch setupTimer; setupTimer.Start();
  Coarsening.GetSubspace(RNG5, PVdagM);
  setupTimer.Stop();
  std::cout << GridLogMessage << "SETUP right basis: " << NBASIS << " vectors in "
            << setupTimer.Elapsed() << ", per vector "
            << setupTimer.useconds()/1.0e6/NBASIS << " s" << std::endl;
  if ( krein ) KreinBasisNulliness(PVdagM, KreinOp, Coarsening.rawNull);
  if ( leftbasis ) BasisNulliness(PVdagM, Coarsening.rawNull, "right");
  Coarsening.Coarsen(PVdagM, krein || leftbasis);   // keep the basis for the later coarsenings
  Coarsening.BuildDenseBottom();
  Coarsening.CertifyCoarsening(PVdagM);

  //////////////////////////////////////////////////////////////////////
  // Solves: mrhs then (optionally) single RHS through the SAME objects.
  //////////////////////////////////////////////////////////////////////
  auto Sources = [&](int nr)
  {
    std::vector<LatticeFermionD> src(nr,FGrid);
    for(int r=0;r<nr;r++) gaussian(RNG5,src[r]);
    return src;
  };
  // src by value: the Krein solve reuses the Galerkin solve's sources
  auto RunSolve = [&](auto &C, std::vector<LatticeFermionD> src, KreinOp_t *K)
  {
    typedef std::remove_reference_t<decltype(C)> C_t;
    int nr = src.size();
    PVdagMMultiGridSolver<MobiusFermionD,MobiusFermionF,C_t> Solver(Ddwf,Dpv,DdwfF,DpvF,C,P.MultiGrid,nr);
    if ( K ) Solver.ThreeLevelPrecon.PreRestrict = [K](std::vector<LatticeFermionD> &res){
      LatticeFermionD t(res[0].Grid());
      for(auto &x : res){ K->Restrict(x,t); x = t; }
    };
    std::vector<LatticeFermionD> sol(nr,FGrid);
    for(int r=0;r<nr;r++) sol[r]=Zero();
    Solver.Solve(src,sol);
  };

  std::vector<LatticeFermionD> srcN = Sources(P.Nrhs);
  RunSolve(Coarsening, srcN, nullptr);
  std::vector<LatticeFermionD> src1;
  if ( P.SolveSingleRHS && P.Nrhs != 1 ) { src1 = Sources(1); RunSolve(Coarsening, src1, nullptr); }

  if ( krein ) {
    std::cout << GridLogMessage << "=============== Krein Petrov-Galerkin coarsening ===============" << std::endl;
    Coarsening_t CoarseningK(CGrids, FGridsF, P.MultiGrid.Setup, 3);
    CoarseningK.rawNull = std::move(Coarsening.rawNull);
    Coarsening.DiscardBasis();
    CoarseningK.Coarsen(KreinOp);
    CoarseningK.BuildDenseBottom();
    CoarseningK.CertifyCoarsening(KreinOp);
    RunSolve(CoarseningK, srcN, &KreinOp);
    if ( P.SolveSingleRHS && P.Nrhs != 1 ) RunSolve(CoarseningK, src1, &KreinOp);
  }

  if ( leftbasis ) {
    std::vector<LatticeFermionD> right = std::move(Coarsening.rawNull);
    Coarsening.DiscardBasis();
    const int h = NBASIS/2;

    // Left basis: eta v_k = PV^{-1} G5R5 v_k
    ConjugateGradient<LatticeFermionD> PVCG(pvtol,10000);
    SchurRedBlackDiagTwoSolve<LatticeFermionD> PVSchur(PVCG);
    PauliVillarsSolverRBprec<LatticeFermionD,SchurRedBlackDiagTwoSolve<LatticeFermionD>> PVinv(PVSchur);
    std::vector<LatticeFermionD> left(NBASIS,FGrid);
    LatticeFermionD gv(FGrid);
    RealD tsum = 0.0;
    for(int k=0;k<NBASIS;k++){
      G5R5(gv,right[k]);
      left[k] = Zero();
      GridStopWatch w; w.Start();
      PVinv(Dpv,gv,left[k]);
      w.Stop();
      tsum += w.useconds()/1.0e6;
      std::cout << GridLogMessage << "PV MAP " << k << " time " << w.useconds()/1.0e6
                << " s  CG iterations " << PVCG.IterationsToComplete << "  tol " << pvtol << std::endl;
    }
    std::cout << GridLogMessage << "PV MAP total " << tsum << " s, per vector " << tsum/NBASIS << " s" << std::endl;
    BasisNulliness(PVdagM, left, "left");

    auto RunBasis = [&](auto &C, std::vector<LatticeFermionD> basis, const std::string &label)
    {
      std::cout << GridLogMessage << "=============== Galerkin on the " << label
                << " basis (" << basis.size() << " vectors) ===============" << std::endl;
      // Galerkin depends only on span(basis); the coarsening's Gram guard expects it
      // globally orthonormal, as CreateSubspaceGCR leaves the right basis.  eta is not
      // unitary, so eta V and the paired set are not: orthonormalise as GlobalOrthonormalise.
      for(auto &x : basis) x = x * (1.0/std::sqrt(norm2(x)));
      for(int i=0;i<(int)basis.size();i++){
        basisOrthogonalize(basis,basis[i],i);
        basis[i] = basis[i] * (1.0/std::sqrt(norm2(basis[i])));
      }
      C.rawNull = std::move(basis);
      C.Coarsen(PVdagM);
      C.BuildDenseBottom();
      C.CertifyCoarsening(PVdagM);
      RunSolve(C, srcN, nullptr);
      if ( P.SolveSingleRHS && P.Nrhs != 1 ) RunSolve(C, src1, nullptr);
    };
    { Coarsening_t C(CGrids, FGridsF, P.MultiGrid.Setup); RunBasis(C, left, "left eta V"); }
    {
      std::vector<LatticeFermionD> mix(right.begin(), right.begin()+h);
      mix.insert(mix.end(), left.begin(), left.begin()+h);
      Coarsening_t C(CGrids, FGridsF, P.MultiGrid.Setup); RunBasis(C, mix, "paired V[:n/2] + eta V[:n/2]");
    }
    {
      typedef PVdagMMultiGridCoarsening<vSpinColourVector,CoarseScalar_t,NBASIS/2> CoarseningHalf_t;
      CoarseningHalf_t C(CGrids, FGridsF, P.MultiGrid.Setup);
      RunBasis(C, std::vector<LatticeFermionD>(right.begin(), right.begin()+h), "right V[:n/2]");
    }
  }

  Grid_finalize();
}
