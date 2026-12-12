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
//   --nosolvebasis          Galerkin on the no-solve left basis G5R5 M V (= eta A V), same sources
//   --etapg [--pg-tol t]    Petrov-Galerkin on V with restriction (eta P)^dag: coarse operator
//                           P^dag G5R5 M P, residual restricted as P^dag eta r (one PV solve, tol t)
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

// --wdiag: global (unblocked) diagnostics of a basis X for A = PV^dag M, to test why a
// left-only basis can fail as a Galerkin basis although it is left-null (6158601).
// With G = X^dag X = L L^dag, H = X^dag A X and N = (AX)^dag (AX), in the orthonormal
// coordinates Hh = L^{-1} H L^{-dag}, Nh = L^{-1} N L^{-dag}:
//   WDIAG <label> RITZ       eigenvalues of Hh (global Galerkin operator), 10 smallest |lambda|
//   WDIAG <label> FOV        extremes of the Hermitian part of Hh: min < 0 means the
//                            global Galerkin operator's field of values contains 0
//   WDIAG <label> SVGAL      smallest singular values of Hh
//   WDIAG <label> SPANNUL    smallest singular values of A on span X, sqrt(eig Nh):
//                            how right-null the span is (min_x |Ax|/|x|)
// Hh is the global analogue of the blocked coarse operator, not the operator the solve uses.
template<class AOp,class Field>
void WBasisDiagnostic(AOp &A, std::vector<Field> &X, const std::string &label, Eigen::MatrixXcd &Linv)
{
  typedef Eigen::MatrixXcd CMat;
  int n = X.size();
  GridBase *g = X[0].Grid();
  std::vector<Field> AX(n, g);
  for(int k=0;k<n;k++) A.Op(X[k],AX[k]);
  CMat G(n,n), H(n,n), N(n,n);
  for(int i=0;i<n;i++) for(int j=0;j<n;j++){
    G(i,j) = toStdCmplx(innerProduct(X[i],X[j]));
    H(i,j) = toStdCmplx(innerProduct(X[i],AX[j]));
    N(i,j) = toStdCmplx(innerProduct(AX[i],AX[j]));
  }
  AX.clear();
  Eigen::LLT<CMat> llt(G);
  Linv = llt.matrixL().solve(CMat::Identity(n,n));
  CMat Hh = Linv * H * Linv.adjoint();
  CMat Nh = Linv * N * Linv.adjoint();

  auto PrintSorted = [&](const std::string &what, std::vector<std::complex<double>> v, int nmax){
    std::sort(v.begin(), v.end(), [](auto a, auto b){ return std::abs(a) < std::abs(b); });
    std::cout << GridLogMessage << "WDIAG " << label << " " << what;
    for(int i=0;i<std::min(nmax,(int)v.size());i++) std::cout << " " << v[i];
    std::cout << std::endl;
  };

  Eigen::ComplexEigenSolver<CMat> es(Hh);
  std::vector<std::complex<double>> ritz(n);
  int nneg = 0; RealD minre = 1e300;
  for(int i=0;i<n;i++){ ritz[i] = es.eigenvalues()(i); if ( ritz[i].real() < 0 ) nneg++; minre = std::min(minre, ritz[i].real()); }
  PrintSorted("RITZ", ritz, 10);
  std::cout << GridLogMessage << "WDIAG " << label << " RITZ min Re " << minre << "  #Re<0 " << nneg << std::endl;

  Eigen::SelfAdjointEigenSolver<CMat> fov(0.5*(Hh + Hh.adjoint()));
  std::cout << GridLogMessage << "WDIAG " << label << " FOV Re in [" << fov.eigenvalues()(0) << ", "
            << fov.eigenvalues()(n-1) << "]" << std::endl;

  Eigen::JacobiSVD<CMat> svd(Hh);
  std::cout << GridLogMessage << "WDIAG " << label << " SVGAL";
  for(int i=n-1;i>=std::max(0,n-6);i--) std::cout << " " << svd.singularValues()(i);
  std::cout << std::endl;

  Eigen::SelfAdjointEigenSolver<CMat> ns(Nh);
  std::cout << GridLogMessage << "WDIAG " << label << " SPANNUL";
  for(int i=0;i<std::min(6,n);i++) std::cout << " " << std::sqrt(std::max(0.0,ns.eigenvalues()(i)));
  std::cout << std::endl;
}

// --wdiag cross terms between the right basis V and a left basis X:
//   WDIAG ANGLES   cosines of the principal angles between span V and span X (all of them)
//   WDIAG PG       eigenvalues of the global Petrov-Galerkin pencil (X^dag V)^{-1} X^dag A V,
//                  10 smallest |lambda|, and min Re.  Shamir with X = eta V: X^dag A V =
//                  V^dag G5R5 M V and X^dag V = V^dag eta V are both Hermitian.
template<class AOp,class Field>
void WCrossDiagnostic(AOp &A, std::vector<Field> &V, std::vector<Field> &X,
                      const Eigen::MatrixXcd &LinvV, const Eigen::MatrixXcd &LinvX)
{
  typedef Eigen::MatrixXcd CMat;
  int nv = V.size(), nx = X.size();
  GridBase *g = V[0].Grid();
  CMat C(nx,nv), K(nx,nv);
  Field t(g);
  for(int j=0;j<nv;j++){
    A.Op(V[j],t);
    for(int i=0;i<nx;i++){
      C(i,j) = toStdCmplx(innerProduct(X[i],V[j]));
      K(i,j) = toStdCmplx(innerProduct(X[i],t));
    }
  }
  CMat Ch = LinvX * C * LinvV.adjoint();
  Eigen::JacobiSVD<CMat> svd(Ch);
  std::cout << GridLogMessage << "WDIAG ANGLES cos";
  for(int i=0;i<svd.singularValues().size();i++) std::cout << " " << svd.singularValues()(i);
  std::cout << std::endl;
  if ( nx == nv ) {
    CMat Mpg = C.partialPivLu().solve(K);
    Eigen::ComplexEigenSolver<CMat> es(Mpg);
    std::vector<std::complex<double>> ev(nv);
    RealD minre = 1e300;
    for(int i=0;i<nv;i++){ ev[i] = es.eigenvalues()(i); minre = std::min(minre, ev[i].real()); }
    std::sort(ev.begin(), ev.end(), [](auto a, auto b){ return std::abs(a) < std::abs(b); });
    std::cout << GridLogMessage << "WDIAG PG";
    for(int i=0;i<std::min(10,nv);i++) std::cout << " " << ev[i];
    std::cout << "  min Re " << minre << "  cond(X^dag V) "
              << Eigen::JacobiSVD<CMat>(C).singularValues()(0)/Eigen::JacobiSVD<CMat>(C).singularValues()(nv-1) << std::endl;
  }
}

// Petrov-Galerkin with prolongator P and restriction W^dag = (eta P)^dag, Shamir.
// eta = G5R5 PV^{-dag} = PV^{-1} G5R5 is Hermitian, so W^dag = P^dag eta and
//   W^dag A P = P^dag eta PV^dag M P = P^dag G5R5 M P :
// the coarse operator is the Galerkin coarsening of the Hermitian G5R5 M (Op below, no
// solve), and the residual is restricted as P^dag (eta r) (Restrict, one red-black PV
// solve to tolerance tol per residual).  Restrict runs inside the V-cycle, so the PV
// solve follows the preconditioner's halo policy.
template<class Matrix,class Field>
class EtaPGOperator : public LinearOperatorBase<Field> {
  Matrix &_Mat;
  Matrix &_PV;
  ConjugateGradient<Field>                PVCG;
  SchurRedBlackDiagTwoSolve<Field>        PVSchur;
  PauliVillarsSolverRBprec<Field,SchurRedBlackDiagTwoSolve<Field>> PVinv;
public:
  RealD    TimeRestrict = 0.0;   // s, summed over calls
  uint64_t Restricts    = 0;
  uint64_t CGIterations = 0;
  EtaPGOperator(Matrix &Mat,Matrix &PV,RealD tol)
    : _Mat(Mat),_PV(PV),PVCG(tol,10000),PVSchur(PVCG),PVinv(PVSchur) {};
  void ResetCounters(void) { TimeRestrict=0.0; Restricts=0; CGIterations=0; }
  void SloppyComms(int sloppy)
  {
    _Mat.SloppyComms(sloppy);
    _PV.SloppyComms(sloppy);
  }
  void OpDiag (const Field &in, Field &out)                 { GRID_ASSERT(0); }
  void OpDir  (const Field &in, Field &out,int dir,int disp) { GRID_ASSERT(0); }
  void OpDirAll  (const Field &in, std::vector<Field> &out)  { GRID_ASSERT(0); };
  // out = eta in = PV^{-1} G5R5 in
  void Restrict(const Field &in, Field &out)
  {
    Field g(in.Grid());
    G5R5(g,in);
    out = Zero();
    GridStopWatch w; w.Start();
    PVinv(_PV,g,out);
    w.Stop();
    TimeRestrict += w.useconds()/1.0e6;
    Restricts++;
    CGIterations += PVCG.IterationsToComplete;
  }
  // out = G5R5 M in
  void Op     (const Field &in, Field &out)
  {
    Field tmp(in.Grid());
    _Mat.M(in,tmp);
    G5R5(out,tmp);
  }
  void AdjOp  (const Field &in, Field &out) { Op(in,out); }   // Hermitian
  void HermOpAndNorm(const Field &in, Field &out,RealD &n1,RealD &n2)
  {
    Op(in,out);
    ComplexD d=innerProduct(in,out);
    n1=real(d);
    n2=norm2(out);
  }
  void HermOp(const Field &in, Field &out) { Op(in,out); }
};

// D_- = 1 - c D_W of a Cayley operator, as a linear operator for a CGNE solve.  Mobius is
// D = D_+ - D_- K with D_+ = 1 + b D_W and K the s-hopping (CayleyFermion5D::M), so
// D = D_- D_S with D_S = D_-^{-1} D_+ - K, and G5R5 D_S G5R5 = D_S^dag.  Hence
// D^dag = J D J^{-1} with J = G5R5 D_-^{-1} (Hermitian, indefinite; Shamir: J = G5R5).
// D_- does not depend on the mass, so M and PV share J, and u = PV^{-1} J v gives
// A^dag u = M^dag J v = J M v: u is left-null wherever v is right-null, for Mobius too.
template<class Matrix,class Field>
class DminusLinearOperator : public LinearOperatorBase<Field> {
  Matrix &_Mat;
public:
  DminusLinearOperator(Matrix &Mat) : _Mat(Mat) {};
  void OpDiag (const Field &in, Field &out) { GRID_ASSERT(0); }
  void OpDir  (const Field &in, Field &out,int dir,int disp) { GRID_ASSERT(0); }
  void OpDirAll  (const Field &in, std::vector<Field> &out) { GRID_ASSERT(0); };
  void Op     (const Field &in, Field &out) { _Mat.Dminus(in,out); }
  void AdjOp  (const Field &in, Field &out) { _Mat.DminusDag(in,out); }
  void HermOpAndNorm(const Field &in, Field &out,RealD &n1,RealD &n2)
  { HermOp(in,out); ComplexD d=innerProduct(in,out); n1=real(d); n2=norm2(out); }
  void HermOp(const Field &in, Field &out) { Field tmp(in.Grid()); Op(in,tmp); AdjOp(tmp,out); }
};

// A^dag presented as Op, so CreateSubspaceGCR (which inverts Op on noise) generates
// near-null vectors of A^dag: the left basis W, generated directly rather than mapped.
template<class Field>
class AdjointLinearOperator : public LinearOperatorBase<Field> {
  LinearOperatorBase<Field> &_A;
public:
  AdjointLinearOperator(LinearOperatorBase<Field> &A) : _A(A) {};
  void OpDiag (const Field &in, Field &out) { GRID_ASSERT(0); }
  void OpDir  (const Field &in, Field &out,int dir,int disp) { GRID_ASSERT(0); }
  void OpDirAll  (const Field &in, std::vector<Field> &out) { GRID_ASSERT(0); };
  void Op     (const Field &in, Field &out) { _A.AdjOp(in,out); }
  void AdjOp  (const Field &in, Field &out) { _A.Op(in,out); }
  void HermOpAndNorm(const Field &in, Field &out,RealD &n1,RealD &n2)
  { HermOp(in,out); ComplexD d=innerProduct(in,out); n1=real(d); n2=norm2(out); }
  void HermOp(const Field &in, Field &out) { Field tmp(in.Grid()); Op(in,tmp); AdjOp(tmp,out); }
};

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
  //   all on the SAME sources.  eta v = PV^{-1} G5R5 v, one red-black PV solve per vector,
  //   tolerance --pv-tol.  Shamir: G5R5 PV G5R5 = PV^dag, so eta = G5R5 PV^{-dag} and eta V
  //   is exactly left-null where V is right-null.  Mobius: M is not G5R5-Hermitian, so eta V
  //   is only approximately left-null; the BASIS left nul_L lines measure how far.
  //   --mobius-map: eta v = PV^{-1} G5R5 D_-^{-1} v instead (DminusLinearOperator above),
  //   exact for Mobius.  D_-^{-1} by CG on D_-^dag D_- to --pv-tol; DMINUS lines log its
  //   iterations, which measure how well conditioned 1 - c D_W is on this config.
  bool leftbasis = GridCmdOptionExists(argv,argv+argc,"--leftbasis");
  bool mobiusmap = GridCmdOptionExists(argv,argv+argc,"--mobius-map");
  if ( mobiusmap ) GRID_ASSERT( leftbasis );
  //   --left-subspace <file>: instead of a map, the left basis W is NBASIS near-null
  //   vectors of A^dag from CreateSubspaceGCR (AdjointLinearOperator above), generated
  //   once and saved to <file>, loaded on later runs.  Solves on W, {V[:n/2], W[:n/2]},
  //   V[:n/2] as for the mapped basis.
  std::string leftsub;
  if ( GridCmdOptionExists(argv,argv+argc,"--left-subspace") )
    leftsub = GridCmdOptionPayload(argv,argv+argc,"--left-subspace");
  if ( leftsub.length() ) GRID_ASSERT( leftbasis && !mobiusmap );
  RealD pvtol = 1e-6;
  if ( GridCmdOptionExists(argv,argv+argc,"--pv-tol") ) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--pv-tol");
    GridCmdOptionFloat(arg,pvtol);
  }
  // --nosolvebasis: after the Galerkin solve(s) on V, Galerkin solve(s) on the no-solve
  //   left images G5R5 M V (one M matvec per vector), the same sources.
  bool nosolvebasis = GridCmdOptionExists(argv,argv+argc,"--nosolvebasis");
  if ( nosolvebasis ) GRID_ASSERT( !krein && !leftbasis && P.MobiusB == 1.0 && P.MobiusC == 0.0 );
  // --etapg: after the Galerkin solve(s) on V, the eta Petrov-Galerkin solve(s) on the same
  //   basis and sources (EtaPGOperator above).  PV solve tolerance --pg-tol.
  bool etapg = GridCmdOptionExists(argv,argv+argc,"--etapg");
  RealD pgtol = 1e-3;
  if ( GridCmdOptionExists(argv,argv+argc,"--pg-tol") ) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--pg-tol");
    GridCmdOptionFloat(arg,pgtol);
  }
  if ( etapg ) {
    GRID_ASSERT( !krein && !leftbasis && P.MobiusB == 1.0 && P.MobiusC == 0.0 );
    GRID_ASSERT( P.MultiGrid.Setup.FinePrecision == MGPrecision::fp64 );  // hook is on the fp64 V-cycle only
  }
  // --paired-only (with --leftbasis): map only V[:n/2] and run only the paired basis
  //   {V[:n/2], eta V[:n/2]}.  For the n_b scan (run_pvdagm_mg_nbscan_frontier.job): this
  //   build's first solve is right V[:n], and right V[:n/2] is the NBASIS/2 build's.
  bool pairedonly = GridCmdOptionExists(argv,argv+argc,"--paired-only");
  if ( pairedonly ) GRID_ASSERT( leftbasis );
  // --wdiag (with --leftbasis): WDIAG lines (WBasisDiagnostic, WCrossDiagnostic above) for
  //   V, the left basis, and the pair, before the left-basis solves.  Holds NBASIS extra
  //   fine fields while it runs: meant for 16^3, not for a 48^3 GCD.
  //   --wdiag-only: stop after the WDIAG lines (no left-basis solves).
  bool wdiag     = GridCmdOptionExists(argv,argv+argc,"--wdiag");
  bool wdiagonly = GridCmdOptionExists(argv,argv+argc,"--wdiag-only");
  if ( wdiagonly ) wdiag = true;
  if ( wdiag ) GRID_ASSERT( leftbasis && !pairedonly );
  if ( leftbasis ) {
    GRID_ASSERT( !krein );
    if ( P.MobiusC != 0.0 && !mobiusmap ) std::cout << GridLogMessage << "WARNING: --leftbasis with MobiusC != 0: eta V only approximately left-null (see --mobius-map)" << std::endl;
    GRID_ASSERT( NBASIS % 2 == 0 );            // splits the basis in half; odd scan builds run right only
#ifdef PVDAGM_NBSCAN
    GRID_ASSERT( pairedonly );                 // scan builds compile out the half-basis solve
#endif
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

  // Held by pointer so --leftbasis can free the whole right-basis hierarchy before it
  // builds the next one: two 60-vector hierarchies do not fit on a 48^3 GCD (6135568).
  auto CoarseningPtr = std::make_unique<Coarsening_t>(CGrids, FGridsF, P.MultiGrid.Setup);
  Coarsening_t &Coarsening = *CoarseningPtr;

  GridStopWatch setupTimer; setupTimer.Start();
  Coarsening.GetSubspace(RNG5, PVdagM);
  setupTimer.Stop();
  std::cout << GridLogMessage << "SETUP right basis: " << NBASIS << " vectors in "
            << setupTimer.Elapsed() << ", per vector "
            << setupTimer.useconds()/1.0e6/NBASIS << " s" << std::endl;
  if ( krein ) KreinBasisNulliness(PVdagM, KreinOp, Coarsening.rawNull);
  if ( leftbasis || nosolvebasis ) BasisNulliness(PVdagM, Coarsening.rawNull, "right");
  Coarsening.Coarsen(PVdagM, krein || leftbasis || nosolvebasis || etapg);   // keep the basis for the later coarsenings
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
  // src by value: the Petrov-Galerkin solves reuse the Galerkin solve's sources.
  // R, if set, is the fine map applied to each residual before P^dag (W^dag = P^dag R).
  typedef std::function<void(const LatticeFermionD &,LatticeFermionD &)> FineMap_t;
  auto RunSolve = [&](auto &C, std::vector<LatticeFermionD> src, FineMap_t R)
  {
    typedef std::remove_reference_t<decltype(C)> C_t;
    int nr = src.size();
    PVdagMMultiGridSolver<MobiusFermionD,MobiusFermionF,C_t> Solver(Ddwf,Dpv,DdwfF,DpvF,C,P.MultiGrid,nr);
    if ( R ) Solver.ThreeLevelPrecon.PreRestrict = [R](std::vector<LatticeFermionD> &res){
      LatticeFermionD t(res[0].Grid());
      for(auto &x : res){ R(x,t); x = t; }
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
    FineMap_t KR = [&](const LatticeFermionD &a, LatticeFermionD &b){ KreinOp.Restrict(a,b); };
    RunSolve(CoarseningK, srcN, KR);
    if ( P.SolveSingleRHS && P.Nrhs != 1 ) RunSolve(CoarseningK, src1, KR);
  }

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

  if ( etapg ) {
    std::cout << GridLogMessage << "=============== eta Petrov-Galerkin coarsening, PV tol " << pgtol
              << " ===============" << std::endl;
    EtaPGOperator<MobiusFermionD,LatticeFermionD> EtaOp(Ddwf,Dpv,pgtol);
    Coarsening_t CoarseningE(CGrids, FGridsF, P.MultiGrid.Setup);
    CoarseningE.rawNull = Coarsening.rawNull;          // copy: --nosolvebasis may still need it
    CoarseningE.Coarsen(EtaOp);
    CoarseningE.BuildDenseBottom();
    CoarseningE.CertifyCoarsening(EtaOp);
    FineMap_t ER = [&](const LatticeFermionD &a, LatticeFermionD &b){ EtaOp.Restrict(a,b); };
    auto Report = [&](const std::string &which){
      std::cout << GridLogMessage << "ETAPG RESTRICT " << which << ": " << EtaOp.Restricts << " PV solves, "
                << EtaOp.TimeRestrict << " s, mean CG iterations "
                << (EtaOp.Restricts ? (RealD)EtaOp.CGIterations/EtaOp.Restricts : 0.0) << std::endl;
      EtaOp.ResetCounters();
    };
    RunSolve(CoarseningE, srcN, ER); Report("Nrhs " + std::to_string(P.Nrhs));
    if ( P.SolveSingleRHS && P.Nrhs != 1 ) { RunSolve(CoarseningE, src1, ER); Report("Nrhs 1"); }
  }

  if ( nosolvebasis ) {
    std::vector<LatticeFermionD> ns(NBASIS,FGrid);
    for(int k=0;k<NBASIS;k++) KreinOp.EtaA(Coarsening.rawNull[k],ns[k]);   // G5R5 M v_k
    Coarsening.DiscardBasis();
    BasisNulliness(PVdagM, ns, "nosolve");
    Coarsening_t C(CGrids, FGridsF, P.MultiGrid.Setup); RunBasis(C, ns, "no-solve G5R5 M V");
  }

  if ( leftbasis ) {
    std::vector<LatticeFermionD> right = std::move(Coarsening.rawNull);
    CoarseningPtr.reset();                 // free the right-basis hierarchy; Coarsening is not used below
    const int h = NBASIS/2;

    std::vector<LatticeFermionD> left;
    std::string llab = "left eta V", plab = "paired V[:n/2] + eta V[:n/2]";
    if ( leftsub.length() ) {
      // Left basis W: generated on A^dag, or loaded from leftsub if it exists
      MGSetupParams SL = P.MultiGrid.Setup;  SL.SubspaceFile = leftsub;
      AdjointLinearOperator<LatticeFermionD> PVdagMAdj(PVdagM);
      GridStopWatch w; w.Start();
      { Coarsening_t CL(CGrids, FGridsF, SL);  CL.GetSubspace(RNG5, PVdagMAdj);  left = std::move(CL.rawNull); }
      w.Stop();
      std::cout << GridLogMessage << "LEFT GEN total " << w.useconds()/1.0e6 << " s, per vector "
                << w.useconds()/1.0e6/NBASIS << " s (includes load if the file existed)" << std::endl;
      if ( pairedonly ) left.resize(h, FGrid);
      llab = "left W";  plab = "paired V[:n/2] + W[:n/2]";
    } else {
      // Left basis: eta v_k = PV^{-1} G5R5 v_k
      ConjugateGradient<LatticeFermionD> PVCG(pvtol,10000);
      SchurRedBlackDiagTwoSolve<LatticeFermionD> PVSchur(PVCG);
      PauliVillarsSolverRBprec<LatticeFermionD,SchurRedBlackDiagTwoSolve<LatticeFermionD>> PVinv(PVSchur);
      const int nmap = pairedonly ? h : NBASIS;  // the paired basis needs only eta V[:n/2]
      left.resize(nmap, FGrid);
      LatticeFermionD gv(FGrid);
      RealD tsum = 0.0;
      DminusLinearOperator<MobiusFermionD,LatticeFermionD> DmOp(Dpv);   // D_- is mass-independent: Dpv's = Ddwf's
      ConjugateGradient<LatticeFermionD> DmCG(pvtol,10000);
      LatticeFermionD dv(FGrid), dsrc(FGrid);
      for(int k=0;k<nmap;k++){
        if ( mobiusmap ) {                       // dv = D_-^{-1} v = (D_-^dag D_-)^{-1} D_-^dag v
          GridStopWatch wd; wd.Start();
          DmOp.AdjOp(right[k],dsrc);  dv = Zero();
          DmCG(DmOp,dsrc,dv);
          wd.Stop();
          std::cout << GridLogMessage << "DMINUS MAP " << k << " time " << wd.useconds()/1.0e6
                    << " s  CG iterations " << DmCG.IterationsToComplete << std::endl;
          G5R5(gv,dv);
        } else G5R5(gv,right[k]);
        left[k] = Zero();
        GridStopWatch w; w.Start();
        PVinv(Dpv,gv,left[k]);
        w.Stop();
        tsum += w.useconds()/1.0e6;
        std::cout << GridLogMessage << "PV MAP " << k << " time " << w.useconds()/1.0e6
                  << " s  CG iterations " << PVCG.IterationsToComplete << "  tol " << pvtol << std::endl;
      }
      std::cout << GridLogMessage << "PV MAP total " << tsum << " s, per vector " << tsum/nmap << " s" << std::endl;
    }
    BasisNulliness(PVdagM, left, "left");
    if ( wdiag ) {
      Eigen::MatrixXcd LinvV, LinvX;
      WBasisDiagnostic(PVdagM, right, "right", LinvV);
      WBasisDiagnostic(PVdagM, left,  "left",  LinvX);
      WCrossDiagnostic(PVdagM, right, left, LinvV, LinvX);
      std::vector<LatticeFermionD> pr(right.begin(), right.begin()+h);
      pr.insert(pr.end(), left.begin(), left.begin()+h);
      Eigen::MatrixXcd LinvP;
      WBasisDiagnostic(PVdagM, pr, "paired", LinvP);
      pr.clear();
      if ( wdiagonly ) { Grid_finalize(); return 0; }
    }
    // Fewest fine vectors alive at once: build the paired set first, then hand each
    // basis to RunBasis by move (it takes its argument by value), so no basis is copied.
    std::vector<LatticeFermionD> mix(right.begin(), right.begin()+h);
    mix.insert(mix.end(), left.begin(), left.begin()+h);
    right.erase(right.begin()+h, right.end());   // only V[:n/2] is used from here on
    if ( !pairedonly ) { Coarsening_t C(CGrids, FGridsF, P.MultiGrid.Setup); RunBasis(C, std::move(left), llab); }
    else left.clear();                         // free before the paired hierarchy is built
    { Coarsening_t C(CGrids, FGridsF, P.MultiGrid.Setup); RunBasis(C, std::move(mix), plab); }
#ifndef PVDAGM_NBSCAN
    if ( !pairedonly ) {
      typedef PVdagMMultiGridCoarsening<vSpinColourVector,CoarseScalar_t,NBASIS/2> CoarseningHalf_t;
      CoarseningHalf_t C(CGrids, FGridsF, P.MultiGrid.Setup);
      RunBasis(C, std::move(right), "right V[:n/2]");
    }
#endif
  }

  Grid_finalize();
}
