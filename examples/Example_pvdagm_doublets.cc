/*************************************************************************************

    Low spectrum of Shamir A = PV^\dag M from the low PV^\dag PV doublets and A^{-1}

    Notes: pv-inv-spec section 16. M = D(m), PV = D(1), Shamir (b 1, c 0), Gamma = g5 R5.

    1. Doublets. PV is a plane wave in s; with p = pi/Ls its 4D block is the twisted-mass Wilson operator
         PV(p) = D_W(-M5) + (1 - cos p) + i g5 sin p ,
       and PV(p)^\dag PV(p) is the same at p and -p. A 4D Lanczos gives its lowest Ndoub eigenvectors phi_n
       (eigenvalues mu_n), and each doublet is
         |n,+-> = phi_n e^{+- i p s}/sqrt(Ls) .
       A single-vector 5D Krylov method cannot be relied on to find both members of an exactly degenerate pair.

    2. Solves. x_j = A^{-1} v_j, one per vector (2 Ndoub in all), from M x_j = PV v_j/mu_j, since
       PV^{-\dag} v_j = PV v_j/mu_j.

    3. Small matrices, 2Ndoub x 2Ndoub:
         F0_ij = <v_i|A^{-1}|v_j>,   Q_ij = <v_i|Gamma PV|v_j>,   A_ij = <v_i|A|v_j>.
       The low theta are the eigenvalues of F0^{-1}. Those of A_ij drop the coupling to the other levels.
       F0 Q = <v_i|(Gamma M)^{-1}|v_j> is Hermitian (HERM checks it, then it is symmetrized).

    4. One doublet at a time. In the basis q = +-sqrt(mu) that diagonalizes the 2x2 block of Q, D = diag(q),
         g = D F0 D^2 - D  (Hermitian),
       real pair if |g++ + g--| > 2|g+-|, complex if smaller; the lower theta of a real pair has the
       Krein sign of g++ + g--.

    5. Character. With F0 c = c/theta, R = sum_j c_j x_j approximates the 5D eigenvector and
         rho = <R'|Gamma M|R> / <R'|Gamma PV|R> ,   R' the vector at theta^* (R' = R for real theta),
       the average PV^{-1}M eigenvalue in R: about 1 for a ladder mode, about lambda for an overlap mode.

    6. The dropped levels. With P the projector on the K doublets kept, eta = Gamma PV^{-\dag} and y_j = eta x_j,
         C = P A^{-1} (1-P) A^{-1} P = Q XE - F0^2,   XE_ij = <x_i|y_j> .
       F0 c = c/theta becomes (F0 + theta C) c = c/theta when A^{-1} between dropped levels is neglected against
       1/theta. To first order (c' the vector at theta^*)
         dtheta/theta = - theta^2 <c'|Q^{-1} C|c> / <c'|Q^{-1}|c> ,
       which is the error estimate. The solutions of the full equation are the corrected theta.
       One more solve per vector: eta x = PV^{-1} Gamma x.

    7. Measured eigenvectors (--evecs). For each PV^\dag M eigenvector R in the file, |R| = 1, no solves:
         p_n = |<n,+|R>|^2 + |<n,-|R>|^2 ,   the weight of R in doublet n;   W_K = sum_{n<K} p_n .
       The approximation with K doublets keeps the part W_K of R. rho is as in 5, with the measured R and R':
         rho = 1/(1 + (1-m) dln(theta)/dm)   exactly.

    Usage:
      Example_pvdagm_doublets <config> <outfile> --grid ... --mpi ... [--Ls 32] [--mass 0.1] [--M5 1.4]
        [--Ndoub 12] [--Nk 24] [--Nm 80] [--resid 1e-9] [--maxit 1000]
        [--cheby-lo 0.1] [--cheby-hi 70] [--cheby-order 61] [--cg-tol 1e-10] [--cg-maxit 20000]
        [--evecs <file>] [--Nev 20] [--no-solves]
      --evecs     = (Optional) PV^\dag M eigenvectors written by saveSubspace, e.g. PVdagM_evecs of
                    Example_pvinv_vs_pvdagm_spec at the same Ls, mass, M5 with --b 1 --c 0.
      --Nev       = Number of vectors in that file.
      --no-solves = Stop after the --evecs part: no M or PV solves, and <outfile> is not written.

    Log:
      LEVEL   n mu chi |PV^dag PV v - mu v|          chi = <phi|g5|phi>
      EVEC    j theta resid q rho dpair W              resid = |A R - theta R|, q = |PV R|^2, W = W_Ndoub,
                                                     dpair = |theta(R') - theta^*|/|theta|: rho needs it small
      WEIGHT  j n p_n
      SOLVE   j |A x - v|
      HERM    |X - X^dag|/|X|, X = F0 Q
      DOUBLET n mu g++ g-- |g+-| type theta1 theta2
      THETA   K a theta krein rho                    eigenvalues from the lowest K doublets
      TRUNC   K a theta                              same doublets, eigenvalues of A_ij
      SOLVEPV j |Gamma PV y - x|/|x|
      ETA     |<v_i|y_j> - (Q^{-1} F0)_ij|/|Q^{-1} F0|
      ERR     K a theta dtheta/theta                 error estimate for THETA K a
      THETAC  K a theta krein                        corrected theta, K doublets
      ERR1, THETAC1 n a ...                          the same for doublet n alone
    <outfile> holds F0, Q, A, X_M = <x_i|Gamma M|x_j>, X_Q = <x_i|Gamma PV|x_j> and XE, one "name i j re im" per line.
    Vector order: j = 2n is |n,+>, j = 2n+1 is |n,->.

    Source file: ./examples/Example_pvdagm_doublets.cc

    Copyright (C) 2026

    Author: Patrick Oare <poare@bnl.edu>

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    See the full license in the file "LICENSE" in the top level distribution directory
    *************************************************************************************/
    /*  END LEGAL */

#include <Grid/Grid.h>
#include <Grid/algorithms/multigrid/MultiGridIO.h>

using namespace std;
using namespace Grid;

typedef LatticeFermionD FermionField;
typedef std::complex<double> cplx;
typedef Eigen::MatrixXcd Mat;

static cplx dot(const FermionField &a, const FermionField &b)
{
  ComplexD z = innerProduct(a, b);
  return cplx(real(z), imag(z));
}

// Eigenvalues theta of F0^{-1}, by increasing |theta|, with the eigenvectors c of F0 as columns
static void lowTheta(const Mat &F0, std::vector<cplx> &theta, Mat &c)
{
  Eigen::ComplexEigenSolver<Mat> es(F0);
  int n = F0.rows();
  std::vector<int> idx(n);
  for (int i = 0; i < n; i++) idx[i] = i;
  std::sort(idx.begin(), idx.end(), [&](int i, int j) {
    return std::abs(es.eigenvalues()(i)) > std::abs(es.eigenvalues()(j)); });
  theta.resize(n);
  c.resize(n, n);
  for (int i = 0; i < n; i++) {
    theta[i] = 1.0 / es.eigenvalues()(idx[i]);
    c.col(i) = es.eigenvectors().col(idx[i]);
  }
}

static bool isReal(cplx theta) { return std::abs(theta.imag()) < 1.0e-9 * std::abs(theta); }

// First-order dtheta/theta from the dropped levels, for each eigenpair of F0
static std::vector<cplx> outsideError(const Mat &F0, const Mat &C, const Mat &Qinv)
{
  std::vector<cplx> th, err;  Mat c;
  lowTheta(F0, th, c);
  int n = F0.rows();
  for (int a = 0; a < n; a++) {
    int b = a;                                          // index of theta^*
    if (!isReal(th[a])) {
      for (int k = 0; k < n; k++) if (std::abs(th[k] - std::conj(th[a])) < std::abs(th[b] - std::conj(th[a]))) b = k;
    }
    cplx num = c.col(b).dot(Qinv * C * c.col(a));       // dot conjugates the first argument
    cplx den = c.col(b).dot(Qinv * c.col(a));
    err.push_back(-th[a] * th[a] * num / den);
  }
  return err;
}

// Solutions of (F0 + theta C) c = c/theta, the n lowest of the 2n eigenvalues of the linearized problem, with Krein signs
static void correctedTheta(const Mat &F0, const Mat &C, const Mat &Qinv, std::vector<cplx> &theta, std::vector<std::string> &krein)
{
  int n = F0.rows();
  Mat L = Mat::Zero(2*n, 2*n), c;
  L.topLeftCorner(n,n)    = F0;
  L.topRightCorner(n,n)   = C;
  L.bottomLeftCorner(n,n) = Mat::Identity(n,n);
  lowTheta(L, theta, c);
  theta.resize(n);
  krein.assign(n, "0");
  for (int a = 0; a < n; a++) {
    if (!isReal(theta[a])) continue;
    Mat u = c.col(a).head(n);
    cplx k = (u.adjoint() * Qinv * (u + theta[a] * theta[a] * C * u))(0,0);
    krein[a] = (k.real() > 0) ? "+" : "-";
  }
}

int main (int argc, char ** argv)
{
  Grid_init(&argc,&argv);

  GRID_ASSERT(argc >= 3);
  std::string file    = argv[1];
  std::string outFile = argv[2];

  //////////////////////////////////////////////////////////////////////
  // Parameters
  //////////////////////////////////////////////////////////////////////
  int   Ls = 32;
  RealD mass = 0.1, M5 = 1.4;
  int   Ndoub = 12, Nk = 24, Nm = 80, MaxIt = 1000;
  RealD resid = 1.0e-9;
  RealD chebyLo = 0.1, chebyHi = 70.0;
  int   chebyOrder = 61;
  RealD cgTol = 1.0e-10;
  int   cgMaxIt = 20000;

  auto optInt = [&](const char *name, int &v) {
    if (GridCmdOptionExists(argv,argv+argc,name)) {
      std::string arg = GridCmdOptionPayload(argv,argv+argc,name);
      GridCmdOptionInt(arg, v);
    }
  };
  auto optReal = [&](const char *name, RealD &v) {
    if (GridCmdOptionExists(argv,argv+argc,name)) {
      std::string arg = GridCmdOptionPayload(argv,argv+argc,name);
      GridCmdOptionFloat(arg, v);
    }
  };
  optInt ("--Ls", Ls);
  optReal("--mass", mass);
  optReal("--M5", M5);
  optInt ("--Ndoub", Ndoub);
  optInt ("--Nk", Nk);
  optInt ("--Nm", Nm);
  optInt ("--maxit", MaxIt);
  optReal("--resid", resid);
  optReal("--cheby-lo", chebyLo);
  optReal("--cheby-hi", chebyHi);
  optInt ("--cheby-order", chebyOrder);
  optReal("--cg-tol", cgTol);
  optInt ("--cg-maxit", cgMaxIt);
  std::string evecFile = "";                            // measured PV^dag M eigenvectors
  int  Nev      = 20;
  if (GridCmdOptionExists(argv,argv+argc,"--evecs")) evecFile = GridCmdOptionPayload(argv,argv+argc,"--evecs");
  optInt ("--Nev", Nev);
  bool noSolves = GridCmdOptionExists(argv,argv+argc,"--no-solves");

  GRID_ASSERT(Ndoub <= Nk && Nk < Nm);
  GRID_ASSERT(chebyOrder >= 2);   // Chebyshev::Init exits for order < 2

  GridCartesian         * UGrid   = SpaceTimeGrid::makeFourDimGrid(GridDefaultLatt(),
                                                                    GridDefaultSimd(Nd,vComplex::Nsimd()),
                                                                    GridDefaultMpi());
  GridRedBlackCartesian * UrbGrid = SpaceTimeGrid::makeFourDimRedBlackGrid(UGrid);
  GridCartesian         * FGrid   = SpaceTimeGrid::makeFiveDimGrid(Ls,UGrid);
  GridRedBlackCartesian * FrbGrid = SpaceTimeGrid::makeFiveDimRedBlackGrid(Ls,UGrid);

  GridParallelRNG RNG4(UGrid);  RNG4.SeedFixedIntegers(std::vector<int>({1,2,3,4}));

  LatticeGaugeFieldD Umu(UGrid);
  FieldMetaData header;
  NerscIO::readConfiguration(Umu,header,file);

  std::cout << GridLogMessage << "=============== Shamir Ls=" << Ls << " M5=" << M5 << " m=" << mass
            << " Ndoub=" << Ndoub << " ===============" << std::endl;
  MobiusFermionD Ddwf(Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,mass,M5,1.0,0.0);
  MobiusFermionD Dpv (Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,1.0 ,M5,1.0,0.0);

  //////////////////////////////////////////////////////////////////////
  // 1. Lowest levels of PV(p)^dag PV(p) at p = pi/Ls
  //////////////////////////////////////////////////////////////////////
  const RealD p = M_PI / Ls;
  WilsonTMFermionD PVp(Umu,*UGrid,*UrbGrid, -M5 + 1.0 - std::cos(p), std::sin(p));
  MdagMLinearOperator<WilsonTMFermionD,FermionField> PVpSq(PVp);
  Chebyshev<FermionField>      Cheby(chebyLo, chebyHi, chebyOrder);
  FunctionHermOp<FermionField> OpCheby(Cheby, PVpSq);
  PlainHermOp<FermionField>    Op(PVpSq);
  ImplicitlyRestartedLanczos<FermionField> IRL(OpCheby, Op, Ndoub, Nk, Nm, resid, MaxIt);

  std::vector<RealD>        eval(Nm);
  std::vector<FermionField> evec(Nm, UGrid);
  FermionField src4(UGrid);
  gaussian(RNG4, src4);
  int Nconv;
  IRL.calc(eval, evec, src4, Nconv);
  GRID_ASSERT(Nconv >= Ndoub);

  // Rayleigh quotients, increasing
  FermionField tmp4(UGrid);
  std::vector<RealD> rq(Ndoub);
  std::vector<int>   order(Ndoub);
  for (int n = 0; n < Ndoub; n++) {
    evec[n] = evec[n] * (1.0 / std::sqrt(norm2(evec[n])));
    PVpSq.HermOp(evec[n], tmp4);
    rq[n] = dot(evec[n], tmp4).real();
    order[n] = n;
  }
  std::sort(order.begin(), order.end(), [&](int i, int j) { return rq[i] < rq[j]; });

  // Doublets as 5D vectors
  Gamma g5(Gamma::Algebra::Gamma5);
  const int N = 2 * Ndoub;
  std::vector<RealD>        mu(Ndoub);
  std::vector<FermionField> v(N, FGrid);
  FermionField PVv(FGrid), Mv(FGrid), t5(FGrid);
  for (int n = 0; n < Ndoub; n++) {
    FermionField &phi = evec[order[n]];
    mu[n] = rq[order[n]];
    tmp4 = g5 * phi;
    RealD chi = dot(phi, tmp4).real();
    for (int sg = 0; sg < 2; sg++) {
      for (int s = 0; s < Ls; s++) {
        RealD a = (sg == 0 ? p : -p) * s;
        ComplexD phase(std::cos(a) / std::sqrt((RealD)Ls), std::sin(a) / std::sqrt((RealD)Ls));
        tmp4 = phase * phi;
        InsertSlice(tmp4, v[2*n+sg], s, 0);
      }
      Dpv.M(v[2*n+sg], PVv);
      Dpv.Mdag(PVv, t5);
      t5 = t5 - mu[n] * v[2*n+sg];
      std::cout << GridLogMessage << "LEVEL " << n << (sg == 0 ? "+" : "-") << " " << std::setprecision(12) << mu[n]
                << " " << chi << " " << std::sqrt(norm2(t5)) << std::endl;
    }
  }
  evec.clear();
  evec.shrink_to_fit();

  //////////////////////////////////////////////////////////////////////
  // 7. Measured eigenvectors: weight in each doublet, and rho
  //////////////////////////////////////////////////////////////////////
  if (evecFile != "") {
    std::vector<FermionField> R(Nev, FGrid);
    std::cout << GridLogMessage << "Loading " << evecFile << std::endl;
    loadSubspace(R, evecFile);
    std::vector<cplx>  th(Nev);
    std::vector<RealD> res(Nev), q(Nev);
    for (int j = 0; j < Nev; j++) {
      R[j] = R[j] * (1.0 / std::sqrt(norm2(R[j])));
      Ddwf.M(R[j], Mv);
      Dpv.Mdag(Mv, t5);                                 // A R
      th[j]  = dot(R[j], t5);
      t5     = t5 - ComplexD(th[j].real(), th[j].imag()) * R[j];
      res[j] = std::sqrt(norm2(t5));
      Dpv.M(R[j], PVv);
      q[j]   = norm2(PVv);
    }
    for (int j = 0; j < Nev; j++) {
      int b = j;                                        // index of theta^*, j itself for real theta
      for (int k = 0; k < Nev; k++) if (std::abs(th[k] - std::conj(th[j])) < std::abs(th[b] - std::conj(th[j]))) b = k;
      Ddwf.M(R[j], t5);  G5R5(Mv,  t5);
      Dpv.M (R[j], t5);  G5R5(PVv, t5);
      cplx  rho   = dot(R[b], Mv) / dot(R[b], PVv);
      RealD dpair = std::abs(th[b] - std::conj(th[j])) / std::abs(th[j]);
      RealD W     = 0.0;
      for (int n = 0; n < Ndoub; n++) {
        RealD pn = std::norm(dot(v[2*n], R[j])) + std::norm(dot(v[2*n+1], R[j]));
        W += pn;
        std::cout << GridLogMessage << "WEIGHT " << j << " " << n << " " << pn << std::endl;
      }
      std::cout << GridLogMessage << "EVEC " << j << " " << th[j] << " " << res[j] << " " << q[j] << " " << rho
                << " " << dpair << " " << W << std::endl;
    }
  }
  if (noSolves) {
    std::cout << GridLogMessage << "Done" << std::endl;
    Grid_finalize();
    return 0;
  }

  //////////////////////////////////////////////////////////////////////
  // 2, 3. Solves and small matrices
  //////////////////////////////////////////////////////////////////////
  ConjugateGradient<FermionField>         CG(cgTol, cgMaxIt);
  SchurRedBlackDiagTwoSolve<FermionField> Schur(CG);

  Mat F0(N,N), Q(N,N), Atr(N,N), XM(N,N), XQ(N,N), XE(N,N), VY(N,N);
  std::vector<FermionField> PVs(N, FGrid);
  for (int j = 0; j < N; j++) Dpv.M(v[j], PVs[j]);
  for (int j = 0; j < N; j++) {
    G5R5(t5, PVs[j]);
    Ddwf.M(v[j], Mv);
    for (int i = 0; i < N; i++) {
      Q(i,j)   = dot(v[i], t5);
      Atr(i,j) = dot(PVs[i], Mv);
    }
  }

  std::vector<FermionField> x(N, FGrid);
  for (int j = 0; j < N; j++) {
    t5   = (1.0 / mu[j/2]) * PVs[j];
    x[j] = Zero();
    Schur(Ddwf, t5, x[j]);
    Ddwf.M(x[j], Mv);
    Dpv.Mdag(Mv, t5);
    t5 = t5 - v[j];
    std::cout << GridLogMessage << "SOLVE " << j << " " << std::sqrt(norm2(t5)) << std::endl;
    for (int i = 0; i < N; i++) F0(i,j) = dot(v[i], x[j]);
  }
  for (int j = 0; j < N; j++) {
    Ddwf.M(x[j], t5);  G5R5(Mv,  t5);
    Dpv.M (x[j], t5);  G5R5(PVv, t5);
    for (int i = 0; i < N; i++) {
      XM(i,j) = dot(x[i], Mv);
      XQ(i,j) = dot(x[i], PVv);
    }
  }
  for (int j = 0; j < N; j++) {                         // y = eta x_j = PV^{-1} Gamma x_j, held in PVv
    G5R5(t5, x[j]);
    PVv = Zero();
    Schur(Dpv, t5, PVv);
    Dpv.M(PVv, Mv);  G5R5(t5, Mv);
    t5 = t5 - x[j];
    std::cout << GridLogMessage << "SOLVEPV " << j << " " << std::sqrt(norm2(t5) / norm2(x[j])) << std::endl;
    for (int i = 0; i < N; i++) {
      XE(i,j) = dot(x[i], PVv);
      VY(i,j) = dot(v[i], PVv);
    }
  }

  if (UGrid->IsBoss()) {
    std::ofstream f(outFile);
    f << std::setprecision(16);
    f << "# Shamir Ls " << Ls << " M5 " << M5 << " m " << mass << " Ndoub " << Ndoub << "\n";
    for (int n = 0; n < Ndoub; n++) f << "mu " << n << " " << n << " " << mu[n] << " 0\n";
    auto dump = [&](const char *name, const Mat &X) {
      for (int i = 0; i < N; i++) for (int j = 0; j < N; j++)
        f << name << " " << i << " " << j << " " << X(i,j).real() << " " << X(i,j).imag() << "\n";
    };
    dump("F0", F0);  dump("Q", Q);  dump("A", Atr);  dump("XM", XM);  dump("XQ", XQ);  dump("XE", XE);
    GRID_ASSERT(f.good());
  }

  // F0 Q = <v_i|(Gamma M)^{-1}|v_j> is Hermitian: check, then impose it so that theta come in exact pairs
  Q = (0.5 * (Q + Q.adjoint())).eval();
  Mat GMinv = F0 * Q;
  std::cout << GridLogMessage << "HERM " << (GMinv - GMinv.adjoint()).norm() / GMinv.norm() << std::endl;
  GMinv = (0.5 * (GMinv + GMinv.adjoint())).eval();
  F0    = GMinv * Q.inverse();
  Mat Qinv = Q.inverse();
  std::cout << GridLogMessage << "ETA " << (VY - Qinv * F0).norm() / (Qinv * F0).norm() << std::endl;
  XE = (0.5 * (XE + XE.adjoint())).eval();
  // C for the vectors i0 .. i0+n-1 kept
  auto outside = [&](int i0, int n) {
    Mat Fk = F0.block(i0,i0,n,n);
    return Mat(Q.block(i0,i0,n,n) * XE.block(i0,i0,n,n) - Fk * Fk);
  };
  auto printOutside = [&](const char *tag, int label, int i0, int n) {
    Mat Fk = F0.block(i0,i0,n,n), Ck = outside(i0, n), Qk = Q.block(i0,i0,n,n).inverse(), c;
    std::vector<cplx> th, err = outsideError(Fk, Ck, Qk);
    std::vector<std::string> kr;
    lowTheta(Fk, th, c);
    for (int a = 0; a < n; a++)
      std::cout << GridLogMessage << "ERR" << tag << " " << label << " " << a << " " << th[a] << " " << err[a] << std::endl;
    correctedTheta(Fk, Ck, Qk, th, kr);
    for (int a = 0; a < n; a++)
      std::cout << GridLogMessage << "THETAC" << tag << " " << label << " " << a << " " << th[a] << " " << kr[a] << std::endl;
  };

  //////////////////////////////////////////////////////////////////////
  // 4. One doublet at a time
  //////////////////////////////////////////////////////////////////////
  for (int n = 0; n < Ndoub; n++) {
    Mat Qn = Q.block(2*n,2*n,2,2), Fn = F0.block(2*n,2*n,2,2);
    Eigen::SelfAdjointEigenSolver<Mat> es(Qn);          // eigenvalues increasing: -sqrt(mu), +sqrt(mu)
    Mat U = es.eigenvectors();
    Mat D = es.eigenvalues().cast<cplx>().asDiagonal();
    Mat g = D * (U.adjoint() * Fn * U) * D * D - D;
    RealD gmm = g(0,0).real(), gpp = g(1,1).real(), gpm = std::abs(g(1,0));
    std::vector<cplx> th;  Mat c;
    lowTheta(Fn, th, c);
    bool realPair = std::abs(gpp + gmm) > 2.0 * gpm;
    std::cout << GridLogMessage << "DOUBLET " << n << " " << mu[n] << " " << gpp << " " << gmm << " " << gpm << " "
              << (realPair ? (gpp + gmm > 0 ? "real(lower+)" : "real(lower-)") : "complex") << " "
              << th[0] << " " << th[1] << std::endl;
    printOutside("1", n, 2*n, 2);
  }

  //////////////////////////////////////////////////////////////////////
  // 3, 5. Lowest K doublets together
  //////////////////////////////////////////////////////////////////////
  for (int K = 1; K <= Ndoub; K++) {
    int n = 2 * K;
    std::vector<cplx> th;  Mat c;
    lowTheta(F0.topLeftCorner(n,n), th, c);
    for (int a = 0; a < n; a++) {
      int b = a;                                        // index of theta^*
      if (!isReal(th[a])) {
        for (int k = 0; k < n; k++) if (std::abs(th[k] - std::conj(th[a])) < std::abs(th[b] - std::conj(th[a]))) b = k;
      }
      cplx xm = c.col(b).dot(XM.topLeftCorner(n,n) * c.col(a));    // dot conjugates the first argument
      cplx xq = c.col(b).dot(XQ.topLeftCorner(n,n) * c.col(a));
      std::string kr = "0";
      if (isReal(th[a])) kr = ((xm / th[a]).real() > 0) ? "+" : "-";
      std::cout << GridLogMessage << "THETA " << K << " " << a << " " << th[a] << " " << kr << " " << xm / xq << std::endl;
    }
    Eigen::ComplexEigenSolver<Mat> tr(Atr.topLeftCorner(n,n));
    std::vector<cplx> tt(n);
    for (int a = 0; a < n; a++) tt[a] = tr.eigenvalues()(a);
    std::sort(tt.begin(), tt.end(), [](cplx y, cplx z) { return std::abs(y) < std::abs(z); });
    for (int a = 0; a < n; a++) std::cout << GridLogMessage << "TRUNC " << K << " " << a << " " << tt[a] << std::endl;
    printOutside("", K, 0, n);
  }

  std::cout << GridLogMessage << "Done" << std::endl;
  Grid_finalize();
  return 0;
}
