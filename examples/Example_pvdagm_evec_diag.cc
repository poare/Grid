/*************************************************************************************

    Diagnostics on the eigenvectors written by Example_pvinv_vs_pvdagm_spec. For a Mobius
    domain-wall operator M = D(m) and Pauli-Villars operator PV = D(1), loads the Krylov-Schur
    eigenvectors w_j of PV^\dag M and v_i of PV^{-1} M and measures, without any PV solve:

      w_j : lambda_j = <w, PV^\dag M w> / <w, w>          (Rayleigh quotient)
            resid    = |PV^\dag M w - lambda w| / |w|
            bulk     = |(M - PV) w| / |M w|              (0 iff PV^{-1} M w = w)
            q        = |PV w|^2 / |w|^2                  (Rayleigh quotient of PV^\dag PV)
      v_i : mu_i     = <PV v, M v> / |PV v|^2            (eigenvalue of PV^{-1} M, as M v = mu PV v)
            resid    = |M v - mu PV v| / |PV v|
            bulk, q  as above
            rho      = <v, PV^\dag M v> / <v, v>         (= mu q up to the residual)
      O_ij = |<v_i, w_j>| / (|v_i| |w_j|)
      s_j  = |P w_j|^2 / |w_j|^2, P the orthogonal projector onto the span of the converged v_i

    Then two fits over the converged v_i, asking how well PV^\dag stands in for PV^{-1}:
      mass of D : the m' minimising |PV^\dag D(m') v - mu v| / |mu v|, in closed form
                  since the residual is linear in m'. Per mode and pooled.
      PV_s      : for PV_s = D(mass_s, M5_s), the scale alpha and residual of
                  PV_s^\dag M v ~ alpha mu v, one alpha pooled over the modes.

    Finally the GEVP M psi = zeta PV psi in the span of the k lowest w_j, for k = 1, ..., Nw. On the
    full space zeta are the eigenvalues of PV^{-1} M, so they are compared with mu_i. No solves:
      PVdag  : <PV w_i, M w_j> c_j         = zeta <PV w_i, PV w_j> c_j
      Gamma5 : <w_i, G5R5 M w_j> c_j       = zeta <w_i, G5R5 PV w_j> c_j     (Shamir only, --c 0)
    With --refine n it is repeated after each of n steps w_j -> (PV^dag M)^{-1} PV^dag PV w_j = M^{-1} PV w_j,
    which is inverse iteration for PV^{-1} M: one solve per vector per step, by CG on M^dag M.

    With --pvinv, also the expectation value of PV^{-1} M in each w_j, one PV solve per vector:
      e_j      = <w, PV^{-1} M w> / <w, w>  = lambda_j <w, (PV^\dag PV)^{-1} w> / <w, w>
      spread_j = |PV^{-1} M w - e_j w| / |w|          (0 iff w is an eigenvector of PV^{-1} M)
    e_j is an eigenvalue of PV^{-1} M if w is one of its eigenvectors, and 1 if w is an eigenvector of PV^\dag PV.
    By the second form e_j / lambda_j is real, which checks the solve.

    Usage :
      $ ./Example_pvdagm_evec_diag <Nk> <inFile> <runDir> --grid Lx.Ly.Lz.Lt --mpi ... [--Ls 16] [--mass 0.1]
            [--M5 1.8] [--b 1.5] [--c 0.5] [--evecDir <dir>] [--pvdagDir <dir>] [--Nw <n>] [--pv-mass 0.8,1.0,1.2] [--pv-M5 1.6,1.8,2.0]
            [--refine 0] [--refine-tol 1e-10] [--pvinv]

      Nk      = Number of eigenvectors to read from each subspace file (from PVinvM_evecs only, with --Nw).
      inFile  = Gauge configuration to read in (NERSC format).
      runDir  = Output directory of Example_pvinv_vs_pvdagm_spec for one M5 (with its --M5, the M5_<M5>
                subdirectory); holds PVdagM_evecs and PVinvM_evecs unless --evecDir is given.
      --M5, --b, --c = Kernel parameters; must match the run that wrote the eigenvectors (Shamir: --b 1 --c 0).
      --evecDir      = (Optional) directory holding PVdagM_evecs and PVinvM_evecs, e.g. the --evecDir of the
                       spectrum run (its M5_<M5> subdirectory). The text output still goes to runDir.
      --pvdagDir     = (Optional) directory holding PVdagM_evecs, if it comes from another run. Default evecDir.
      --Nw           = (Optional) number of w_j to read from PVdagM_evecs. Default Nk.
      --refine       = (Optional) number of refinement steps of the GEVP basis. Default 0, no solves.
      --refine-tol   = (Optional) CG tolerance of the refinement solves, on the M^dag M residual.
      --pvinv        = (Optional) compute e_j and spread_j. Default no solves.

    Output:
      ${runDir}/PVdagM_evec_diag.txt = `$j $lambda $resid $bulk $q` per line.
      ${runDir}/PVinvM_evec_diag.txt = `$i $mu $resid $bulk $q $rho` per line.
      ${runDir}/evec_overlaps.txt    = Nk x Nw matrix O_ij, row i = v_i, column j = w_j.
      ${runDir}/PVinvM_span.txt      = `$j $lambda $s` per line, after `# span of $n converged v_i`.
      ${runDir}/evec_products.txt    = `G $i $k $re $im`, G_ik = <v_i, v_k>, and `X $i $j $re $im`, X_ij = <v_i, w_j>, all
                                       vectors normalized: the weight of w_j in the span of any subset of the v_i.
      ${runDir}/D_mass_fit.txt       = `$i $mu $muresid $mopt $resid_at_m $resid_at_mopt` per line,
                                       then `# pooled $n $mopt $rms_at_m $rms_at_mopt`.
      ${runDir}/PV_scan.txt          = `$mass_s $M5_s $n $alpha $rms_resid $min_resid $max_resid`
                                       per scanned PV_s (only with --pv-mass or --pv-M5).
      ${runDir}/PVinvM_expect.txt    = `$j $lambda $e $spread` per line (only with --pvinv).
      ${runDir}/gevp.txt             = `$version $k $n $zeta $resid $bulk $i $dist` per line: n-th
                                       solution psi in the span of the k lowest w_j,
                                       resid = |M psi - zeta PV psi| / |PV psi|, bulk as above, i the
                                       nearest converged mu_i and dist = |zeta - mu_i| / |mu_i|
                                       (i = -1 if no v_i converged).
      ${runDir}/gevp_refine<r>.txt   = the same after r = 1, ..., n refinement steps (only with --refine n).
                                       The k lowest w_j are always ordered by the original |lambda_j|.

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./examples/Example_pvdagm_evec_diag.cc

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

//////////////////////////////////////////////////////////////////////
// Solve a c = zeta b c in the span of k vectors with Gram matrix g. The
// basis is first orthonormalized with g, dropping directions whose
// eigenvalue is below tol times the largest, since eigenvectors of a
// non-normal operator can be nearly dependent. Columns of c are the
// solutions in the original basis, sorted by |zeta|.
//////////////////////////////////////////////////////////////////////
static void solveGEVP(const Eigen::MatrixXcd &a, const Eigen::MatrixXcd &b, const Eigen::MatrixXcd &g,
                      Eigen::VectorXcd &zeta, Eigen::MatrixXcd &c, RealD tol = 1e-12)
{
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> gs(g);
  Eigen::VectorXd s = gs.eigenvalues();                   // ascending
  int k = s.size(), n = 0;
  while (n < k && s(k-1-n) > tol * s(k-1)) n++;
  Eigen::MatrixXcd X = gs.eigenvectors().rightCols(n);
  for (int i = 0; i < n; i++) X.col(i) /= std::sqrt(s(k-n+i));

  Eigen::MatrixXcd ax = X.adjoint() * a * X;
  Eigen::MatrixXcd bx = X.adjoint() * b * X;
  Eigen::MatrixXcd h  = bx.fullPivLu().solve(ax);
  Eigen::ComplexEigenSolver<Eigen::MatrixXcd> es(h);

  std::vector<int> idx(n);
  for (int i = 0; i < n; i++) idx[i] = i;
  std::sort(idx.begin(), idx.end(), [&](int i, int j) { return std::abs(es.eigenvalues()(i)) < std::abs(es.eigenvalues()(j)); });
  zeta.resize(n);
  c.resize(k,n);
  for (int i = 0; i < n; i++) {
    zeta(i)  = es.eigenvalues()(idx[i]);
    c.col(i) = X * es.eigenvectors().col(idx[i]);
  }
}

int main (int argc, char ** argv)
{
  Grid_init(&argc,&argv);

  int         Nk     = std::stoi(argv[1]);
  std::string file   = argv[2];
  std::string runDir = argv[3];

  //////////////////////////////////////////////////////////////////////
  // Action parameters, matching Example_pvinv_vs_pvdagm_spec
  //////////////////////////////////////////////////////////////////////
  int   Ls       = 16;     // override with --Ls
  RealD mass     = 0.1;    // override with --mass
  if (GridCmdOptionExists(argv,argv+argc,"--Ls")) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--Ls");
    GridCmdOptionInt(arg,Ls);
  }
  if (GridCmdOptionExists(argv,argv+argc,"--mass")) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--mass");
    GridCmdOptionFloat(arg,mass);
  }
  RealD M5       = 1.8;    // override with --M5
  RealD b        = 1.5;    // override with --b
  RealD c        = 0.5;    // override with --c
  RealD resTol   = 1e-6;   // PV^-1 M modes with |M v - mu PV v| / |PV v| below this enter the fits
  if (GridCmdOptionExists(argv,argv+argc,"--M5")) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--M5");
    GridCmdOptionFloat(arg,M5);
  }
  if (GridCmdOptionExists(argv,argv+argc,"--b")) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--b");
    GridCmdOptionFloat(arg,b);
  }
  if (GridCmdOptionExists(argv,argv+argc,"--c")) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--c");
    GridCmdOptionFloat(arg,c);
  }
  // Directory holding PVdagM_evecs and PVinvM_evecs (e.g. on a staging disk); the text output still goes to runDir
  std::string evecDir = runDir;
  if (GridCmdOptionExists(argv,argv+argc,"--evecDir")) evecDir = GridCmdOptionPayload(argv,argv+argc,"--evecDir");

  // PVdagM_evecs may come from another run, with its own number of vectors
  std::string pvdagDir = evecDir;
  int         Nw       = Nk;
  if (GridCmdOptionExists(argv,argv+argc,"--pvdagDir")) pvdagDir = GridCmdOptionPayload(argv,argv+argc,"--pvdagDir");
  if (GridCmdOptionExists(argv,argv+argc,"--Nw")) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--Nw");
    GridCmdOptionInt(arg,Nw);
  }

  // Refinement steps w -> M^{-1} PV w of the GEVP basis, and the CG tolerance of those solves
  int   nRefine   = 0;
  RealD refineTol = 1e-10;
  if (GridCmdOptionExists(argv,argv+argc,"--refine")) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--refine");
    GridCmdOptionInt(arg,nRefine);
  }
  if (GridCmdOptionExists(argv,argv+argc,"--refine-tol")) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--refine-tol");
    GridCmdOptionFloat(arg,refineTol);
  }

  bool doPVinv = GridCmdOptionExists(argv,argv+argc,"--pvinv");   // expectation value of PV^{-1} M in each w_j

  // PV mass and PV M5 values to scan (comma separated); each with the other at its default
  std::vector<RealD> pvMass, pvM5;
  if (GridCmdOptionExists(argv,argv+argc,"--pv-mass")) {
    std::vector<std::string> s;
    GridCmdOptionCSL(GridCmdOptionPayload(argv,argv+argc,"--pv-mass"),s);
    for (auto &x : s) pvMass.push_back(std::stod(x));
  }
  if (GridCmdOptionExists(argv,argv+argc,"--pv-M5")) {
    std::vector<std::string> s;
    GridCmdOptionCSL(GridCmdOptionPayload(argv,argv+argc,"--pv-M5"),s);
    for (auto &x : s) pvM5.push_back(std::stod(x));
  }

  std::cout << GridLogMessage << "Reading gauge field from: " << file << std::endl;
  std::cout << GridLogMessage << "Mobius Ls=" << Ls << " M5=" << M5 << " m=" << mass
            << " b=" << b << " c=" << c << std::endl;

  GridCartesian         * UGrid   = SpaceTimeGrid::makeFourDimGrid(GridDefaultLatt(),
                                                                    GridDefaultSimd(Nd,vComplex::Nsimd()),
                                                                    GridDefaultMpi());
  GridRedBlackCartesian * UrbGrid = SpaceTimeGrid::makeFourDimRedBlackGrid(UGrid);
  GridCartesian         * FGrid   = SpaceTimeGrid::makeFiveDimGrid(Ls,UGrid);
  GridRedBlackCartesian * FrbGrid = SpaceTimeGrid::makeFiveDimRedBlackGrid(Ls,UGrid);

  LatticeGaugeFieldD Umu(UGrid);
  FieldMetaData header;
  NerscIO::readConfiguration(Umu,header,file);

  MobiusFermionD Ddwf(Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,mass,M5,b,c);
  MobiusFermionD Dpv (Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,1.0 ,M5,b,c);

  //////////////////////////////////////////////////////////////////////
  // Load both subspaces (collective)
  //////////////////////////////////////////////////////////////////////
  std::vector<LatticeFermionD> w(Nw, LatticeFermionD(FGrid));   // PV^dag M
  std::vector<LatticeFermionD> v(Nk, LatticeFermionD(FGrid));   // PV^-1 M
  std::cout << GridLogMessage << "Loading " << pvdagDir << "/PVdagM_evecs" << std::endl;
  loadSubspace(w, pvdagDir + "/PVdagM_evecs");
  std::cout << GridLogMessage << "Loading " << evecDir << "/PVinvM_evecs" << std::endl;
  loadSubspace(v, evecDir + "/PVinvM_evecs");

  LatticeFermionD Mx(FGrid), PVx(FGrid), tmp(FGrid);
  std::ostringstream sdag, sinv, sovl, sspan, sprod, smass, sscan;
  sdag  << std::setprecision(16);
  sinv  << std::setprecision(16);
  sovl  << std::setprecision(16);
  sspan << std::setprecision(16);
  sprod << std::setprecision(16);
  smass << std::setprecision(16);
  sscan << std::setprecision(16);
  std::vector<ComplexD> mu(Nk);
  std::vector<RealD>    muResid(Nk);
  std::vector<ComplexD> wLam(Nw);
  std::vector<RealD>    wAbs(Nw);                         // |lambda_j|, to order the GEVP basis

  //////////////////////////////////////////////////////////////////////
  // PV^dag M eigenvectors
  //////////////////////////////////////////////////////////////////////
  for (int j = 0; j < Nw; j++) {
    RealD    nw     = norm2(w[j]);
    Ddwf.M(w[j], Mx);
    Dpv.M (w[j], PVx);
    Dpv.Mdag(Mx, tmp);                                    // PV^dag M w
    ComplexD lambda = innerProduct(w[j], tmp) / nw;
    wLam[j]         = lambda;
    wAbs[j]         = abs(lambda);
    RealD    resid  = std::sqrt(norm2(tmp - lambda * w[j]) / nw);
    RealD    bulk   = std::sqrt(norm2(Mx - PVx) / norm2(Mx));
    RealD    q      = norm2(PVx) / nw;
    std::cout << GridLogMessage << "PVdagM w_" << j << " lambda " << lambda << " resid " << resid
              << " bulk " << bulk << " q " << q << std::endl;
    sdag << j << " " << lambda << " " << resid << " " << bulk << " " << q << "\n";
  }

  //////////////////////////////////////////////////////////////////////
  // Expectation value of PV^{-1} M in each w_j, one PV solve per vector
  //////////////////////////////////////////////////////////////////////
  std::ostringstream sexp;
  sexp << std::setprecision(16);
  if (doPVinv) {
    typedef SchurRedBlackDiagTwoSolve<LatticeFermionD>              SchurSolver_t;
    typedef PauliVillarsSolverRBprec<LatticeFermionD,SchurSolver_t> PVinverter_t;
    ConjugateGradient<LatticeFermionD> PVCG(1.0e-10,10000);
    SchurSolver_t PVSchur(PVCG);
    PVinverter_t  PVinv(PVSchur);
    for (int j = 0; j < Nw; j++) {
      RealD    nw     = norm2(w[j]);
      Ddwf.M(w[j], Mx);
      tmp = Zero();
      PVinv(Dpv, Mx, tmp);                                // PV^{-1} M w
      ComplexD e      = innerProduct(w[j], tmp) / nw;
      RealD    spread = std::sqrt(norm2(tmp - e * w[j]) / nw);
      std::cout << GridLogMessage << "PVdagM w_" << j << " lambda " << wLam[j] << " <PVinvM> " << e
                << " abs " << abs(e) << " spread " << spread << " e/lambda " << e / wLam[j] << std::endl;
      sexp << j << " " << wLam[j] << " " << e << " " << spread << "\n";
    }
  }

  //////////////////////////////////////////////////////////////////////
  // PV^-1 M eigenvectors
  //////////////////////////////////////////////////////////////////////
  for (int i = 0; i < Nk; i++) {
    RealD    nv     = norm2(v[i]);
    Ddwf.M(v[i], Mx);
    Dpv.M (v[i], PVx);
    RealD    npv    = norm2(PVx);
    mu[i]           = innerProduct(PVx, Mx) / npv;
    muResid[i]      = std::sqrt(norm2(Mx - mu[i] * PVx) / npv);
    RealD    bulk   = std::sqrt(norm2(Mx - PVx) / norm2(Mx));
    RealD    q      = npv / nv;
    Dpv.Mdag(Mx, tmp);                                    // PV^dag M v
    ComplexD rho    = innerProduct(v[i], tmp) / nv;
    std::cout << GridLogMessage << "PVinvM v_" << i << " mu " << mu[i] << " resid " << muResid[i]
              << " bulk " << bulk << " q " << q << " rho " << rho << std::endl;
    sinv << i << " " << mu[i] << " " << muResid[i] << " " << bulk << " " << q << " " << rho << "\n";
  }

  //////////////////////////////////////////////////////////////////////
  // Mass shift of D. With (1-m) B = PV - M,
  //   PV^dag D(m') v = PV^dag PV v - (1-m') PV^dag B v = a + m' b,
  //   a = PV^dag PV v - PV^dag B v - mu v,   b = PV^dag B v,
  // after subtracting mu v, so the residual is linear in m' and the m'
  // minimising |PV^dag D(m') v - mu v| / |mu v| has a closed form. Reported
  // per mode, and pooled over the converged modes (muResid < resTol) by
  // minimising the sum of the squared relative residuals.
  //////////////////////////////////////////////////////////////////////
  {
    LatticeFermionD a(FGrid), bv(FGrid);
    RealD num = 0, den = 0;
    std::vector<RealD> aa(Nk), bb(Nk), ab(Nk), wt(Nk);
    for (int i = 0; i < Nk; i++) {
      Ddwf.M(v[i], Mx);
      Dpv.M (v[i], PVx);
      tmp = PVx - Mx;                                     // (1-m) B v
      Dpv.Mdag(tmp, bv);
      bv  = bv * (1.0 / (1.0 - mass));                    // b = PV^dag B v
      Dpv.Mdag(PVx, a);                                   // PV^dag PV v
      a   = a - bv - mu[i] * v[i];
      wt[i] = 1.0 / (abs(mu[i]) * abs(mu[i]) * norm2(v[i]));   // 1 / |mu v|^2
      aa[i] = norm2(a);
      bb[i] = norm2(bv);
      ab[i] = real(innerProduct(bv, a));
      RealD mopt  = -ab[i] / bb[i];
      RealD rm    = std::sqrt((aa[i] + 2*mass*ab[i] + mass*mass*bb[i]) * wt[i]);
      RealD ropt  = std::sqrt((aa[i] + 2*mopt*ab[i] + mopt*mopt*bb[i]) * wt[i]);
      std::cout << GridLogMessage << "D mass fit v_" << i << " mopt " << mopt
                << " rel resid at m " << rm << " at mopt " << ropt << std::endl;
      smass << i << " " << mu[i] << " " << muResid[i] << " " << mopt << " " << rm << " " << ropt << "\n";
      if (muResid[i] < resTol) { num += wt[i]*ab[i]; den += wt[i]*bb[i]; }
    }
    RealD mpool = -num / den;
    RealD sm = 0, so = 0; int n = 0;
    for (int i = 0; i < Nk; i++) {
      if (muResid[i] >= resTol) continue;
      sm += (aa[i] + 2*mass *ab[i] + mass *mass *bb[i]) * wt[i];
      so += (aa[i] + 2*mpool*ab[i] + mpool*mpool*bb[i]) * wt[i];
      n++;
    }
    std::cout << GridLogMessage << "D mass fit pooled over " << n << " modes: mopt " << mpool
              << " rms rel resid at m " << std::sqrt(sm/n) << " at mopt " << std::sqrt(so/n) << std::endl;
    smass << "# pooled " << n << " " << mpool << " " << std::sqrt(sm/n) << " " << std::sqrt(so/n) << "\n";
  }

  //////////////////////////////////////////////////////////////////////
  // PV mass and PV M5 scans. For PV_s = D(mass_s, M5_s), measure how close
  // y = PV_s^dag M v is to alpha mu v. Per mode the best alpha is
  // <u, y> / |u|^2 with u = mu v; pooled over the converged modes, the alpha
  // minimising the sum of |y - alpha u|^2 / |u|^2 is the mean of the per-mode
  // alphas. A good PV_s has a small pooled residual: one scale serves all modes.
  //////////////////////////////////////////////////////////////////////
  {
    std::vector<std::pair<RealD,RealD>> scan;               // (mass_s, M5_s)
    for (auto x : pvMass) scan.push_back({x, M5});
    for (auto x : pvM5)   scan.push_back({1.0, x});
    LatticeFermionD y(FGrid), u(FGrid);
    for (auto &s : scan) {
      MobiusFermionD Ds(Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,s.first,s.second,b,c);
      std::vector<ComplexD> uy(Nk), al(Nk);
      std::vector<RealD>    yy(Nk), uu(Nk);
      ComplexD apool = 0.0; int n = 0;
      RealD rmin = 1e300, rmax = 0;
      for (int i = 0; i < Nk; i++) {
        if (muResid[i] >= resTol) continue;
        Ddwf.M(v[i], Mx);
        Ds.Mdag(Mx, y);
        u     = mu[i] * v[i];
        uy[i] = innerProduct(u, y);
        yy[i] = norm2(y);
        uu[i] = norm2(u);
        al[i] = uy[i] / uu[i];
        RealD r = std::sqrt((yy[i] - abs(al[i])*abs(al[i])*uu[i]) / uu[i]);
        rmin = std::min(rmin, r); rmax = std::max(rmax, r);
        apool += al[i]; n++;
      }
      apool = apool / (RealD)n;
      RealD sp = 0;
      for (int i = 0; i < Nk; i++) {
        if (muResid[i] >= resTol) continue;
        sp += (yy[i] - 2*real(conjugate(apool)*uy[i]) + abs(apool)*abs(apool)*uu[i]) / uu[i];
      }
      RealD rpool = std::sqrt(sp / n);
      std::cout << GridLogMessage << "PV scan mass " << s.first << " M5 " << s.second << " over " << n
                << " modes: alpha " << apool << " rms rel resid " << rpool
                << " per-mode resid " << rmin << " to " << rmax << std::endl;
      sscan << s.first << " " << s.second << " " << n << " " << apool << " " << rpool
            << " " << rmin << " " << rmax << "\n";
    }
  }

  //////////////////////////////////////////////////////////////////////
  // Overlaps |<v_i, w_j>|, normalized
  //////////////////////////////////////////////////////////////////////
  for (int i = 0; i < Nk; i++) {
    for (int j = 0; j < Nw; j++) {
      RealD o = abs(innerProduct(v[i], w[j])) / std::sqrt(norm2(v[i]) * norm2(w[j]));
      sovl << o << (j == Nw - 1 ? "\n" : " ");
    }
  }

  //////////////////////////////////////////////////////////////////////
  // The same with phases, and the Gram matrix of the v_i
  //////////////////////////////////////////////////////////////////////
  {
    std::vector<RealD> nv(Nk), nw(Nw);
    for (int i = 0; i < Nk; i++) nv[i] = std::sqrt(norm2(v[i]));
    for (int j = 0; j < Nw; j++) nw[j] = std::sqrt(norm2(w[j]));
    for (int i = 0; i < Nk; i++) {
      for (int k = 0; k < Nk; k++) {
        ComplexD z = innerProduct(v[i], v[k]) / (nv[i] * nv[k]);
        sprod << "G " << i << " " << k << " " << real(z) << " " << imag(z) << "\n";
      }
      for (int j = 0; j < Nw; j++) {
        ComplexD z = innerProduct(v[i], w[j]) / (nv[i] * nw[j]);
        sprod << "X " << i << " " << j << " " << real(z) << " " << imag(z) << "\n";
      }
    }
  }

  //////////////////////////////////////////////////////////////////////
  // Weight of w_j in the span of the converged v_i, s = x^dag G^{-1} x / |w|^2
  // with G = <v_i, v_k> and x_i = <v_i, w_j>. The v_i are not orthogonal, so
  // this is not the sum of O_ij^2. A w_j that mixes several v_i has a large s
  // but no large O_ij.
  //////////////////////////////////////////////////////////////////////
  {
    std::vector<int> conv;
    for (int i = 0; i < Nk; i++) if (muResid[i] < resTol) conv.push_back(i);
    int nc = conv.size();
    sspan << "# span of " << nc << " converged v_i\n";
    if (nc > 0) {
      auto toStd = [](ComplexD z) { return std::complex<double>(real(z), imag(z)); };
      Eigen::MatrixXcd G(nc,nc);
      std::vector<RealD> nv(nc);
      for (int i = 0; i < nc; i++) nv[i] = std::sqrt(norm2(v[conv[i]]));
      for (int i = 0; i < nc; i++)
        for (int k = 0; k < nc; k++) G(i,k) = toStd(innerProduct(v[conv[i]], v[conv[k]])) / (nv[i] * nv[k]);
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> gs(G);
      std::cout << GridLogMessage << "PVinvM span of " << nc << " modes, Gram eigenvalues " << gs.eigenvalues()(0)
                << " to " << gs.eigenvalues()(nc-1) << std::endl;
      Eigen::LDLT<Eigen::MatrixXcd> Ginv(G);
      for (int j = 0; j < Nw; j++) {
        Eigen::VectorXcd x(nc);
        for (int i = 0; i < nc; i++) x(i) = toStd(innerProduct(v[conv[i]], w[j])) / nv[i];
        RealD s = std::real(x.dot(Ginv.solve(x))) / norm2(w[j]);
        std::cout << GridLogMessage << "PVdagM w_" << j << " lambda " << wLam[j] << " weight in PVinvM span " << s << std::endl;
        sspan << j << " " << wLam[j] << " " << s << "\n";
      }
    }
  }

  //////////////////////////////////////////////////////////////////////
  // GEVP M psi = zeta PV psi in the span of the k lowest w_j. All norms come
  // from the small matrices
  //   g = <w_i, w_j>,  a = <PV w_i, M w_j>,  b = <PV w_i, PV w_j>,  d = <M w_i, M w_j>,
  // so resid is only resolved down to about 1e-7. For Shamir also
  //   ag = <w_i, G5R5 M w_j>,  bg = <w_i, G5R5 PV w_j>,
  // both Hermitian, which makes the error in zeta second order.
  //
  // Step r > 0 first replaces every w_j by M^{-1} PV w_j, solved as
  // M^dag M x = M^dag PV w_j. This multiplies a component of w_j along a
  // PV^{-1} M eigenvector by 1/mu, so the mu = 1 vectors are damped relative
  // to the low modes.
  //////////////////////////////////////////////////////////////////////
  MdagMLinearOperator<MobiusFermionD, LatticeFermionD> MdagM(Ddwf);
  ConjugateGradient<LatticeFermionD> RefineCG(refineTol, 10000);
  for (int r = 0; r <= nRefine; r++) {
    std::string tag = (r == 0) ? "" : "refine " + std::to_string(r) + " ";
    std::ostringstream sgevp;
    sgevp << std::setprecision(16);

    if (r > 0) {
      for (int j = 0; j < Nw; j++) {
        Dpv.M(w[j], PVx);
        Ddwf.Mdag(PVx, tmp);
        LatticeFermionD x(FGrid);
        x = Zero();
        RefineCG(MdagM, tmp, x);
        Ddwf.M(x, Mx);
        std::cout << GridLogMessage << "GEVP " << tag << "w_" << j << " CG iterations " << RefineCG.IterationsToComplete
                  << " |M x - PV w| / |PV w| " << std::sqrt(norm2(Mx - PVx) / norm2(PVx)) << std::endl;
        w[j] = x;
      }
    }

    bool shamir = (c == 0.0);
    std::vector<int> ord(Nw);
    for (int j = 0; j < Nw; j++) ord[j] = j;
    std::sort(ord.begin(), ord.end(), [&](int i, int j) { return wAbs[i] < wAbs[j]; });

    std::vector<LatticeFermionD> Mw(Nw, LatticeFermionD(FGrid)), PVw(Nw, LatticeFermionD(FGrid));
    for (int j = 0; j < Nw; j++) {
      w[ord[j]] = w[ord[j]] * (1.0 / std::sqrt(norm2(w[ord[j]])));
      Ddwf.M(w[ord[j]], Mw[j]);
      Dpv.M (w[ord[j]], PVw[j]);
    }

    auto toStd = [](ComplexD z) { return std::complex<double>(real(z), imag(z)); };
    Eigen::MatrixXcd g(Nw,Nw), a(Nw,Nw), b_(Nw,Nw), d(Nw,Nw), ag(Nw,Nw), bg(Nw,Nw);
    for (int j = 0; j < Nw; j++) {
      for (int i = 0; i < Nw; i++) {
        g (i,j) = toStd(innerProduct(w[ord[i]], w[ord[j]]));
        a (i,j) = toStd(innerProduct(PVw[i], Mw[j]));
        b_(i,j) = toStd(innerProduct(PVw[i], PVw[j]));
        d (i,j) = toStd(innerProduct(Mw[i],  Mw[j]));
      }
      if (shamir) {
        G5R5(tmp, Mw[j]);
        for (int i = 0; i < Nw; i++) ag(i,j) = toStd(innerProduct(w[ord[i]], tmp));
        G5R5(tmp, PVw[j]);
        for (int i = 0; i < Nw; i++) bg(i,j) = toStd(innerProduct(w[ord[i]], tmp));
      }
    }
    if (shamir) {
      std::cout << GridLogMessage << "GEVP " << tag << "Gamma5 Hermiticity defect: M " << (ag - ag.adjoint()).norm() / ag.norm()
                << " PV " << (bg - bg.adjoint()).norm() / bg.norm() << std::endl;
    } else {
      std::cout << GridLogMessage << "GEVP Gamma5 version skipped: G5R5 M is Hermitian only for c = 0" << std::endl;
    }

    for (int ver = 0; ver < (shamir ? 2 : 1); ver++) {
      std::string name = (ver == 0) ? "PVdag" : "Gamma5";
      const Eigen::MatrixXcd &lhs = (ver == 0) ? a  : ag;
      const Eigen::MatrixXcd &rhs = (ver == 0) ? b_ : bg;
      for (int k = 1; k <= Nw; k++) {
        Eigen::MatrixXcd ak = a.topLeftCorner(k,k), bk = b_.topLeftCorner(k,k), dk = d.topLeftCorner(k,k);
        Eigen::MatrixXcd wk = dk - ak - ak.adjoint() + bk;             // <(M-PV) w_i, (M-PV) w_j>
        Eigen::VectorXcd zeta;
        Eigen::MatrixXcd cc;
        solveGEVP(lhs.topLeftCorner(k,k), rhs.topLeftCorner(k,k), g.topLeftCorner(k,k), zeta, cc);
        if (k == Nw) std::cout << GridLogMessage << "GEVP " << tag << name << " basis " << k << " kept " << zeta.size() << std::endl;
        for (int n = 0; n < (int)zeta.size(); n++) {
          Eigen::VectorXcd x = cc.col(n);
          std::complex<double> z = zeta(n);
          double pp = std::real(x.dot(bk * x));                        // |PV psi|^2
          double mm = std::real(x.dot(dk * x));                        // |M psi|^2
          double rr = mm - 2.0 * std::real(std::conj(z) * x.dot(ak * x)) + std::norm(z) * pp;
          double resid = std::sqrt(std::max(rr, 0.0) / pp);
          double bulk  = std::sqrt(std::max(std::real(x.dot(wk * x)), 0.0) / mm);
          int near = -1; double dist = 0;
          for (int i = 0; i < Nk; i++) {
            if (muResid[i] >= resTol) continue;
            double r = std::abs(z - toStd(mu[i])) / std::abs(toStd(mu[i]));
            if (near < 0 || r < dist) { near = i; dist = r; }
          }
          sgevp << name << " " << k << " " << n << " " << z << " " << resid << " " << bulk << " " << near << " " << dist << "\n";
          if (k == Nw) std::cout << GridLogMessage << "GEVP " << tag << name << " " << n << " zeta " << z << " resid " << resid
                                 << " bulk " << bulk << " nearest mu_" << near << " rel dist " << dist << std::endl;
        }
      }
    }

    if (FGrid->IsBoss()) {
      std::string fname = (r == 0) ? "/gevp.txt" : "/gevp_refine" + std::to_string(r) + ".txt";
      std::ofstream f6(runDir + fname); f6 << sgevp.str(); f6.close();
    }
  }

  if (FGrid->IsBoss()) {
    std::ofstream f1(runDir + "/PVdagM_evec_diag.txt"); f1 << sdag.str(); f1.close();
    std::ofstream f2(runDir + "/PVinvM_evec_diag.txt"); f2 << sinv.str(); f2.close();
    std::ofstream f3(runDir + "/evec_overlaps.txt");    f3 << sovl.str(); f3.close();
    std::ofstream f7(runDir + "/PVinvM_span.txt");      f7 << sspan.str(); f7.close();
    std::ofstream f8(runDir + "/evec_products.txt");    f8 << sprod.str(); f8.close();
    std::ofstream f4(runDir + "/D_mass_fit.txt");       f4 << smass.str(); f4.close();
    if (!pvMass.empty() || !pvM5.empty()) {
      std::ofstream f5(runDir + "/PV_scan.txt");        f5 << sscan.str(); f5.close();
    }
    if (doPVinv) {
      std::ofstream f9(runDir + "/PVinvM_expect.txt");  f9 << sexp.str(); f9.close();
    }
    std::cout << GridLogMessage << "Wrote diagnostics to " << runDir << std::endl;
  }

  std::cout << GridLogMessage << "Done" << std::endl;
  Grid_finalize();
  return 0;
}
