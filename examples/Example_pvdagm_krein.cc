/*************************************************************************************

    Krein signature of the PV^\dag M eigenvectors saved by Example_pvinv_vs_pvdagm_spec.

    For Shamir (c = 0), A = PV^\dag M is self-adjoint in the indefinite form
    [x,y] = <x, eta y> with eta = G5R5 PV^{-\dag}. For a right eigenvector R of A at
    theta, eta R = theta^{-1} G5R5 M R, so its Krein norm needs no PV solve:

        sigma = [R,R] = <R, G5R5 M R> / theta .

    Predictions: sigma = 0 for non-real theta; sigma real and nonzero for real theta,
    its sign being the Krein signature. For Mobius (c != 0) eta does not exist and
    sigma is only a diagnostic.

    Usage :
      $ ./Example_pvdagm_krein <inFile> <evalsFile> <evecFile> <outDir>
            --grid Lx.Ly.Lz.Lt --mpi ... [--Ls 16] [--mass 0.1] [--M5 1.8] [--b 1.0] [--c 0.0]

      inFile    = Gauge configuration (NERSC format) the eigenvectors were computed on.
      evalsFile = PVdagM_evals.txt from Example_pvinv_vs_pvdagm_spec; sets the count Nk.
      evecFile  = PVdagM_evecs from the same run (SciDAC; needs LIME).
      outDir    = Directory to write output to.
      Ls, mass, M5, b, c must match the run that produced the eigenvectors.

    Output:
      ${outDir}/PVdagM_krein.txt = one line per eigenvector,
        `$idx $theta_file $ritz_file $theta_RQ $resid $sigma`, complex numbers as (re,im):
        theta_file, ritz_file = eigenvalue and Ritz estimate from evalsFile;
        theta_RQ = <R, A R> for the unit-normalized R;  resid = |A R - theta_RQ R|;
        sigma = <R, G5R5 M R> / theta_RQ.

    Log only, one NOSOLVE line per eigenvector: the no-solve left image
    u = G5R5 M R / |G5R5 M R| (= eta A R, so exactly eta R up to normalization for an
    exact eigenvector). For Shamir A^dag eta R = eta A R = theta eta R, so u should be a
    left eigenvector of A at theta*: reported are
        lres  = |A^dag u - theta_RQ u|   (left-eigenvector residual),
        nul_L = |A^dag u|,  nul_R = |A u|,
    to set against resid / |theta_RQ|, the size the right-eigenvector error suggests.

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./examples/Example_pvdagm_krein.cc

    Copyright (C) 2026

    Author: Patrick Oare <poare@bnl.edu>

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    See the full license in the file "LICENSE" in the top level distribution directory
    *************************************************************************************/
    /*  END LEGAL */

#include <filesystem>
#include <Grid/Grid.h>
#include <Grid/algorithms/multigrid/PVdagMOperators.h>
#include <Grid/algorithms/multigrid/MultiGridIO.h>

using namespace std;
using namespace Grid;

int main (int argc, char ** argv)
{
  Grid_init(&argc,&argv);

  std::string file      = argv[1];
  std::string evalsFile = argv[2];
  std::string evecFile  = argv[3];
  std::string outDir    = argv[4];

  //////////////////////////////////////////////////////////////////////
  // Action parameters: must match the run that wrote the eigenvectors
  //////////////////////////////////////////////////////////////////////
  int   Ls   = 16;     // override with --Ls
  RealD mass = 0.1;    // override with --mass
  RealD M5   = 1.8;    // override with --M5 (a single value)
  RealD b    = 1.0;    // Shamir by default: eta exists only for c = 0
  RealD c    = 0.0;
  if (GridCmdOptionExists(argv,argv+argc,"--Ls")) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--Ls");
    GridCmdOptionInt(arg,Ls);
  }
  if (GridCmdOptionExists(argv,argv+argc,"--mass")) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--mass");
    GridCmdOptionFloat(arg,mass);
  }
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
  if (c != 0.0) {
    std::cout << GridLogMessage << "WARNING: c = " << c << " is not Shamir; PV^dag M is not eta-self-adjoint"
              << " and sigma is only a diagnostic" << std::endl;
  }

  //////////////////////////////////////////////////////////////////////
  // Eigenvalues as written by writeEvals: `$idx ($re,$im) $ritz` per line
  //////////////////////////////////////////////////////////////////////
  std::vector<std::complex<double>> thetaFile;
  std::vector<RealD>                ritzFile;
  {
    std::ifstream f(evalsFile);
    GRID_ASSERT(f.good());
    int idx; std::complex<double> th; RealD r;
    while (f >> idx >> th >> r) { thetaFile.push_back(th); ritzFile.push_back(r); }
  }
  int Nk = thetaFile.size();
  std::cout << GridLogMessage << "Read " << Nk << " eigenvalues from " << evalsFile << std::endl;

  GridCartesian         * UGrid   = SpaceTimeGrid::makeFourDimGrid(GridDefaultLatt(),
                                                                    GridDefaultSimd(Nd,vComplex::Nsimd()),
                                                                    GridDefaultMpi());
  GridRedBlackCartesian * UrbGrid = SpaceTimeGrid::makeFourDimRedBlackGrid(UGrid);
  GridCartesian         * FGrid   = SpaceTimeGrid::makeFiveDimGrid(Ls,UGrid);
  GridRedBlackCartesian * FrbGrid = SpaceTimeGrid::makeFiveDimRedBlackGrid(Ls,UGrid);

  LatticeGaugeFieldD Umu(UGrid);
  FieldMetaData header;
  NerscIO::readConfiguration(Umu,header,file);

  std::cout << GridLogMessage << "=============== Mobius Ls=" << Ls << " M5=" << M5 << " m=" << mass
            << " b=" << b << " c=" << c << " ===============" << std::endl;
  MobiusFermionD Ddwf(Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,mass,M5,b,c);
  MobiusFermionD Dpv (Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,1.0 ,M5,b,c);
  PVdagMLinearOperator<MobiusFermionD,LatticeFermionD> PVdagM(Ddwf,Dpv);

  std::vector<LatticeFermionD> evecs(Nk, LatticeFermionD(FGrid));
  loadSubspace(evecs, evecFile);      // collective: every rank

  //////////////////////////////////////////////////////////////////////
  // sigma = <R, G5R5 M R> / theta for each unit-normalized eigenvector
  //////////////////////////////////////////////////////////////////////
  std::ofstream f;
  if (FGrid->IsBoss()) {
    std::filesystem::create_directories(outDir);
    f.open(outDir + "/PVdagM_krein.txt");
    f << std::setprecision(16);
  }
  LatticeFermionD AR(FGrid), MR(FGrid), GMR(FGrid), u(FGrid), Au(FGrid);
  for (int k = 0; k < Nk; k++) {
    LatticeFermionD &R = evecs[k];
    R = R * (1.0 / std::sqrt(norm2(R)));

    PVdagM.Op(R, AR);
    ComplexD thetaG = innerProduct(R, AR);
    RealD    resid  = std::sqrt(norm2(AR - thetaG * R));
    std::complex<double> theta = toStdCmplx(thetaG);

    Ddwf.M(R, MR);
    G5R5(GMR, MR);
    std::complex<double> sigma = toStdCmplx(innerProduct(R, GMR)) / theta;

    std::cout << GridLogMessage << "evec " << k << ": theta = " << theta << " (file " << thetaFile[k]
              << ", ritz " << ritzFile[k] << "), resid = " << resid << ", sigma = " << sigma << std::endl;

    // No-solve left image u = G5R5 M R, unit
    u = GMR * (1.0 / std::sqrt(norm2(GMR)));
    PVdagM.AdjOp(u, Au);
    RealD nulL = std::sqrt(norm2(Au));
    RealD lres = std::sqrt(norm2(Au - thetaG * u));
    PVdagM.Op(u, Au);
    RealD nulR = std::sqrt(norm2(Au));
    std::cout << GridLogMessage << "NOSOLVE " << k << " theta " << theta << " resid " << resid
              << " resid/|theta| " << resid/std::abs(theta) << " lres " << lres
              << " nul_L " << nulL << " nul_R " << nulR << std::endl;
    if (FGrid->IsBoss()) {
      f << k << " " << thetaFile[k] << " " << ritzFile[k] << " " << theta << " " << resid << " " << sigma << "\n";
    }
  }
  if (FGrid->IsBoss()) f.close();

  std::cout << GridLogMessage << "Done" << std::endl;
  Grid_finalize();
  return 0;
}
