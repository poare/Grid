/*************************************************************************************

    Compares the low spectrum of PV^\dag M against that of PV^{-1} M for a Mobius
    domain-wall operator M = D(m) with Pauli-Villars operator PV = D(1). Both spectra
    are computed with Krylov-Schur from the same random source.

    Usage :
      $ ./Example_pvinv_vs_pvdagm_spec <Nm> <Nk> <maxiter> <Nstop> <inFile> <outDir> <?rf>
            --grid Lx.Ly.Lz.Lt --mpi ... [--Ls 16] [--mass 0.1] [--M5 1.0,1.4,...] [--b 1.5] [--c 0.5]
            [--noPVinv] [--noPVdagM] [--invert] [--evecDir <dir>] [--noEvecs] [--residuals]

      Nm      = Maximum size of approximation subspace.
      Nk      = Size of truncation subspace.
      maxiter = Maximum number of iterations.
      Nstop   = Stop when Nstop eigenvalues have converged.
      inFile  = Gauge configuration to read in (NERSC format).
      outDir  = Directory to write output to.
      rf      = (Optional) RitzFilter, default EvalNormSmall.
      --M5    = (Optional) comma-separated list of domain-wall heights, run one after another
                on the same gauge field and source. Without it M5 = 1.8 and the files below go
                in ${outDir} itself; with it they go in ${outDir}/M5_<M5>/, one per value.
      --noPVinv = (Optional) compute PV^\dag M only; skip PV^{-1} M and its PV solves.
      --noPVdagM = (Optional) compute PV^{-1} M only.
      --invert  = (Optional) get the low modes of PV^{-1} M as the largest eigenvalues of its inverse
                M^{-1} PV, which has the same eigenvectors: one M solve per matvec instead of one PV
                solve. The low modes are much better separated in 1/lambda. rf is not used for this solve.
      --evecDir = (Optional) directory for the eigenvector files, e.g. on a staging disk;
                default ${outDir}. With --M5 they go in ${evecDir}/M5_<M5>/.
      --noEvecs = (Optional) do not write the _evecs files.
      --residuals = (Optional) after the PV^\dag M solve, check every eigenvector in the job and
                write PVdagM_krein.txt in the format of Example_pvdagm_krein.

    Output:
      ${outDir}/PVdagM_evals.txt = eigenvalues of PV^\dag M, one `$idx $eval $ritz` per line.
      ${outDir}/PVinvM_evals.txt = eigenvalues of PV^{-1} M, same format. With --invert these are still the
                                   lambda of PV^{-1} M, and $ritz is |lambda| times the Ritz estimate for
                                   M^{-1} PV: with A = PV^{-1} M, |A v - lambda v| <= |A| $ritz.
      ${outDir}/PVdagM_evecs     = the Nk eigenvectors of PV^\dag M, in the order of
                                   PVdagM_evals.txt, as one SciDAC file (saveSubspace;
                                   read back with loadSubspace). Needs LIME.
      ${outDir}/PVinvM_evecs     = the same for PV^{-1} M.
      (The two _evecs files are written to ${evecDir} instead when --evecDir is given.)
      ${outDir}/PVdagM_krein.txt = with --residuals, one line per eigenvector,
        `$idx $theta_file $ritz_file $theta_RQ $resid $sigma $normMR`, complex numbers as (re,im):
        theta_RQ = <R, A R> for the unit-normalized R;  resid = |A R - theta_RQ R|;
        sigma = <R, G5R5 M R> / theta_RQ (the Krein signature for Shamir; a diagnostic for Mobius).
        normMR = |M R|. For Shamir the left eigenvector is L = eta R with eta = G5R5 PV^{-dag}, so
        the eigenvalue condition number is kappa = |M R| / (|theta_RQ| |sigma|).

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./examples/Example_pvinv_vs_pvdagm_spec.cc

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

/**
 * A = PV^{-1} M, applied as out = PV^{-1} (M in). The PV solve is delegated to a
 * Pauli-Villars inverter from PauliVillarsInverters.h, which sets the mass of the matrix
 * it is handed to 1 for the duration of the solve.
 *
 * Krylov-Schur only calls Op, so the adjoint (which would need a PV^\dag solve) is not
 * implemented. The inner solve must be converged well below the Krylov-Schur tolerance,
 * since Krylov-Schur assumes it is applying a fixed linear map.
 */
template<class Matrix,class Field,class PVinverter>
class PVinvMLinearOperator : public LinearOperatorBase<Field> {
  Matrix     &_Mat;
  Matrix     &_PV;
  PVinverter &_PVinv;
public:
  PVinvMLinearOperator(Matrix &Mat,Matrix &PV,PVinverter &PVinv): _Mat(Mat),_PV(PV),_PVinv(PVinv){};

  void OpDiag (const Field &in, Field &out)                 { GRID_ASSERT(0); }
  void OpDir  (const Field &in, Field &out,int dir,int disp) { GRID_ASSERT(0); }
  void OpDirAll  (const Field &in, std::vector<Field> &out)  { GRID_ASSERT(0); }
  void Op     (const Field &in, Field &out)
  {
    Field tmp(in.Grid());
    _Mat.M(in,tmp);
    out = Zero();
    _PVinv(_PV,tmp,out);
  }
  void AdjOp  (const Field &in, Field &out)                  { GRID_ASSERT(0); }
  void HermOpAndNorm(const Field &in, Field &out,RealD &n1,RealD &n2) { GRID_ASSERT(0); }
  void HermOp (const Field &in, Field &out)                  { GRID_ASSERT(0); }
};

/**
 * A^{-1} = M^{-1} PV, applied as out = M^{-1} (PV in). It has the eigenvectors of A = PV^{-1} M, with
 * eigenvalues 1/lambda. Solver is a red-black Schur solver, called as Solver(M, in, out).
 * The adjoint is not implemented, as for PVinvMLinearOperator.
 */
template<class Matrix,class Field,class Solver>
class MinvPVLinearOperator : public LinearOperatorBase<Field> {
  Matrix &_Mat;
  Matrix &_PV;
  Solver &_Solver;
public:
  MinvPVLinearOperator(Matrix &Mat,Matrix &PV,Solver &S): _Mat(Mat),_PV(PV),_Solver(S){};

  void OpDiag (const Field &in, Field &out)                 { GRID_ASSERT(0); }
  void OpDir  (const Field &in, Field &out,int dir,int disp) { GRID_ASSERT(0); }
  void OpDirAll  (const Field &in, std::vector<Field> &out)  { GRID_ASSERT(0); }
  void Op     (const Field &in, Field &out)
  {
    Field tmp(in.Grid());
    _PV.M(in,tmp);
    out = Zero();
    _Solver(_Mat,tmp,out);
  }
  void AdjOp  (const Field &in, Field &out)                  { GRID_ASSERT(0); }
  void HermOpAndNorm(const Field &in, Field &out,RealD &n1,RealD &n2) { GRID_ASSERT(0); }
  void HermOp (const Field &in, Field &out)                  { GRID_ASSERT(0); }
};

/**
 * Writes the eigenvalues and Ritz estimates of a completed Krylov-Schur run to fname,
 * one `$idx $eval $ritz` per line. Boss-only; eigenvectors are not written.
 * inverse = true: KS ran on A^{-1}; writes lambda = 1/eval and |lambda| * ritz.
 */
template <class Field>
void writeEvals(KrylovSchur<Field> &KS, std::string fname, bool inverse = false) {
  int Nk = KS.getNk();
  Eigen::VectorXcd evals   = KS.getEvals();
  std::vector<RealD> ritz  = KS.getRitzEstimates();
  std::cout << GridLogMessage << "Writing eigenvalues to: " << fname << std::endl;
  std::ofstream f(fname);
  f << std::setprecision(16);
  for (int i = 0; i < Nk; i++) {
    if (inverse) { evals(i) = 1.0 / evals(i); ritz[i] *= std::abs(evals(i)); }
    f << i << " " << evals(i) << " " << ritz[i] << "\n";
  }
  f.close();
}

int main (int argc, char ** argv)
{
  Grid_init(&argc,&argv);

  std::string file   = argv[5];
  std::string outDir = argv[6];
  int Nm      = std::stoi(argv[1]);
  int Nk      = std::stoi(argv[2]);
  int maxIter = std::stoi(argv[3]);
  int Nstop   = std::stoi(argv[4]);
  RitzFilter RF = (argc >= 8 && std::string(argv[7]).rfind("--",0) != 0) ? selectRitzFilter(argv[7]) : EvalNormSmall;

  //////////////////////////////////////////////////////////////////////
  // Action parameters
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
  std::vector<RealD> M5s = {1.8};   // override with --M5 1.0,1.4,...
  bool M5subdirs = GridCmdOptionExists(argv,argv+argc,"--M5");
  if (M5subdirs) {
    std::vector<std::string> s;
    GridCmdOptionCSL(GridCmdOptionPayload(argv,argv+argc,"--M5"),s);
    M5s.clear();
    for (auto &x : s) M5s.push_back(std::stod(x));
  }
  RealD b        = 1.5;    // Mobius scale b+c=2, b-c=1, as in Example_spec_kryschur; override with --b
  RealD c        = 0.5;    // override with --c; --b 1 --c 0 is Shamir
  if (GridCmdOptionExists(argv,argv+argc,"--b")) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--b");
    GridCmdOptionFloat(arg,b);
  }
  if (GridCmdOptionExists(argv,argv+argc,"--c")) {
    std::string arg = GridCmdOptionPayload(argv,argv+argc,"--c");
    GridCmdOptionFloat(arg,c);
  }
  bool skipPVinv = GridCmdOptionExists(argv,argv+argc,"--noPVinv");   // PV^dag M only: no PV solves
  bool skipPVdag = GridCmdOptionExists(argv,argv+argc,"--noPVdagM");  // PV^{-1} M only
  bool invert    = GridCmdOptionExists(argv,argv+argc,"--invert");    // PV^{-1} M through M^{-1} PV
  std::string evecDir = outDir;                                        // where the eigenvector files go
  if (GridCmdOptionExists(argv,argv+argc,"--evecDir")) evecDir = GridCmdOptionPayload(argv,argv+argc,"--evecDir");
  bool saveEvecs = !GridCmdOptionExists(argv,argv+argc,"--noEvecs");    // the _evecs files are GB-scale
  bool residuals = GridCmdOptionExists(argv,argv+argc,"--residuals");   // true residuals in the job
  RealD KStol    = 1e-8;   // Krylov-Schur tolerance
  RealD PVtol    = 1e-12;  // tolerance of the inner solves (PV, or M with --invert), well below KStol

  std::cout << GridLogMessage << "Sorting eigenvalues using " << rfToString(RF) << std::endl;
  std::cout << GridLogMessage << "Reading gauge field from: " << file << std::endl;
  GridCartesian         * UGrid   = SpaceTimeGrid::makeFourDimGrid(GridDefaultLatt(),
                                                                    GridDefaultSimd(Nd,vComplex::Nsimd()),
                                                                    GridDefaultMpi());
  GridRedBlackCartesian * UrbGrid = SpaceTimeGrid::makeFourDimRedBlackGrid(UGrid);
  GridCartesian         * FGrid   = SpaceTimeGrid::makeFiveDimGrid(Ls,UGrid);
  GridRedBlackCartesian * FrbGrid = SpaceTimeGrid::makeFiveDimRedBlackGrid(Ls,UGrid);

  std::vector<int> seeds5({5,6,7,8});
  GridParallelRNG RNG5(FGrid);  RNG5.SeedFixedIntegers(seeds5);
  LatticeFermionD src(FGrid);   random(RNG5,src);

  LatticeGaugeFieldD Umu(UGrid);
  FieldMetaData header;
  NerscIO::readConfiguration(Umu,header,file);

  typedef SchurRedBlackDiagTwoSolve<LatticeFermionD>                    SchurSolver_t;
  typedef PauliVillarsSolverRBprec<LatticeFermionD,SchurSolver_t>       PVinverter_t;

  for (RealD M5 : M5s) {
    // Output directory for this M5: outDir itself without --M5, outDir/M5_<M5> with it
    std::string dir = outDir, edir = evecDir;
    if (M5subdirs) {
      std::ostringstream os; os << std::fixed << std::setprecision(2) << M5;
      dir  = outDir  + "/M5_" + os.str();
      edir = evecDir + "/M5_" + os.str();
    }
    if (FGrid->IsBoss()) { std::filesystem::create_directories(dir); std::filesystem::create_directories(edir); }
    FGrid->Barrier();
    std::cout << GridLogMessage << "=============== Mobius Ls=" << Ls << " M5=" << M5 << " m=" << mass
              << " b=" << b << " c=" << c << " -> " << dir << " ===============" << std::endl;

    MobiusFermionD Ddwf(Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,mass,M5,b,c);
    MobiusFermionD Dpv (Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,1.0 ,M5,b,c);

    //////////////////////////////////////////////////////////////////////
    // Operators: PV^\dag M from PVdagMOperators.h, PV^{-1} M from above
    //////////////////////////////////////////////////////////////////////
    ConjugateGradient<LatticeFermionD> PVCG(PVtol,10000);
    SchurSolver_t PVSchur(PVCG);
    PVinverter_t  PVinv(PVSchur);

    PVdagMLinearOperator<MobiusFermionD,LatticeFermionD>              PVdagM(Ddwf,Dpv);
    PVinvMLinearOperator<MobiusFermionD,LatticeFermionD,PVinverter_t> PVinvM(Ddwf,Dpv,PVinv);
    MinvPVLinearOperator<MobiusFermionD,LatticeFermionD,SchurSolver_t> MinvPV(Ddwf,Dpv,PVSchur);   // PVSchur is a generic solver: here it solves M

    //////////////////////////////////////////////////////////////////////
    // Krylov-Schur on each, same source
    //////////////////////////////////////////////////////////////////////
    std::cout << GridLogMessage << "Krylov-Schur: Nm=" << Nm << " Nk=" << Nk
              << " maxIter=" << maxIter << " Nstop=" << Nstop << std::endl;

    if (!skipPVdag) {
      std::cout << GridLogMessage << "*************** PV^dag M ***************" << std::endl;
      KrylovSchur KSdag(PVdagM, FGrid, KStol, RF);
      RealD t0 = usecond();
      KSdag(src, maxIter, Nm, Nk, Nstop);
      RealD t1 = usecond();
      std::cout << GridLogMessage << "PV^dag M Krylov-Schur time: " << (t1-t0)/1.0e6 << " s" << std::endl;
      std::cout << GridLogMessage << "PV^dag M eigenvalues: " << std::endl << KSdag.getEvals() << std::endl;
      if (FGrid->IsBoss()) { writeEvals(KSdag, dir + "/PVdagM_evals.txt"); }
      if (saveEvecs || residuals) {
        std::vector<LatticeFermionD> evecs = KSdag.getEvecs();
        if (saveEvecs) saveSubspace(evecs, edir + "/PVdagM_evecs");      // collective: every rank
        if (residuals) {
          // As Example_pvdagm_krein, on the eigenvectors still in memory
          Eigen::VectorXcd   thetaKS = KSdag.getEvals();
          std::vector<RealD> ritzKS  = KSdag.getRitzEstimates();
          std::ofstream f;
          if (FGrid->IsBoss()) { f.open(dir + "/PVdagM_krein.txt"); f << std::setprecision(16); }
          LatticeFermionD AR(FGrid), MR(FGrid), GMR(FGrid);
          for (int k = 0; k < (int)evecs.size(); k++) {
            LatticeFermionD &R = evecs[k];
            R = R * (1.0 / std::sqrt(norm2(R)));
            PVdagM.Op(R, AR);
            ComplexD thetaG = innerProduct(R, AR);
            RealD    resid  = std::sqrt(norm2(AR - thetaG * R));
            std::complex<double> theta = toStdCmplx(thetaG);
            Ddwf.M(R, MR);
            G5R5(GMR, MR);
            std::complex<double> sigma = toStdCmplx(innerProduct(R, GMR)) / theta;
            RealD normMR = std::sqrt(norm2(MR));
            std::complex<double> thetaFile = thetaKS(k);
            std::cout << GridLogMessage << "evec " << k << ": theta = " << theta << " (KS " << thetaFile
                      << ", ritz " << ritzKS[k] << "), resid = " << resid << ", sigma = " << sigma
                      << ", |MR| = " << normMR << std::endl;
            if (FGrid->IsBoss()) f << k << " " << thetaFile << " " << ritzKS[k] << " " << theta << " " << resid << " " << sigma << " " << normMR << "\n";
          }
          if (FGrid->IsBoss()) f.close();
        }
      }
    }

    if (skipPVinv) continue;
    std::cout << GridLogMessage << "*************** PV^-1 M" << (invert ? " through M^-1 PV" : "") << " ****************" << std::endl;
    LinearOperatorBase<LatticeFermionD> &Ainv = invert ? static_cast<LinearOperatorBase<LatticeFermionD>&>(MinvPV) : PVinvM;
    KrylovSchur KSinv(Ainv, FGrid, KStol, invert ? EvalNormLarge : RF);
    KSinv.doDecompCheck = false;                         // every matvec is a solve
    RealD t2 = usecond();
    KSinv(src, maxIter, Nm, Nk, Nstop);
    RealD t3 = usecond();
    std::cout << GridLogMessage << "PV^-1 M Krylov-Schur time: " << (t3-t2)/1.0e6 << " s" << std::endl;
    std::cout << GridLogMessage << "PV^-1 M eigenvalues" << (invert ? " (inverse, 1/lambda)" : "") << ": " << std::endl << KSinv.getEvals() << std::endl;
    if (FGrid->IsBoss()) { writeEvals(KSinv, dir + "/PVinvM_evals.txt", invert); }
    if (saveEvecs) {
      std::vector<LatticeFermionD> evecs = KSinv.getEvecs();
      saveSubspace(evecs, edir + "/PVinvM_evecs");      // collective: every rank
    }
  }

  std::cout << GridLogMessage << "Done" << std::endl;
  Grid_finalize();
  return 0;
}
