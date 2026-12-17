/*************************************************************************************

    Spectral flow of the 4D Hermitian secular operator of Shamir PV^\dag M
    (notes pv-inv-spec, sections 13.7 and 14.6):

        H_S(theta) = g5 S(theta),   S(theta) = 1 + c K^\dag (PV^\dag PV - theta)^{-1} PV^\dag J,   c = m - 1.

    J (4D -> 5D) puts P_+ y on slice 0 and P_- y on slice Ls-1 (ImportUnphysicalFermion),
    K^\dag (5D -> 4D) is P_- x_0 + P_+ x_{Ls-1} (ExportPhysicalFermionSolution), and
    M - PV = c J K^\dag. S(0) is the finite-Ls Shamir overlap operator. The real eigenvalues
    theta of PV^\dag M are the zero crossings of the eigenvalue branches h(theta) of H_S, and
    below the PV^\dag PV floor mu_min the change in the number of negative h since theta = 0
    is the net Krein sign of the real theta crossed (toy-checked, notes 14.6).

    For theta < mu_min the operator PV^\dag PV - theta is positive definite, so one
    application of H_S is one CG solve. At each theta the driver runs
    ImplicitlyRestartedLanczos on sigma - H_S^2 (sigma an upper bound of H_S^2, so the
    lowest |h| are the largest eigenvalues; the Krylov space is that of H_S^2), or on a
    Chebyshev filter of H_S^2 if one is given, with H_S as the test operator so that the
    returned eigenvalues are the signed h. For each eigenvector u it prints the slope

        dh/dtheta = <u, g5 S'(theta) u> = c <u, g5 K^\dag R (R PV^\dag J u)>,   R = (PV^\dag PV - theta)^{-1},

    the analogue of the chirality <u, g5 u> = dh/dmass of the Wilson spectral flow, at the
    cost of one extra CG solve per eigenvector.

    The bound sigma: |K^\dag| = |J| = 1 and |R PV^\dag| = max_s s/(s^2 - theta) over the
    singular values s of PV, attained at s^2 = mu_min, so
        |S(theta)| <= 1 + |c| sqrt(mu_min)/(mu_min - theta),   sigma = (that)^2.

    Checks:
      WALLFIT (once)    c from (M - PV) z = c J K^\dag z on a Gaussian 5D z, and the relative
                        residual |(M - PV) z - c J K^\dag z| / |(M - PV) z|. It should be at
                        rounding level; the fitted c is the one used.
      HERM (per theta)  |<x, H_S y> - <H_S x, y>| / (|x| |H_S y|) on Gaussian 4D x, y.

    Usage :
      $ ./Example_pvdagm_hs_flow <inFile> --grid Lx.Ly.Lz.Lt --mpi ... --mu-min <floor>
            [--Ls 32] [--mass 0.1] [--M5 1.8] [--b 1.0] [--c 0.0]
            [--frac-start 0] [--frac-end 0.95] [--frac-step 0.05]
            [--Nstop 10] [--Nk 20] [--Nm 60] [--resid 1e-5] [--maxit 1000]
            [--cg-tol 1e-10] [--cg-maxit 50000]
            [--cheby-lo 0.01] [--cheby-hi <sigma>] [--cheby-order 0]

      inFile  = Gauge configuration (NERSC format).
      mu-min  = lowest eigenvalue of PV^\dag PV at this Ls and M5 (the floor partners of the
                Krein runs, e.g. 446307). theta = frac * mu-min for frac = frac-start,
                frac-start + frac-step, ..., frac-end (inclusive); every frac must be < 1.
      cheby-* = if cheby-order > 0, Lanczos runs on the Chebyshev filter of H_S^2 on
                [cheby-lo, cheby-hi]; cheby-hi defaults to sigma at the largest theta.
      b, c    = Shamir by default. For c != 0, J is ImportPhysicalFermionSource (with D_-)
                and H_S is not expected to be Hermitian; WALLFIT and HERM say how far off.

    Output (log only):
      HSFLOW <theta> : <h_0> ... <h_{Nstop-1}>          (one line per theta)
      HSFLOW <theta> : <h> <dh/dtheta> <|H_S u - h u|>   (one line per eigenvector)
      HSFLOW theta <theta> frac <frac> solves <n> time <s>

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./examples/Example_pvdagm_hs_flow.cc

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

using namespace std;
using namespace Grid;

typedef LatticeFermionD FermionField;

/*
    H_S(theta) = g5 S(theta) on 4D fermion fields. Each HermOp is one CG solve on the
    shifted PV^\dag PV; Slope adds a second.
*/
class SecularHermOperator : public LinearOperatorBase<FermionField> {
public:
  MobiusFermionD                                    &_Dpv;
  MdagMLinearOperator<MobiusFermionD,FermionField>  _PVdagPV;
  ConjugateGradient<FermionField>                   &_CG;
  RealD _c;
  RealD _theta;
  bool  _physJ;
  int   _solves;
  Gamma _g5;
  FermionField _t5, _u5, _x5;   // 5D work fields
  FermionField _s4;             // 4D work field

  SecularHermOperator(MobiusFermionD &Dpv, ConjugateGradient<FermionField> &CG, RealD c, bool physJ)
    : _Dpv(Dpv), _PVdagPV(Dpv), _CG(CG), _c(c), _theta(0.0), _physJ(physJ), _solves(0),
      _g5(Gamma::Algebra::Gamma5),
      _t5(Dpv.FermionGrid()), _u5(Dpv.FermionGrid()), _x5(Dpv.FermionGrid()), _s4(Dpv.GaugeGrid()) {};

  void SetTheta(RealD theta) { _theta = theta; }

  // J y: the 4D field on the two walls
  void J(const FermionField &y, FermionField &out) {
    if (_physJ) _Dpv.ImportPhysicalFermionSource(y, out);
    else        _Dpv.ImportUnphysicalFermion(y, out);
  }
  // K^\dag x: P_- x_0 + P_+ x_{Ls-1}
  void Kdag(const FermionField &x, FermionField &out) { _Dpv.ExportPhysicalFermionSolution(x, out); }

  // sol = (PV^\dag PV - theta)^{-1} rhs
  void ShiftedSolve(const FermionField &rhs, FermionField &sol) {
    ShiftedHermOpLinearOperator<FermionField> Shifted(_PVdagPV, -_theta);
    sol = Zero();
    _CG(Shifted, rhs, sol);
    _solves++;
  }

  // out = S(theta) y; also leaves x5 = R PV^\dag J y
  void ApplyS(const FermionField &y, FermionField &out, FermionField &x5) {
    J(y, _t5);
    _Dpv.Mdag(_t5, _u5);
    ShiftedSolve(_u5, x5);
    Kdag(x5, _s4);
    out = y + _c * _s4;
  }

  // dh/dtheta = c <u, g5 K^\dag R x5>, x5 = R PV^\dag J u, for a unit eigenvector u
  RealD Slope(const FermionField &u) {
    FermionField Su(u.Grid()), Rx5(_Dpv.FermionGrid()), k4(u.Grid());
    ApplyS(u, Su, _x5);
    ShiftedSolve(_x5, Rx5);
    Kdag(Rx5, k4);
    k4 = _g5 * k4;
    return _c * real(innerProduct(u, k4));
  }

  void HermOp(const FermionField &in, FermionField &out) {
    FermionField Sin(in.Grid());
    ApplyS(in, Sin, _x5);
    out = _g5 * Sin;
  }
  void HermOpAndNorm(const FermionField &in, FermionField &out, RealD &n1, RealD &n2) {
    HermOp(in, out);
    n1 = real(innerProduct(in, out));
    n2 = norm2(out);
  }
  void Op   (const FermionField &in, FermionField &out) { HermOp(in, out); }
  void AdjOp(const FermionField &in, FermionField &out) { HermOp(in, out); }
  void OpDiag  (const FermionField &in, FermionField &out)              { GRID_ASSERT(0); }
  void OpDir   (const FermionField &in, FermionField &out, int, int)    { GRID_ASSERT(0); }
  void OpDirAll(const FermionField &in, std::vector<FermionField> &out) { GRID_ASSERT(0); }
};

/*
    H^2 for a Hermitian H, as a LinearOperatorBase so that Polynomial and Chebyshev can act on it.
*/
class SquaredHermOperator : public LinearOperatorBase<FermionField> {
public:
  LinearOperatorBase<FermionField> &_H;
  SquaredHermOperator(LinearOperatorBase<FermionField> &H) : _H(H) {};
  void HermOp(const FermionField &in, FermionField &out) {
    FermionField tmp(in.Grid());
    _H.HermOp(in, tmp);
    _H.HermOp(tmp, out);
  }
  void HermOpAndNorm(const FermionField &in, FermionField &out, RealD &n1, RealD &n2) {
    HermOp(in, out);
    n1 = real(innerProduct(in, out));
    n2 = norm2(out);
  }
  void Op   (const FermionField &in, FermionField &out) { HermOp(in, out); }
  void AdjOp(const FermionField &in, FermionField &out) { HermOp(in, out); }
  void OpDiag  (const FermionField &in, FermionField &out)              { GRID_ASSERT(0); }
  void OpDir   (const FermionField &in, FermionField &out, int, int)    { GRID_ASSERT(0); }
  void OpDirAll(const FermionField &in, std::vector<FermionField> &out) { GRID_ASSERT(0); }
};

int main (int argc, char ** argv)
{
  Grid_init(&argc,&argv);

  std::string file = argv[1];

  //////////////////////////////////////////////////////////////////////
  // Parameters
  //////////////////////////////////////////////////////////////////////
  int   Ls   = 32;     // 446307 is Ls 32
  RealD mass = 0.1;
  RealD M5   = 1.8;
  RealD b    = 1.0;    // Shamir
  RealD c5   = 0.0;
  RealD muMin = -1.0;  // required
  RealD fracStart = 0.0, fracEnd = 0.95, fracStep = 0.05;
  int   Nstop = 10, Nk = 20, Nm = 60, MaxIt = 1000;
  RealD resid = 1.0e-5;
  RealD cgTol = 1.0e-10;
  int   cgMaxIt = 50000;
  RealD chebyLo = 0.01, chebyHi = -1.0;
  int   chebyOrder = 0;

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
  optReal("--b", b);
  optReal("--c", c5);
  optReal("--mu-min", muMin);
  optReal("--frac-start", fracStart);
  optReal("--frac-end", fracEnd);
  optReal("--frac-step", fracStep);
  optInt ("--Nstop", Nstop);
  optInt ("--Nk", Nk);
  optInt ("--Nm", Nm);
  optReal("--resid", resid);
  optInt ("--maxit", MaxIt);
  optReal("--cg-tol", cgTol);
  optInt ("--cg-maxit", cgMaxIt);
  optReal("--cheby-lo", chebyLo);
  optReal("--cheby-hi", chebyHi);
  optInt ("--cheby-order", chebyOrder);

  GRID_ASSERT(muMin > 0.0);                 // --mu-min is required
  GRID_ASSERT(fracStep > 0.0);
  GRID_ASSERT(Nstop <= Nk && Nk < Nm);
  GRID_ASSERT(chebyOrder == 0 || chebyOrder >= 2);   // Chebyshev::Init exits for order < 2
  int NTheta = 1 + (int)std::floor( (fracEnd - fracStart)/fracStep + 0.5 );
  RealD fracLast = fracStart + (NTheta-1)*fracStep;
  GRID_ASSERT(fracStart >= 0.0 && fracLast < 1.0);   // PV^dag PV - theta must stay positive definite

  bool physJ = (c5 != 0.0);
  if (physJ) {
    std::cout << GridLogMessage << "WARNING: c = " << c5 << " is not Shamir; J is ImportPhysicalFermionSource"
              << " and H_S is not expected to be Hermitian" << std::endl;
  }

  GridCartesian         * UGrid   = SpaceTimeGrid::makeFourDimGrid(GridDefaultLatt(),
                                                                    GridDefaultSimd(Nd,vComplex::Nsimd()),
                                                                    GridDefaultMpi());
  GridRedBlackCartesian * UrbGrid = SpaceTimeGrid::makeFourDimRedBlackGrid(UGrid);
  GridCartesian         * FGrid   = SpaceTimeGrid::makeFiveDimGrid(Ls,UGrid);
  GridRedBlackCartesian * FrbGrid = SpaceTimeGrid::makeFiveDimRedBlackGrid(Ls,UGrid);

  GridParallelRNG RNG4(UGrid);  RNG4.SeedFixedIntegers(std::vector<int>({1,2,3,4}));
  GridParallelRNG RNG5(FGrid);  RNG5.SeedFixedIntegers(std::vector<int>({5,6,7,8}));

  LatticeGaugeFieldD Umu(UGrid);
  FieldMetaData header;
  NerscIO::readConfiguration(Umu,header,file);

  std::cout << GridLogMessage << "=============== Ls=" << Ls << " M5=" << M5 << " m=" << mass
            << " b=" << b << " c=" << c5 << " mu_min=" << muMin << " ===============" << std::endl;
  MobiusFermionD Ddwf(Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,mass,M5,b,c5);
  MobiusFermionD Dpv (Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,1.0 ,M5,b,c5);

  ConjugateGradient<FermionField> CG(cgTol, cgMaxIt);
  SecularHermOperator HS(Dpv, CG, 0.0, physJ);

  //////////////////////////////////////////////////////////////////////
  // WALLFIT: c from (M - PV) z = c J K^dag z
  //////////////////////////////////////////////////////////////////////
  RealD cWall;
  {
    FermionField z(FGrid), Mz(FGrid), PVz(FGrid), w(FGrid), v(FGrid), k4(UGrid);
    gaussian(RNG5, z);
    Ddwf.M(z, Mz);
    Dpv.M (z, PVz);
    w = Mz - PVz;
    HS.Kdag(z, k4);
    HS.J(k4, v);
    ComplexD cfit = innerProduct(v, w) / norm2(v);
    RealD    res  = std::sqrt(norm2(w - cfit * v) / norm2(w));
    cWall = real(cfit);
    std::cout << GridLogMessage << "WALLFIT c = " << cfit << " (m - 1 = " << mass - 1.0 << ")"
              << " residual " << res << std::endl;
  }
  HS._c = cWall;

  SquaredHermOperator HS2(HS);
  PlainHermOp<FermionField> OpHS(HS);   // test operator: eigenvalues are the signed h

  FermionField src(UGrid);
  gaussian(RNG4, src);

  for (int k = 0; k < NTheta; k++) {
    RealD frac  = fracStart + k*fracStep;
    RealD theta = frac * muMin;
    HS.SetTheta(theta);
    HS._solves = 0;
    RealD t0 = usecond();

    RealD Sbound = 1.0 + std::fabs(cWall) * std::sqrt(muMin) / (muMin - theta);
    RealD sigma  = Sbound * Sbound;
    std::cout << GridLogMessage << "HSFLOW theta " << theta << " frac " << frac
              << " : |S| <= " << Sbound << ", H_S^2 <= " << sigma << std::endl;

    // HERM: Hermiticity of H_S at this theta
    {
      FermionField x(UGrid), y(UGrid), Hx(UGrid), Hy(UGrid);
      gaussian(RNG4, x);
      gaussian(RNG4, y);
      HS.HermOp(x, Hx);
      HS.HermOp(y, Hy);
      ComplexD xHy = innerProduct(x, Hy);
      ComplexD Hxy = innerProduct(Hx, y);
      RealD    rel = abs(xHy - Hxy) / std::sqrt(norm2(x) * norm2(Hy));
      std::cout << GridLogMessage << "HERM theta " << theta << " <x,Hy> " << xHy << " <Hx,y> " << Hxy
                << " relative defect " << rel << std::endl;
    }

    // Lanczos operator: sigma - H_S^2, or a Chebyshev filter of H_S^2
    std::vector<RealD> Coeffs{sigma, -1.0};
    Polynomial<FermionField> Shift(Coeffs);
    FunctionHermOp<FermionField> OpShift(Shift, HS2);
    RealD hi = (chebyHi > 0.0) ? chebyHi : sigma;
    // Chebyshev::Init exits for order < 2; the unused placeholder gets order 2
    Chebyshev<FermionField> Cheby(chebyLo, hi, (chebyOrder > 0) ? chebyOrder : 2);
    FunctionHermOp<FermionField> OpCheby(Cheby, HS2);
    LinearFunction<FermionField> &PolyOp = (chebyOrder > 0) ? (LinearFunction<FermionField> &)OpCheby
                                                            : (LinearFunction<FermionField> &)OpShift;

    ImplicitlyRestartedLanczos<FermionField> IRL(PolyOp, OpHS, Nstop, Nk, Nm, resid, MaxIt);
    std::vector<RealD> eval(Nm);
    std::vector<FermionField> evec(Nm, UGrid);
    int Nconv;
    IRL.calc(eval, evec, src, Nconv);

    std::cout << "HSFLOW " << theta << " : " << eval << std::endl;
    FermionField Hu(UGrid);
    for (int i = 0; i < Nstop; i++) {
      FermionField &u = evec[i];
      u = u * (1.0 / std::sqrt(norm2(u)));
      HS.HermOp(u, Hu);
      RealD h     = real(innerProduct(u, Hu));
      RealD res   = std::sqrt(norm2(Hu - h * u));
      RealD slope = HS.Slope(u);
      std::cout << "HSFLOW " << theta << " : " << h << " " << slope << " " << res << std::endl;
    }
    std::cout << GridLogMessage << "HSFLOW theta " << theta << " frac " << frac << " solves " << HS._solves
              << " time " << (usecond() - t0) * 1.0e-6 << " s" << std::endl;

    // Start the next theta from the lowest modes of this one
    src = evec[0];
    for (int i = 1; i < std::min(3, Nstop); i++) src = src + evec[i];
  }

  std::cout << GridLogMessage << "Done" << std::endl;
  Grid_finalize();
  return 0;
}
