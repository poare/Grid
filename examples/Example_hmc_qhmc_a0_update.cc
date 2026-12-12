/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./examples/Example_hmc_qhmc_a0_update.cc

    Copyright (C) 2026

Author: Patrick Oare

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    See the full license in the file "LICENSE" in the top level distribution
    directory
*************************************************************************************/
/*  END LEGAL */

//
// Quenched HMC with the PVdagM multigrid as a passenger, and the A_0 update of
// the near-null basis before each force solve (Example_qhmc_driver.h has the
// rest, and the parameters):
//
//   Pi_perp A_0 Pi_perp w = Pi_perp dA v,   v -> (v - w)/|v - w|,
//
// with A_0 = A(U at the last update), the operator the basis and the V-cycle
// were built for, and dA = A(U) - A_0.  This is Mode perturbative with
// CorrOperator old in Example_hmc_multigrid_quenched_frontier.cc.
//
// Its own optional parameter:
//   CorrCompare       1: also runs, from the same basis, the A_1 update (A(U) on the left,
//                     the coarse operators rebuilt at U first).  That one solves
//                     Q A(U) Q w = Q dA v, the projection of the exact equation
//                     A(U)(v - w) = A(U_last) v, so it differs from the A_0 update only by
//                     the term dA w the A_0 update drops.  QHMC-COMPARE logs the principal
//                     angles between the three spans; the run continues from the A_0
//                     update.  QHMC-CORRECT then also logs kappa = |Q dA w|/|Q dA v| per
//                     batch, the dropped term relative to the kept one.  Needs
//                     CorrProjectEnds 0, CorrBlockProject 0, CorrOrthonormalize 0.  0: off
//
// QHMC-COMPARE: from the basis V0, the A_0 update gives V1 and the A_1 update gives
// Vex.  The principal angles theta_i between two spans: cos theta_i are the singular
// values of Lx^{-1} Cxy Ly^{-dag}, with Cxy = X^dag Y and X^dag X = Lx Lx^dag
// (Cholesky), that is of Qx^dag Qy for orthonormal bases Qx = X Lx^{-dag},
// Qy = Y Ly^{-dag}.  It logs
//   tan_1, tan_ex  rms over i of tan theta_i between span(V0) and span(V1), span(Vex):
//                  how far each update moves the span
//   sin_gap        rms of sin theta_i between span(V1) and span(Vex)
//   eta            sin_gap / (rms of sin theta_i between span(V0) and span(Vex)): the
//                  fraction of the A_1 motion that the A_0 update gets wrong
// V0 is kept in double and V1 in single precision, 1.5 NBASIS fine fields on top of
// the basis.  The run continues from V1, rounded to single precision.  The extra
// time is kept out of update_seconds.
//
#include "Example_qhmc_driver.h"

using namespace std;
using namespace Grid;

int main (int argc, char ** argv)
{
  Grid_init(&argc,&argv);

  QHMCParams   P;
  QHMCOptional O;
  O.extra.push_back({"CorrCompare",&O.CorrCompare});
  if ( !ReadQHMCParams(argc,argv,P,O) ) { Grid_finalize(); return 0; }
  GRID_ASSERT( O.CorrCompare>=0 && O.CorrCompare<=1
               && (!O.CorrCompare || (O.CorrProjectEnds==0 && !O.CorrBlockProject && !O.CorrOrthonormalize)) );
  std::cout << GridLogMessage << "QHMC-UPDATE A0" << std::endl;

  QHMCDriver D(P,O);
  typedef QHMCDriver::Coarsening_t Coarsening_t;

  auto CompareUpdates = [&](int traj,int step) -> RealD
  {
    std::vector<LatticeFermionD> &V = D.Coarsening.rawNull;
    RealD t_all = -usecond();
    auto Column = [&](Eigen::MatrixXcd &C,std::vector<LatticeFermionD> &X,const LatticeFermionD &y,int j) {
      std::vector<const LatticeFermionD *> Xp;
      for(auto &x : X) Xp.push_back(&x);
      std::vector<ComplexD> ip;
      innerProductMulti(ip,Xp,y);   // ip[i] = <X_i, y>
      for(int i=0;i<NBASIS;i++) C(i,j) = ip[i];
    };
    auto Overlap = [&](std::vector<LatticeFermionD> &X,std::vector<LatticeFermionD> &Y) {   // C(i,j) = <X_i, Y_j>
      Eigen::MatrixXcd C(NBASIS,NBASIS);
      for(int j=0;j<NBASIS;j++) Column(C,X,Y[j],j);
      return C;
    };
    auto Cosines = [&](const Eigen::MatrixXcd &Gx,const Eigen::MatrixXcd &Gy,const Eigen::MatrixXcd &Cxy) {
      Eigen::LLT<Eigen::MatrixXcd> Lx(Gx), Ly(Gy);
      GRID_ASSERT( Lx.info()==Eigen::Success && Ly.info()==Eigen::Success );
      Eigen::MatrixXcd M = Lx.matrixL().solve(Cxy);                    // Lx^{-1} Cxy
      M = Ly.matrixL().solve(M.adjoint()).adjoint();                   // (Ly^{-1} M^dag)^dag = M Ly^{-dag}
      Eigen::JacobiSVD<Eigen::MatrixXcd> svd(M);
      std::vector<RealD> c(NBASIS);
      for(int i=0;i<NBASIS;i++) c[i] = std::min(svd.singularValues()(i),1.0);
      return c;
    };
    auto Sines = [](std::vector<RealD> c) { for(auto &x : c) x = std::sqrt(1.0-x*x);   return c; };
    auto Tans  = [](std::vector<RealD> c) { for(auto &x : c) x = std::sqrt(1.0-x*x)/x; return c; };
    auto Rms   = [](const std::vector<RealD> &x) { RealD s = 0.0; for(auto y : x) s += y*y; return std::sqrt(s/x.size()); };

    std::vector<LatticeFermionD> V0 = V;
    Eigen::MatrixXcd G00 = Overlap(V0,V0);
    RealD t_first = -usecond();
    RealD steps = D.PerturbativeBasisUpdate(traj,step,true,false);    // the A_0 update: V = V1
    t_first += usecond();
    RealD resid_first = D.t_corr_resid;
    Eigen::MatrixXcd G11 = Overlap(V,V), C01 = Overlap(V0,V);
    std::vector<LatticeFermionF> V1(NBASIS,LatticeFermionF(D.FGridsF.FGridF));
    for(int b=0;b<NBASIS;b++) precisionChange(V1[b],V[b]);
    V = V0;
    D.corr_tag = "-EX";
    D.PerturbativeBasisUpdate(traj,step,false,true);                  // the A_1 update: V = Vex
    D.corr_tag = "";
    Eigen::MatrixXcd Gee = Overlap(V,V), C0e = Overlap(V0,V), Ce1(NBASIS,NBASIS);
    V0.clear();
    LatticeFermionD tmp(D.FGrid);
    for(int j=0;j<NBASIS;j++){ precisionChange(tmp,V1[j]); Column(Ce1,V,tmp,j); }   // Ce1(i,j) = <Vex_i, V1_j>
    for(int b=0;b<NBASIS;b++) precisionChange(V[b],V1[b]);                         // continue from V1
    std::vector<RealD> c01 = Cosines(G00,G11,C01), c0e = Cosines(G00,Gee,C0e), ce1 = Cosines(Gee,G11,Ce1);
    std::vector<RealD> tan1 = Tans(c01), tanex = Tans(c0e), gap = Sines(ce1);
    t_all += usecond();
    D.t_compare = t_all - t_first;
    D.t_corr_resid = resid_first;
    std::cout << GridLogMessage << "QHMC-COMPARE traj " << traj << " step " << step
              << " tan_1 " << Rms(tan1) << " tan_ex " << Rms(tanex) << " sin_gap " << Rms(gap)
              << " eta " << Rms(gap)/Rms(Sines(c0e)) << " seconds " << D.t_compare/1.0e6
              << " tan_1_list " << BasisList(tan1) << " tan_ex_list " << BasisList(tanex)
              << " sin_gap_list " << BasisList(gap) << std::endl;
    return steps;
  };

  QHMCDriver::Update_t Update = [&](int traj,int step) -> RealD {
    if ( O.CorrCompare ) return CompareUpdates(traj,step);
    return D.PerturbativeBasisUpdate(traj,step,true,false);
  };

  D.Setup();
  D.Run(Update);
  Grid_finalize();
}
