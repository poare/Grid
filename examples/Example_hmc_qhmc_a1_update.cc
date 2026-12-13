/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./examples/Example_hmc_qhmc_a1_update.cc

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
// Quenched HMC with the PVdagM multigrid as a passenger, and the A_1 update of
// the near-null basis before each force solve (Example_qhmc_driver.h has the
// rest, and the parameters):
//
//   Pi_perp A_1 Pi_perp w = Pi_perp dA v,   v -> (v - w)/|v - w|,
//
// with A_1 = A(U), A_0 = A(U at the last update) and dA = A_1 - A_0: the same
// source as the A_0 update, inverted with the new operator.  It is the A_0
// series (1 + A_0^{-1} dA)^{-1} summed.  The V-cycle keeps the old basis but its
// coarse operators are rebuilt at U first (QHMC-CORR-RECOARSEN), so the coarse
// correction is exact for A_1 on the old span; then the usual rebuild after the
// update gives the force solve its coarse operators on the new basis.  Two
// rebuilds per MD step.  This is Mode perturbative with CorrOperator new and
// CorrRecoarsen 1 in Example_hmc_multigrid_quenched_frontier.cc.
//
// The block SVD cut (CutExtra = p > 0, optional): the driver carries n = NBASIS + p
// raw vectors V, the NBASIS of the setup and p more made the same way at the start
// (BasisTestVectors, 3 rounds, own RNG; QHMC-CUT-EXTRA).  The update, Pi_perp, the
// kick, the restore on a rejected trajectory and the diagnostics act on V.  Before
// each rebuild, on each block b,
//
//   G_b = V_b^dag V_b = sum_k sigma_k^2 g_k g_k^dag,   sigma_1 >= ... >= sigma_n,
//   S_b = span{V_b g_k : k <= NBASIS},                the top-NBASIS singular subspace,
//   u_k|_b = Pi_{S_b} v_k|_b = sum_j (Gk Gk^dag)_{jk} V_j|_b,   k = 1 .. NBASIS,
//
// with Gk = [g_1 .. g_NBASIS] (n x NBASIS) and v_k the first NBASIS raw vectors;
// the u_k are the coarsening's rawNull.  The coarse space depends only on each
// block's span, S_b.  The coarse-coarse level's basis is the coarse image of
// rawNull, P^dag u_k = P^dag v_k, the images of the raw near-null vectors.  Two
// earlier choices failed: u_k|_b = V_b g_k / sigma_k (6163379) is
// block-orthonormal, so it projects to e_k on every block, and
// PVdagMMultiGridCoarsening's GramGuard rejects that as a leak.  u_k|_b = V_b g_k
// (6165518) puts the k-th singular direction of each block, unrelated from block
// to block, into u_k, so its coarse image is scrambled across the coarse lattice
// and the coarse solve took 69 steps instead of 13.  A combination of the u_k
// that is small on b lies in S_b, so block orthonormalization cannot amplify a
// direction outside it.  The p smallest directions of each block are dropped; V
// itself is never changed by the cut.  The plain SVD of V_b, not of the
// column-normalised C_b of the diagnostics, so a vector nearly absent from b
// carries little weight there.  The cut is skipped when V has not moved since the
// last one (the update's recoarsen).  QHMC-CUT, over blocks:
//   keep_ratio  quantiles (p0 p10 p50) of sigma_NBASIS^2 / sigma_1^2, 1/kappa_b^2 of
//               the coarse space used
//   dropped     quantiles (p50 p90 p100) of sum_{k>NBASIS} sigma_k^2 / sum_k sigma_k^2
//   lmin_raw    quantiles (p0 p10 p50) of lambda_min(C_b) of the raw n vectors
//   below_<tau> blocks with an eigenvalue of C_b below tau, and beyond_<tau> those
//               with more than p of them (what the cut cannot remove), tau = 1e-6,
//               1e-5, 1e-4
// (NBASIS + p) must be a multiple of CorrNrhs.  CutExtra 0: the A_1 driver as before.
//
#include "Example_qhmc_driver.h"

using namespace std;
using namespace Grid;

int main (int argc, char ** argv)
{
  Grid_init(&argc,&argv);

  QHMCParams   P;
  QHMCOptional O;
  int CutExtra = 0;
  O.extra.push_back({"CutExtra",&CutExtra});
  if ( !ReadQHMCParams(argc,argv,P,O) ) { Grid_finalize(); return 0; }
  GRID_ASSERT( CutExtra>=0 && (NBASIS+CutExtra)%P.CorrNrhs==0 );
  std::cout << GridLogMessage << "QHMC-UPDATE A1" << std::endl;

  QHMCDriver D(P,O);

  QHMCDriver::Update_t Update = [&](int traj,int step) -> RealD {
    return D.PerturbativeBasisUpdate(traj,step,false,true);
  };

  // The block SVD cut
  std::vector<LatticeFermionD> Vraw;   // the raw basis, NBASIS + CutExtra vectors
  GridCartesian *CutGrid = CutExtra ? BasisBlockGrid(D.FGrid,D.CGrids.Coarse5d) : nullptr;
  auto BlockCut = [&]() {
    if ( !D.basis_moved ) {
      std::cout << GridLogMessage << "QHMC-CUT traj " << D.cur_traj << " step " << D.cur_step << " skipped 1" << std::endl;
      return;
    }
    const int n = Vraw.size(), m = NBASIS, nloc = CutGrid->lSites();
    const std::vector<RealD> taus({1.0e-6,1.0e-5,1.0e-4});
    RealD t_all = -usecond(), t_gram = -usecond();
    std::vector<RealD> lmin, kappa, deff, pres, gmean, logspec, glspec;
    std::vector<std::vector<RealD> > rank;
    std::vector<Eigen::MatrixXcd> Gb;
    BasisBlockGram<LatticeFermionD>(Vraw,D.FGrid,CutGrid,lmin,kappa,deff,pres,gmean,taus,rank,logspec,glspec,&Gb);
    t_gram += usecond();
    // c_b(j,k) = (Gk Gk^dag)_{jk}, k < m: the projector onto the top m eigenvectors of G_b
    RealD t_eig = -usecond();
    std::vector<Eigen::MatrixXcd> Cb(nloc);
    std::vector<RealD> keep(nloc), drop(nloc);
    for(int b=0;b<nloc;b++){
      Eigen::MatrixXcd G = 0.5*(Gb[b] + Gb[b].adjoint());
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(G);   // ascending
      Eigen::VectorXd s2 = es.eigenvalues();
      GRID_ASSERT( s2(n-m) > 0.0 );
      const Eigen::MatrixXcd Gk = es.eigenvectors().rightCols(m);
      Cb[b] = Gk * Gk.topRows(m).adjoint();
      keep[b] = s2(n-m)/s2(n-1);
      drop[b] = std::max(s2.head(n-m).sum(),0.0)/s2.sum();
    }
    Gb.clear(); Gb.shrink_to_fit();
    t_eig += usecond();
    // u_k = sum_j c_b(j,k) V_j = Pi_S v_k on each block
    RealD t_form = -usecond();
    LatticeComplexD coef(CutGrid);
    std::vector<ComplexD> x(nloc);
    std::vector<LatticeFermionD> &U = D.Coarsening.rawNull;
    for(int k=0;k<m;k++){
      U[k] = Zero();
      for(int j=0;j<n;j++){
        for(int b=0;b<nloc;b++) x[b] = ComplexD(Cb[b](j,k).real(),Cb[b](j,k).imag());
        BasisBlockUpload(x,coef);
        blockZAXPY(U[k],coef,Vraw[j],U[k]);
      }
    }
    t_form += usecond();
    D.basis_moved = false;
    // The log line
    std::vector<RealD> keep_all, drop_all;
    BasisBlockGather(CutGrid,keep,keep_all);
    BasisBlockGather(CutGrid,drop,drop_all);
    std::ostringstream counts;
    for(int t=0;t<(int)taus.size();t++){
      int below = 0, beyond = 0;
      for(auto r : rank[t]){ const int c = n - (int)std::lround(r); below += (c>0); beyond += (c>CutExtra); }
      counts << " below_" << taus[t] << " " << below << " beyond_" << taus[t] << " " << beyond;
    }
    t_all = (t_all+usecond())/1.0e6;
    std::cout << GridLogMessage << "QHMC-CUT traj " << D.cur_traj << " step " << D.cur_step << " skipped 0"
              << " n " << n << " kept " << m << " blocks " << keep_all.size()
              << " keep_ratio " << BasisList(BasisQuantiles(keep_all,{0.0,0.1,0.5}))
              << " dropped " << BasisList(BasisQuantiles(drop_all,{0.5,0.9,1.0}))
              << " lmin_raw " << BasisList(BasisQuantiles(lmin,{0.0,0.1,0.5}))
              << counts.str() << " seconds " << t_all << " gram " << t_gram/1.0e6
              << " eig " << t_eig/1.0e6 << " form " << t_form/1.0e6 << std::endl;
  };
  if ( CutExtra ) {
    D.PostSubspace = [&]() {
      RealD t = -usecond();
      GridParallelRNG RNGextra(D.FGrid);
      RNGextra.SeedFixedIntegers({29,30,31,32});
      std::vector<LatticeFermionD> extra(CutExtra,D.FGrid);
      BasisTestVectors<LatticeFermionD,LatticeFermionD>(extra,std::vector<int>({3}),D.PVdagM,D.FGrid,RNGextra);
      Vraw = D.Coarsening.rawNull;
      for(auto &e : extra) Vraw.push_back(e*std::pow(norm2(e),-0.5));
      D.Basis = &Vraw;
      D.Diag.Basis = &Vraw;
      D.basis_moved = true;
      std::cout << GridLogMessage << "QHMC-CUT-EXTRA n " << CutExtra << " seconds " << (t+usecond())/1.0e6 << std::endl;
    };
    D.PreRebuild = BlockCut;
  }

  D.Setup();
  D.Run(Update);
  Grid_finalize();
}
