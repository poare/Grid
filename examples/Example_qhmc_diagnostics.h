/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./examples/Example_qhmc_diagnostics.h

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
#pragma once

//
// The basis diagnostics of the quenched-HMC basis-update drivers
// (Example_qhmc_driver.h, Example_hmc_qhmc_a0_update.cc, Example_hmc_qhmc_a1_update.cc).
// Moved out of Example_hmc_multigrid_quenched_frontier.cc, which keeps the
// original and the modes these drivers dropped (refresh and its twin and
// rolling-reference diagnostics, vcycle, frozen, recoarsen, control).  The log
// lines are unchanged.
//
// Basis diagnostics (DiagEvery > 0), one QHMC-DIAG line and QHMC-DIAG-LIST
// lines per call, on the raw basis and the coarsening built from it:
//   rnorm, rq     ||A v||/||v|| (residual norm) and |<v|A v>|/|v|^2 (nulliness, the
//                 Rayleigh quotient) of the basis vectors; on QHMC-DIAG-LIST also
//                 rq_re, rq_im, the complex <v|A v>/|v|^2
//   ritz          the Rayleigh quotients of span(V) (eigenvalues of (V^dag V)^{-1}
//                 V^dag A V): mean, min, max of their moduli; on QHMC-DIAG-LIST
//                 ritz_re, ritz_im, sorted by modulus
//   gsrq          |<u|A u>| for the basis u after modified Gram-Schmidt in index order
//                 (the per-vector nulliness of the orthonormalized basis); on
//                 QHMC-DIAG-LIST also gsrq_re, gsrq_im, in basis order
//   sin2, cos     principal angles to the reference (the starting basis):
//                 mean sin^2, smallest cosine, cosines above 0.99 and 0.9
//   ref_loc/glob  ||(1 - P P^dag) w||/||w|| and ||Q w||/||w|| for the
//                 reference vectors w, P the current block prolongator
// and, from the hand-off notes/mg-hmc-peter/BasisColinearityDiagnostic_Handoff.md:
//   QHMC-DIAG-TEST  section 3.1, one line per depth in DiagTestRounds: DiagTest
//                 test vectors t made from fresh noise as the setup makes its
//                 basis, with that many rounds, against the current coarsening:
//                 defect ||(1 - P P^dag) t||^2/||t||^2, adefect (the same
//                 with A applied), glob ||Q t||^2/||t||^2, rnorm ||A t||/||t||,
//                 and the per-block defect as quantiles over the blocks
//   QHMC-DIAG-PREV  the same vectors against the coarsening of the last update,
//                 measured before the update: the gain from this update.
//                 DiagTestRegen 1 makes the vectors at the field of each
//                 diagnostic, before the update
//   QHMC-DIAG-GRAM  section 3.2 (DiagBlockGram 1): per-block spectrum of the
//                 column-normalised Gram of the raw basis, as quantiles over blocks,
//                 with gmean = (det C_b)^{1/N} and the numerical ranks at 1e-2,
//                 1e-3, 1e-4; QHMC-DIAG-GRAM-SPEC the typical sorted spectrum,
//                 exp of the mean over blocks of log lambda_k
//   QHMC-DIAG-BNUL  (DiagBlockNul 1): ||A v_i||_b/||v_i||_b, the nulliness of each
//                 basis vector measured on each block (A on the whole vector): per
//                 block the min, median and max over the vectors, as quantiles over
//                 blocks, the counts of vectors below 0.02, 0.05, 0.1, and the
//                 typical sorted local spectrum
//   QHMC-CR         (DiagCR > 0): compatible relaxation, the solver's fine smoother
//                 on A e = 0 with (1 - P P^dag) after each sweep, from DiagCRVectors
//                 noise vectors: ||e_k||/||e_{k-1}|| and ||A e_k||/||A e_{k-1}|| per sweep
// Uses A (not the counted operator), so update_matvecs is unchanged.
// Device memory: the reference is one fp32 field per basis vector, the
// test vectors DiagTest x (number of depths) fp32 fields and DiagTest fp64
// fields while they are made, the chunks of the projections 2 x 10 fp64
// fields more while they run.
//
// QHMC-COARSE-EIG (DiagCoarseEig > 0): the eigenvalues of the coarse operator
// A_c = P^dag A P with the smallest real part, by Krylov-Schur (EvalReSmall) at
// Nrhs 1 on A_c alone, with no preconditioner.  For each eigenvector u, normalized:
//   lam_re, lam_im  <u|A_c|u>
//   resid           ||A_c u - <u|A_c|u> u||
//   cc              ||P_2 P_2^dag u||^2, the part of u the coarse-coarse space holds
//   pr              participation ratio over the coarse sites, (sum_x n_x)^2/(V sum_x n_x^2)
//                   with n_x = |u_x|^2 and V the number of coarse sites: 1 if u is
//                   spread evenly, 1/V if it sits on one site
//   rnorm           ||A P u||/||P u|| at the fine level.  Always >= |lambda|, since
//                   P^dag A P u = lambda u; much larger means A P u lies mostly outside
//                   range(P), so lambda is small only because of the projection
// QHMC-COARSE-EIG-LOC, for the first two eigenvectors: where P u lives.  Its weight
// per block, w_b = ||P u||_b^2/||P u||^2, for the ten blocks with the largest w_b,
// as block coordinate:w_b:lmin_b:lrank_b, with lmin_b the smallest eigenvalue of that
// block's normalized Gram matrix of the raw basis (as on QHMC-DIAG-GRAM) and lrank_b
// the fraction of blocks with a smaller one (0: the most nearly dependent block).
// Also w_top10, the sum of those ten weights, and w_lmin10 and w_lmin100, the weight
// of P u on the 10 and 100 blocks with the smallest lmin.
// QHMC-COARSE-EIG-INV (DiagCoarseEigInverse > 0): inverse iteration at the fine level
// from the first two coarse eigenvectors, to tell a fine near-zero mode from one the
// projection makes.  x_0 = P u/||P u||, x_{i+1} = A^{-1} x_i/||A^{-1} x_i||, with A^{-1}
// the MG force solver (its own tolerance), DiagCoarseEigInverse steps.  Per step and vector:
//   rnorm       ||A x_i||, the fine nulliness of x_i in the norm of rnorm on QHMC-COARSE-EIG
//   rq          <x_i|A|x_i>
//   ovl         |<x_0|x_i>|
//   inP         ||P P^dag x_i||^2, the part of x_i in range(P)
//   w_clu       the weight of x_i on the ten blocks where P u is largest (w_top10 of LOC)
//   pr_blk      participation ratio of x_i over blocks, as pr over coarse sites
//   solve_res   ||x_{i-1} - A y||/||x_{i-1}||, y the solver's answer; the step means
//               nothing where this is not small
// A fine low mode near P u: rnorm falls well below the basis vectors' own (rnorm on
// QHMC-DIAG-TEST) and x_i stays on the cluster (w_clu near w_top10).  No such mode:
// rnorm stalls near the basis level and x_i spreads out (w_clu and ovl fall, pr_blk
// rises).  Inverse iteration on a non-normal A can move non-monotonically for a few steps.
// QHMC-COARSE-EIG-UPD and QHMC-COARSE-EIG-LOC-UPD (DiagCorrCoarseEig 1): the same, for the
// coarse operator the A_1 update's V-cycle uses, P^dag A_1 P on the basis before the
// update (after QHMC-CORR-RECOARSEN), on a DiagEvery step.  Set against QHMC-COARSE-EIG
// of the same step (P'^dag A_1 P', after the update): if the update's operator reaches
// a small eigenvalue first, its coarse correction can push P u into every w.
// QHMC-CORR-CLU (DiagCorrCluster 1): where each update correction w_i (as added,
// v_i -> (v_i - w_i)/|v_i - w_i|) and each basis vector v_i before it sit, relative
// to the first two coarse eigenvectors CoarseEig kept last (src: COARSE-EIG or
// COARSE-EIG-UPD, and its step).  For eigenvector k = 0, 1 and every i:
//   w_clu<k>   ||w_i||^2 on the ten blocks where P u_k is largest, over ||w_i||^2
//   v_clu<k>   the same for v_i
//   w_cos<k>   |<P u_k, w_i>|/(||P u_k|| ||w_i||)
// as lists over i and means; base is the w_clu of a vector spread evenly, 10/blocks.
// Every w_i with w_clu well above v_clu and above base, and w_cos large and similar
// across i: the update pushes all vectors along the same local profile (P u) on the
// clusters.  w_clu near v_clu: it does not single the clusters out.  No solves; two
// block norms and two inner products per vector, kept out of update_seconds.
// QHMC-RSPLIT (DiagResidSplit 1): where the basis residuals r_i = A v_i lie, on every
// DiagEvery step after the rebuild.  P is the block-orthonormal prolongator of the current
// coarsening and Pi_V the orthogonal projector onto span(V); span(V) lies inside range(P),
// so r_i splits into three orthogonal parts, whose shares of ||r_i||^2 are
//   fspan      ||Pi_V r_i||^2                 inside span(V)
//   fblk       ||(P P^dag - Pi_V) r_i||^2     inside range(P), outside span(V)
//   fout       ||(1 - P P^dag) r_i||^2        outside range(P), left to the smoother
// with fspan + fblk + fout = 1.  P^dag r_i = A_c P^dag v_i is the coarse residual of v_i's own
// coarse vector, so fspan + fblk is the part of r_i the coarse operator sees.  The update
// controls A_c only along the n coarse vectors P^dag v_i; a localized coarse eigenvector is
// mostly outside their span.  With e_i = (P P^dag - Pi_V) r_i, per block b:
//   rblk_b     sum_i ||e_i||_b^2 / sum_i ||r_i||_b^2, the blocked-complement share there
//   we_b       sum_i ||e_i||_b^2 / sum_i ||e_i||^2, where e lives
// reported as rblk quantiles over blocks, e_top10 (the we of its own ten largest blocks),
// the ten largest rblk_b and we_b with their block coordinates, and, once CoarseEig has kept
// the first two coarse eigenvectors (any DiagCoarseEig step), e_clu<k>, the we on the ten
// blocks where P u_k is largest, and rblk_clu<k>, the mean rblk_b over them (src as on
// QHMC-CORR-CLU; base 10/blocks).  e_clu and rblk_clu rising on the cluster a step before
// lambda_min falls: the coarse-visible residual the update leaves piles up there.  fblk flat
// while fout carries the growth of rnorm: the residual growth is the smoother's, and the
// coarse failure comes from how the block pieces of V rotate, not from what is left in
// range(P).  Only for the coarsening's own raw basis (no CutExtra), where span(V) is inside
// range(P).  n applications of A, n span projections and 2n block norms; no solves.
// QHMC-COARSE-HERM (DiagCoarseHerm 1): for the first two coarse eigenvectors, what sets the
// sign of Re lambda.  P is block orthonormal, so for A_c u = lambda u with |u| = 1 and x = P u,
// |x| = 1 and <x|A|x> = u^dag A_c u = lambda exactly: Re lambda < 0 needs a unit x in range(P)
// with Re <x|A|x> < 0, a negative direction of the Hermitian part H = (A + A^dag)/2 inside
// range(P).  With A = PV^dag M,
//   <x|A|x> = <PV x|M x> = ||PV x||^2 + <PV x|(M - PV) x>,
// a part that is never negative and a cross term that can be (M - PV is the mass term, linear
// in m - 1).  Per eigenvector:
//   pnorm2      ||P u||^2, 1 when P is orthonormal (the identity above needs it)
//   pv2         ||PV x||^2
//   cr_re/_im   <PV x|(M - PV) x>; pv2 + cr = lam to the eigenvector's accuracy
//   dm2         ||(M - PV) x||^2, so |cr| <= sqrt(pv2 dm2)
// QHMC-COARSE-HERM-BASIS: pv2 and cr_re of the normalized basis vectors, for scale.  A large
// pv2 keeps Re lambda positive however the cross term falls; a basis of good null vectors
// has small pv2 and leaves the cross term to decide.
// The cluster: the coarse operator has no adjoint (its Mdag is M), so lambda_min of
// H_c = (A_c + A_c^dag)/2 over the whole coarse space is out of reach without fine
// applications.  Instead A_c is compressed onto the nbasis coarse unit vectors of each of
// the ten blocks where P u is largest (LOC's top ten): Mcl = E^dag A_c E, n = 10 nbasis,
// built column by column from n coarse applications.  The compression of H_c is the
// Hermitian part of Mcl, so by interlacing
//   hmin   lambda_min((Mcl + Mcl^dag)/2) >= lambda_min(H_c),
// and hmin < 0 proves H_c, hence H on range(P), has a negative direction on the cluster,
// whatever lambda does.  hmin1 is the same for the top block alone (nbasis x nbasis);
// lcl and lcl1 the eigenvalue of smallest real part of Mcl and of its top block; wcl the
// weight of u on the cluster and rqcl = uc^dag Mcl uc/wcl the part of lambda the cluster
// carries by itself (uc: u on the cluster).  hmin < 0 while lambda > 0: the negative
// direction is there before the crossing and non-normality hides it.  hmin > 0 down to the
// crossing step: the cluster's Hermitian part turns indefinite as lambda falls.  n coarse
// applications and 10 n site reads per eigenvector.  The coarse grid at Nrhs 1 carries the
// rhs dimension (extent 1) ahead of the block grid's; the cluster is skipped when the rest
// differ in shape, and the split when the driver gave no M and PV.
// The Krylov-Schur run uses Nk = 3 DiagCoarseEig, Nm = 6 DiagCoarseEig, at most
// DiagCoarseEigRestarts restarts and tolerance DiagCoarseEigTol relative to the largest
// eigenvalue; with DiagCoarseEigHarmonic 1, harmonic Ritz values with shift 0 and the
// smallest |lambda| kept.  ritz_est is its Ritz estimate per eigenvalue, and nconv the
// number of them below the tolerance: lam and u are eigenpairs only where resid << |lam|.
// The caller's Nrhs is restored by the next solver's SetNrhs.  CoarseEigInverse runs
// inside a live Solver and must not call SetNrhs.
//

NAMESPACE_BEGIN(Grid);

struct QHMCDiagSettings {
  int DiagEvery = 0, DiagTest = 10, DiagTestRegen = 0, DiagReference = 1;
  std::vector<int> DiagTestRounds = {3};
  int DiagBlockGram = 0, DiagBlockNul = 0, DiagCR = 0, DiagCRVectors = 2;
  int DiagCoarseEig = 0, DiagCoarseEigRestarts = 40, DiagCoarseEigHarmonic = 0, DiagCoarseEigInverse = 0;
  RealD DiagCoarseEigTol = 1.0e-6;
  int DiagCorrCluster = 0;
  int DiagResidSplit = 0;
  int DiagCoarseHerm = 0;
};

template<class Coarsening_t,class Op_t>
class QHMCDiagnostics {
public:
  typedef typename Coarsening_t::CoarseVector       CVec;
  typedef typename Coarsening_t::CoarseCoarseVector CCVec;

  const QHMCDiagSettings S;
  Coarsening_t   &Coarsening;
  Op_t           &PVdagM;
  GridCartesian  *FGrid;
  MGCoarseGrids  &CGrids;
  MGFineGridsF   &FGridsF;

  GridParallelRNG RNGtest;                      // diagnostic test vectors only
  GridParallelRNG RNGcr;                        // compatible relaxation only
  std::vector<LatticeFermionF> DiagRef;         // the reference basis (DiagReference 1: the starting basis)
  std::vector<LatticeFermionF> DiagT;           // DiagTest vectors per depth, depth-major
  bool DiagTFresh = false;                      // made at this field, before an update, not yet measured after it
  Eigen::MatrixXcd DiagGW;                      // the reference's Gram
  std::vector<Eigen::MatrixXcd> DiagGramKeep;   // per-block Grams of the basis at the last QHMC-DIAG-GRAM
  const int DiagChunk = 10;
  GridCartesian *BlockGrid;
  std::vector<LatticeFermionD> *Basis;          // the basis diagnosed: the coarsening's raw basis, or a driver's own raw set
  std::vector<LatticeFermionD> CoarseLow;          // P u/||P u|| of the first two coarse eigenvectors (DiagCoarseEigInverse)
  std::vector<std::vector<int64_t> > CoarseLowTop; // their ten largest blocks
  std::string CoarseLowTag = "";                   // the CoarseEig call that kept them (QHMC-CORR-CLU src)
  int CoarseLowStep = -1;
  std::vector<std::vector<RealD> > CluW, CluV, CluCos;  // QHMC-CORR-CLU, [k][i]
  // M and PV of A = PV^dag M at the current field, for QHMC-COARSE-HERM; set by the driver
  std::function<void(const LatticeFermionD &,LatticeFermionD &)> ApplyM, ApplyPV;

  QHMCDiagnostics(const QHMCDiagSettings &s,Coarsening_t &C,Op_t &A,GridCartesian *fgrid,MGCoarseGrids &cgrids,MGFineGridsF &fgridsf)
    : S(s), Coarsening(C), PVdagM(A), FGrid(fgrid), CGrids(cgrids), FGridsF(fgridsf), RNGtest(fgrid), RNGcr(fgrid),
      BlockGrid(s.DiagEvery ? BasisBlockGrid(fgrid,cgrids.Coarse5d) : nullptr), Basis(&C.rawNull)
  {
    RNGtest.SeedFixedIntegers({17,18,19,20});
    RNGcr.SeedFixedIntegers({21,22,23,24});
  }

  bool DiagStep(int step) const { return S.DiagEvery && step%S.DiagEvery==0; }

  // The starting basis as the reference (DiagReference 1)
  void TakeReference(void)
  {
    if ( !(S.DiagEvery && S.DiagReference==1) ) return;
    const int n = Basis->size();
    DiagRef.assign(n,LatticeFermionF(FGridsF.FGridF));
    for(int b=0;b<n;b++) precisionChange(DiagRef[b],(*Basis)[b]);
    DiagGW = BasisCrossGram(*Basis,*Basis);
  }

  // tag is appended to the log tags: "" after a rebuild, "-UPD" for the A_1 update's V-cycle
  void CoarseEig(int traj,int step,const std::string &tag = "")
  {
    RealD t_ce = -usecond();
    const int nev = S.DiagCoarseEig, nk = 3*S.DiagCoarseEig, nm = 6*S.DiagCoarseEig, restarts = S.DiagCoarseEigRestarts;
    const RealD tol = S.DiagCoarseEigTol;
    Coarsening.SetNrhs(1);
    GridBase *cg = Coarsening.CMrhs;
    NonHermitianLinearOperator<typename Coarsening_t::CoarseOperator,CVec> LinOpC(Coarsening.CoarseOpPV);
    KrylovSchur<CVec> KS(LinOpC,cg,tol,S.DiagCoarseEigHarmonic ? EvalNormSmall : EvalReSmall);
    CVec v0(cg);
    GridParallelRNG eRNG(cg); eRNG.SeedFixedIntegers(std::vector<int>({31,32,33,34}));
    gaussian(eRNG,v0);
    ComplexD shift0(0.0,0.0);
    if ( S.DiagCoarseEigHarmonic ) KS(v0,restarts,nm,nk,nev,&shift0);
    else                           KS(v0,restarts,nm,nk,nev);
    const int nconv = KS.converged();
    std::vector<CVec> U = KS.getEvecs();
    std::vector<RealD> ritz = KS.getRitzEstimates();
    const int n = std::min(nev,(int)U.size());
    ritz.resize(n);
    std::vector<RealD> lre(n), lim(n), res(n), ccf(n), pr(n), rn(n);
    CVec u(cg), Au(cg), pu(cg);
    std::vector<CCVec> cc(1,Coarsening.Grids.CoarseCoarse5d);
    std::vector<LatticeFermionD> Pu(1,FGrid), APu(1,FGrid);
    const RealD V = cg->gSites();
    // The block Gram of the raw basis, for lmin per block
    std::vector<RealD> lmin, kappa, deff, pres, gmean, logspec, glspec;
    std::vector<std::vector<RealD> > grank;
    BasisBlockGram<LatticeFermionD>(*Basis,FGrid,BlockGrid,lmin,kappa,deff,pres,gmean,
                                    std::vector<RealD>({1.0e-2}),grank,logspec,glspec);
    std::vector<int64_t> byl(lmin.size());
    for(size_t b=0;b<byl.size();b++) byl[b] = b;
    std::sort(byl.begin(),byl.end(),[&](int64_t a,int64_t b){ return lmin[a] < lmin[b]; });
    std::vector<RealD> lrank(lmin.size());
    for(size_t r=0;r<byl.size();r++) lrank[byl[r]] = RealD(r)/byl.size();
    LatticeComplexD ipb(BlockGrid);
    std::vector<ComplexD> locb;
    std::vector<RealD> wloc, w;
    const bool keep = S.DiagCoarseEigInverse || S.DiagCorrCluster || S.DiagResidSplit;
    if ( keep ) { CoarseLow.clear(); CoarseLowTop.clear(); CoarseLowTag = "COARSE-EIG"+tag; CoarseLowStep = step; }
    if ( S.DiagCoarseHerm ) CoarseHermBasis(traj,step,tag);
    for(int k=0;k<n;k++){
      u = U[k];
      u = u*(1.0/std::sqrt(norm2(u)));
      LinOpC.Op(u,Au);
      ComplexD lam = innerProduct(u,Au);
      lre[k] = real(lam); lim[k] = imag(lam);
      Au = Au - lam*u;
      res[k] = std::sqrt(norm2(Au));
      Coarsening.MrhsProjectorL2.blockProject(u,cc);         // P_2^dag u
      Coarsening.MrhsProjectorL2.blockPromote(pu,cc);        // P_2 P_2^dag u
      ccf[k] = norm2(pu);
      auto nx = localNorm2(u);
      RealD s1 = real(TensorRemove(sum(nx)));
      RealD s2 = real(TensorRemove(sum(nx*nx)));
      pr[k] = s1*s1/(V*s2);
      Coarsening.MrhsProjectorL1.blockPromote(Pu,u);         // P u
      PVdagM.Op(Pu[0],APu[0]);
      rn[k] = std::sqrt(norm2(APu[0])/norm2(Pu[0]));
      if ( k < 2 ) {
        blockInnerProductD(ipb,Pu[0],Pu[0]);                  // ||P u||_b^2
        BasisBlockLocal(ipb,locb);
        wloc.resize(locb.size());
        for(size_t b=0;b<locb.size();b++) wloc[b] = real(locb[b]);
        BasisBlockGather(BlockGrid,wloc,w);
        RealD tot = 0.0;
        for(auto x : w) tot += x;
        for(auto &x : w) x /= tot;
        std::vector<int64_t> top(w.size());
        for(size_t b=0;b<top.size();b++) top[b] = b;
        std::partial_sort(top.begin(),top.begin()+10,top.end(),[&](int64_t a,int64_t b){ return w[a] > w[b]; });
        RealD w10 = 0.0, wl10 = 0.0, wl100 = 0.0;
        for(int i=0;i<10;i++)  { w10 += w[top[i]]; wl10 += w[byl[i]]; }
        for(int i=0;i<100;i++) wl100 += w[byl[i]];
        std::ostringstream loc;
        loc.precision(4);
        loc << "QHMC-COARSE-EIG-LOC" << tag << " traj " << traj << " step " << step << " vec " << k
            << " w_top10 " << w10 << " w_lmin10 " << wl10 << " w_lmin100 " << wl100 << " top ";
        Coordinate c(BlockGrid->Nd());
        for(int i=0;i<10;i++){
          Lexicographic::CoorFromIndex(c,top[i],BlockGrid->FullDimensions());
          loc << (i ? "," : "");
          for(int d=0;d<BlockGrid->Nd();d++) loc << (d ? "." : "") << c[d];
          loc << ":" << w[top[i]] << ":" << lmin[top[i]] << ":" << lrank[top[i]];
        }
        std::cout << GridLogMessage << loc.str() << std::endl;
        if ( S.DiagCoarseHerm ) CoarseHerm(traj,step,tag,k,u,lam,Pu[0],
                                           std::vector<int64_t>(top.begin(),top.begin()+10));
        if ( keep ) {
          CoarseLow.push_back(Pu[0]*(1.0/std::sqrt(norm2(Pu[0]))));
          CoarseLowTop.push_back(std::vector<int64_t>(top.begin(),top.begin()+10));
        }
      }
    }
    t_ce = (t_ce+usecond())/1.0e6;
    std::cout << GridLogMessage << "QHMC-COARSE-EIG" << tag << " traj " << traj << " step " << step << " nev " << n
              << " seconds " << t_ce << " nconv " << nconv << " ritz_est " << BasisList(ritz)
              << " lam_re " << BasisList(lre) << " lam_im " << BasisList(lim) << " resid " << BasisList(res)
              << " cc " << BasisList(ccf) << " pr " << BasisList(pr) << " rnorm " << BasisList(rn) << std::endl;
  }

  // QHMC-COARSE-HERM-BASIS: ||PV v||^2 and Re <PV v|(M - PV) v> of each normalized basis vector
  void CoarseHermBasis(int traj,int step,const std::string &tag)
  {
    if ( !(ApplyM && ApplyPV) ) return;
    const int n = Basis->size();
    std::vector<RealD> pv2(n), cr(n);
    LatticeFermionD x(FGrid), Mx(FGrid), PVx(FGrid);
    for(int i=0;i<n;i++){
      x = (*Basis)[i]*(1.0/std::sqrt(norm2((*Basis)[i])));
      ApplyM(x,Mx);
      ApplyPV(x,PVx);
      pv2[i] = norm2(PVx);
      Mx = Mx - PVx;
      cr[i] = real(innerProduct(PVx,Mx));
    }
    std::cout << GridLogMessage << "QHMC-COARSE-HERM-BASIS" << tag << " traj " << traj << " step " << step
              << BasisStat("pv2",pv2) << BasisStat("cr_re",cr) << std::endl;
  }

  // QHMC-COARSE-HERM for coarse eigenvector k: u normalized, lam = <u|A_c|u>, Pu = P u,
  // top = the ten blocks where P u is largest
  void CoarseHerm(int traj,int step,const std::string &tag,int k,const CVec &u,ComplexD lam,
                  const LatticeFermionD &Pu,const std::vector<int64_t> &top)
  {
    RealD t_ch = -usecond();
    std::ostringstream line;
    line.precision(6);
    line << "QHMC-COARSE-HERM" << tag << " traj " << traj << " step " << step << " vec " << k
         << " lam_re " << real(lam) << " lam_im " << imag(lam);
    // <x|A|x> = ||PV x||^2 + <PV x|(M - PV) x>, x = P u/||P u||
    if ( ApplyM && ApplyPV ) {
      LatticeFermionD x(FGrid), Mx(FGrid), PVx(FGrid);
      const RealD px = norm2(Pu);
      x = Pu*(1.0/std::sqrt(px));
      ApplyM(x,Mx);
      ApplyPV(x,PVx);
      const RealD pv2 = norm2(PVx);
      Mx = Mx - PVx;
      const ComplexD cr = innerProduct(PVx,Mx);
      line << " pnorm2 " << px << " pv2 " << pv2 << " cr_re " << real(cr) << " cr_im " << imag(cr)
           << " dm2 " << norm2(Mx);
    } else {
      line << " split skipped";
    }
    // A_c compressed onto the nbasis unit vectors of each block in top
    GridBase *cg = u.Grid();
    const Coordinate cd = cg->FullDimensions();
    const Coordinate bd = BlockGrid->FullDimensions();
    const int off = (int)cd.size() - (int)bd.size();   // 1: the rhs dimension comes first
    bool same = (off==0 || (off==1 && cd[0]==1));
    for(int d=0; same && d<(int)bd.size(); d++) same = (cd[d+off]==bd[d]);
    if ( !same ) {
      line << " cluster skipped";
    } else {
      typedef typename CVec::scalar_object CSite;
      typedef typename GridTypeMapper<CSite>::scalar_type CS;
      const int nb = GridTypeMapper<CSite>::count;
      const int nbk = top.size(), n = nbk*nb;
      std::vector<Coordinate> cc(nbk,Coordinate(cd.size()));
      Coordinate b(bd.size());
      for(int i=0;i<nbk;i++){
        Lexicographic::CoorFromIndex(b,top[i],bd);
        if ( off ) cc[i][0] = 0;
        for(int d=0;d<(int)bd.size();d++) cc[i][d+off] = b[d];
      }
      NonHermitianLinearOperator<typename Coarsening_t::CoarseOperator,CVec> LinOpC(Coarsening.CoarseOpPV);
      Eigen::MatrixXcd Mcl(n,n);
      Eigen::VectorXcd uc(n);
      CVec e(cg), Ae(cg);
      CSite s;
      for(int i=0;i<nbk;i++){
        peekSite(s,u,cc[i]);
        for(int a=0;a<nb;a++){ CS z = ((CS *)&s)[a]; uc(i*nb+a) = std::complex<double>(z.real(),z.imag()); }
      }
      for(int j=0;j<n;j++){
        e = Zero();
        s = Zero();
        ((CS *)&s)[j%nb] = CS(1.0);
        pokeSite(s,e,cc[j/nb]);
        LinOpC.Op(e,Ae);
        for(int i=0;i<nbk;i++){
          peekSite(s,Ae,cc[i]);
          for(int a=0;a<nb;a++){ CS z = ((CS *)&s)[a]; Mcl(i*nb+a,j) = std::complex<double>(z.real(),z.imag()); }
        }
      }
      Eigen::MatrixXcd Hcl = 0.5*(Mcl + Mcl.adjoint());
      Eigen::MatrixXcd M1  = Mcl.topLeftCorner(nb,nb);
      Eigen::MatrixXcd H1  = Hcl.topLeftCorner(nb,nb);
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> hs (Hcl,Eigen::EigenvaluesOnly);
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> hs1(H1 ,Eigen::EigenvaluesOnly);
      Eigen::ComplexEigenSolver<Eigen::MatrixXcd> es (Mcl,false);
      Eigen::ComplexEigenSolver<Eigen::MatrixXcd> es1(M1 ,false);
      auto lowre = [](const Eigen::VectorXcd &ev){
        int m = 0;
        for(int i=1;i<ev.size();i++) if ( ev(i).real() < ev(m).real() ) m = i;
        return ev(m);
      };
      const std::complex<double> lcl = lowre(es.eigenvalues()), lcl1 = lowre(es1.eigenvalues());
      const RealD wcl = uc.squaredNorm();
      const std::complex<double> rqcl = uc.dot(Mcl*uc)/wcl;   // dot conjugates its left side
      line << " ncl " << nbk << " n " << n << " hmin " << hs.eigenvalues()(0) << " hmin1 " << hs1.eigenvalues()(0)
           << " lcl_re " << lcl.real() << " lcl_im " << lcl.imag() << " lcl1_re " << lcl1.real() << " lcl1_im " << lcl1.imag()
           << " wcl " << wcl << " rqcl_re " << rqcl.real() << " rqcl_im " << rqcl.imag();
    }
    t_ch = (t_ch+usecond())/1.0e6;
    std::cout << GridLogMessage << line.str() << " seconds " << t_ch << std::endl;
  }

  // Inverse iteration from the P u that CoarseEig kept.  Solve(src,sol) solves A sol = src
  // for nr right-hand sides at once.  Returns its seconds.
  template<class Solve_t>
  RealD CoarseEigInverse(int traj,int step,int nr,const Solve_t &Solve)
  {
    if ( !S.DiagCoarseEigInverse || CoarseLow.empty() ) return 0.0;
    RealD t_inv = -usecond();
    const int nv = CoarseLow.size();
    std::vector<LatticeFermionD> X(CoarseLow), src(nr,FGrid), sol(nr,FGrid);
    std::vector<RealD> inPv(nv);
    GRID_ASSERT( Coarsening.nrhs == nr );   // the live Solver's grids; never SetNrhs here
    LatticeFermionD Ax(FGrid);
    std::vector<RealD> sres(nv,0.0);
    LatticeComplexD ipb(BlockGrid);
    std::vector<ComplexD> locb;
    std::vector<RealD> wloc, w;
    for(int it=0; it<=S.DiagCoarseEigInverse; it++){
      if ( it > 0 ) {
        for(int c=0;c<nv;c+=nr){
          for(int j=0;j<nr;j++){ src[j] = X[std::min(c+j,nv-1)]; sol[j] = Zero(); }  // pad by repeating
          Solve(src,sol);
          for(int j=0;j<nr && c+j<nv;j++){
            PVdagM.Op(sol[j],Ax);
            Ax = src[j] - Ax;
            sres[c+j] = std::sqrt(norm2(Ax)/norm2(src[j]));
            X[c+j] = sol[j]*(1.0/std::sqrt(norm2(sol[j])));
          }
        }
      }
      // ||P P^dag x||^2 at the solver's Nrhs, padded as the solve is.  SetNrhs here would
      // free the coarse grids the live Solver's V-cycle holds (6182712: every Finv solve
      // ran without a working coarse correction).
      {
        CVec cv(Coarsening.CMrhs);
        for(int c=0;c<nv;c+=nr){
          for(int j=0;j<nr;j++) src[j] = X[std::min(c+j,nv-1)];
          Coarsening.MrhsProjectorL1.blockProject(src,cv);   // P^dag x
          Coarsening.MrhsProjectorL1.blockPromote(sol,cv);   // P P^dag x
          for(int j=0;j<nr && c+j<nv;j++) inPv[c+j] = norm2(sol[j]);
        }
      }
      for(int k=0;k<nv;k++){
        PVdagM.Op(X[k],Ax);
        ComplexD rq  = innerProduct(X[k],Ax);
        RealD    rn  = std::sqrt(norm2(Ax));
        RealD    ovl = abs(innerProduct(CoarseLow[k],X[k]));
        RealD inP = inPv[k];
        blockInnerProductD(ipb,X[k],X[k]);                   // ||x||_b^2
        BasisBlockLocal(ipb,locb);
        wloc.resize(locb.size());
        for(size_t b=0;b<locb.size();b++) wloc[b] = real(locb[b]);
        BasisBlockGather(BlockGrid,wloc,w);
        RealD s1 = 0.0, s2 = 0.0, wclu = 0.0;
        for(auto x : w){ s1 += x; s2 += x*x; }
        for(auto b : CoarseLowTop[k]) wclu += w[b]/s1;
        RealD prb = s1*s1/(w.size()*s2);
        std::cout << GridLogMessage << "QHMC-COARSE-EIG-INV traj " << traj << " step " << step
                  << " vec " << k << " it " << it << " rnorm " << rn << " rq " << real(rq) << "," << imag(rq)
                  << " ovl " << ovl << " inP " << inP << " w_clu " << wclu << " pr_blk " << prb
                  << " solve_res " << sres[k] << std::endl;
      }
    }
    t_inv = (t_inv+usecond())/1.0e6;
    std::cout << GridLogMessage << "QHMC-COARSE-EIG-INV traj " << traj << " step " << step
              << " seconds " << t_inv << std::endl;
    return t_inv;
  }

  // The fraction of ||x||^2 on each block, gathered over the whole lattice
  void BlockWeights(LatticeFermionD &x,std::vector<RealD> &w)
  {
    LatticeComplexD ipb(BlockGrid);
    std::vector<ComplexD> locb;
    std::vector<RealD> wloc;
    blockInnerProductD(ipb,x,x);                         // ||x||_b^2
    BasisBlockLocal(ipb,locb);
    wloc.resize(locb.size());
    for(size_t b=0;b<locb.size();b++) wloc[b] = real(locb[b]);
    BasisBlockGather(BlockGrid,wloc,w);
    RealD tot = 0.0;
    for(auto y : w) tot += y;
    for(auto &y : w) y /= tot;
  }

  // QHMC-CORR-CLU: Begin before the update's batches, Vector for each final w_i with the
  // v_i it corrects, Report after
  bool CorrClusterOn(void) const { return S.DiagCorrCluster && !CoarseLow.empty(); }
  void CorrClusterBegin(int n)
  {
    const int nk = CoarseLow.size();
    CluW.assign(nk,std::vector<RealD>(n,0.0));
    CluV = CluW; CluCos = CluW;
  }
  void CorrClusterVector(int i,LatticeFermionD &w,LatticeFermionD &v)
  {
    std::vector<RealD> bw, bv;
    BlockWeights(w,bw);
    BlockWeights(v,bv);
    const RealD wn = std::sqrt(norm2(w));
    for(int k=0;k<(int)CoarseLow.size();k++){
      RealD sw = 0.0, sv = 0.0;
      for(auto b : CoarseLowTop[k]){ sw += bw[b]; sv += bv[b]; }
      CluW[k][i] = sw; CluV[k][i] = sv;
      CluCos[k][i] = abs(innerProduct(CoarseLow[k],w))/wn;   // CoarseLow[k] is unit norm
    }
  }
  void CorrClusterReport(int traj,int step,const std::string &tag,RealD seconds)
  {
    auto mean = [](const std::vector<RealD> &x){ RealD m = 0.0; for(auto y : x) m += y/x.size(); return m; };
    std::ostringstream line;
    line.precision(5);
    line << "QHMC-CORR-CLU" << tag << " traj " << traj << " step " << step << " src " << CoarseLowTag
         << " src_step " << CoarseLowStep << " base " << 10.0/BlockGrid->gSites();
    for(int k=0;k<(int)CluW.size();k++)
      line << " w_clu" << k << "_mean " << mean(CluW[k]) << " v_clu" << k << "_mean " << mean(CluV[k])
           << " w_cos" << k << "_mean " << mean(CluCos[k]);
    line << " seconds " << seconds;
    for(int k=0;k<(int)CluW.size();k++)
      line << " w_clu" << k << " " << BasisList(CluW[k]) << " v_clu" << k << " " << BasisList(CluV[k])
           << " w_cos" << k << " " << BasisList(CluCos[k]);
    std::cout << GridLogMessage << line.str() << std::endl;
  }

  // QHMC-RSPLIT and -LIST (DiagResidSplit): the split of r_i = A v_i into span(V), range(P)
  // outside span(V), and the rest, and where the middle part sits.  Q projects off span(V).
  void ResidSplit(int traj,int step,SpanProjector<LatticeFermionD> &Q)
  {
    if ( Basis != &Coarsening.rawNull ) {
      std::cout << GridLogMessage << "QHMC-RSPLIT traj " << traj << " step " << step
                << " skipped: the basis is not the coarsening's raw basis" << std::endl;
      return;
    }
    RealD t_rs = -usecond();
    std::vector<LatticeFermionD> &V = *Basis;
    const int n = V.size();
    const int nloc = BlockGrid->lSites();
    std::vector<RealD> fspan(n), fblk(n), fout(n);
    std::vector<RealD> eloc(nloc,0.0), rloc(nloc,0.0);   // sum_i ||e_i||_b^2, sum_i ||r_i||_b^2 on the local blocks
    LatticeComplexD ib(BlockGrid);
    std::vector<ComplexD> il;
    LatticeFermionD s(FGrid);
    for(int c0=0;c0<n;c0+=DiagChunk){
      const int nc = std::min(DiagChunk,n-c0);
      std::vector<LatticeFermionD> r(nc,FGrid), e(nc,FGrid);
      std::vector<CVec> c(nc,CGrids.Coarse5d);
      for(int i=0;i<nc;i++) PVdagM.Op(V[c0+i],r[i]);            // r = A v
      Coarsening.MrhsProjectorL1.blockProject(r,c);
      Coarsening.MrhsProjectorL1.blockPromote(e,c);              // P P^dag r
      for(int i=0;i<nc;i++){
        const RealD r2 = norm2(r[i]), b2 = norm2(e[i]);
        Q.Complement(r[i],s);
        s = r[i] - s;                                             // Pi_V r
        e[i] = e[i] - s;                                          // (P P^dag - Pi_V) r
        fspan[c0+i] = norm2(s)/r2;
        fblk[c0+i]  = norm2(e[i])/r2;
        fout[c0+i]  = 1.0 - b2/r2;
        blockInnerProductD(ib,e[i],e[i]);
        BasisBlockLocal(ib,il);
        for(int b=0;b<nloc;b++) eloc[b] += real(il[b]);
        blockInnerProductD(ib,r[i],r[i]);
        BasisBlockLocal(ib,il);
        for(int b=0;b<nloc;b++) rloc[b] += real(il[b]);
      }
    }
    Coarsening.MrhsProjectorL1.ReleaseScratch();
    std::vector<RealD> rblk_loc(nloc), rblk, we;
    for(int b=0;b<nloc;b++) rblk_loc[b] = eloc[b]/rloc[b];
    BasisBlockGather(BlockGrid,rblk_loc,rblk);
    BasisBlockGather(BlockGrid,eloc,we);
    RealD etot = 0.0;
    for(auto x : we) etot += x;
    for(auto &x : we) x /= etot;
    std::vector<RealD> wsort = we;
    std::partial_sort(wsort.begin(),wsort.begin()+10,wsort.end(),std::greater<RealD>());
    RealD etop = 0.0;
    for(int i=0;i<10;i++) etop += wsort[i];
    std::vector<RealD> q = BasisQuantiles(rblk,{0.5,0.9,1.0});
    t_rs = (t_rs+usecond())/1.0e6;
    std::ostringstream line;
    line.precision(6);
    line << "QHMC-RSPLIT traj " << traj << " step " << step << BasisStat("fspan",fspan) << BasisStat("fblk",fblk)
         << BasisStat("fout",fout) << " rblk_p50 " << q[0] << " rblk_p90 " << q[1] << " rblk_max " << q[2]
         << " e_top10 " << etop << " base " << 10.0/BlockGrid->gSites();
    if ( !CoarseLowTop.empty() ) {
      line << " src " << CoarseLowTag << " src_step " << CoarseLowStep;
      for(int k=0;k<(int)CoarseLowTop.size();k++){
        RealD ec = 0.0, rc = 0.0;
        for(auto b : CoarseLowTop[k]){ ec += we[b]; rc += rblk[b]/CoarseLowTop[k].size(); }
        line << " e_clu" << k << " " << ec << " rblk_clu" << k << " " << rc;
      }
    }
    line << " seconds " << t_rs;
    std::cout << GridLogMessage << line.str() << std::endl;
    std::cout << GridLogMessage << "QHMC-RSPLIT-LIST traj " << traj << " step " << step
              << " fspan " << BasisList(fspan) << " fblk " << BasisList(fblk) << " fout " << BasisList(fout)
              << " rblk_worst " << BasisBlockWorst(BlockGrid,rblk,10,true)
              << " we_worst " << BasisBlockWorst(BlockGrid,we,10,true) << std::endl;
  }

  // Principal cosines as mean sin^2, smallest cosine, and counts above 0.99 and 0.9
  static std::string PrincipalStats(const std::vector<RealD> &cosv)
  {
    RealD sin2 = 0.0;
    int n99 = 0, n90 = 0;
    for(auto c : cosv){ sin2 += (1.0-c*c)/cosv.size(); n99 += (c>0.99); n90 += (c>0.9); }
    std::ostringstream s;
    s.precision(6);
    s << " sin2_mean " << sin2 << " cos_min " << cosv.back() << " n_cos99 " << n99 << " n_cos90 " << n90;
    return s.str();
  }

  // QHMC-DIAG-<tag>, -SPEC, -GSPEC and -LIST: the block and global Gram of a basis W,
  // fp64 or fp32; keep receives its per-block Grams and G its global Gram
  template<class W_t>
  void ReportGram(const std::string &tag,int traj,int step,W_t &W,
                  std::vector<Eigen::MatrixXcd> &keep,Eigen::MatrixXcd &G)
  {
    RealD t_gram = -usecond();
    std::vector<RealD> lmin, kappa, deff, pres, gmean, logspec;
    const std::vector<RealD> taus({1.0e-2,1.0e-3,1.0e-4});
    std::vector<std::vector<RealD> > rank;
    std::vector<RealD> glspec;
    BasisBlockGram<LatticeFermionD>(W,FGrid,BlockGrid,lmin,kappa,deff,pres,gmean,taus,rank,logspec,glspec,&keep,&G);
    RealD glogdet = 0.0;                                   // log det C of the unblocked basis
    for(auto x : glspec) glogdet += std::log(std::max(x,1.0e-16));
    t_gram = (t_gram+usecond())/1.0e6;
    std::vector<RealD> ql = BasisQuantiles(lmin, {0.0,0.1,0.5});
    std::vector<RealD> qk = BasisQuantiles(kappa,{0.5,0.9,1.0});
    std::vector<RealD> qe = BasisQuantiles(deff, {0.0,0.1,0.5,1.0});
    std::vector<RealD> qp = BasisQuantiles(pres, {0.0,0.1,0.5});
    std::vector<RealD> qg = BasisQuantiles(gmean,{0.0,0.1,0.5});
    std::ostringstream gram;
    gram.precision(6);
    gram << "QHMC-DIAG-" << tag << " traj " << traj << " step " << step << " N " << W.size() << " nblocks " << lmin.size()
         << " lmin_p0 " << ql[0] << " lmin_p10 " << ql[1] << " lmin_p50 " << ql[2]
         << " kappa_p50 " << qk[0] << " kappa_p90 " << qk[1] << " kappa_max " << qk[2]
         << " deff_p0 " << qe[0] << " deff_p10 " << qe[1] << " deff_p50 " << qe[2] << " deff_max " << qe[3]
         << " pres_p0 " << qp[0] << " pres_p10 " << qp[1] << " pres_p50 " << qp[2]
         << " gmean_p0 " << qg[0] << " gmean_p10 " << qg[1] << " gmean_p50 " << qg[2];
    const char *tname[3] = {"rank2","rank3","rank4"};
    for(int t=0;t<3;t++){
      std::vector<RealD> qr = BasisQuantiles(rank[t],{0.0,0.1,0.5});
      gram << " " << tname[t] << "_p0 " << qr[0] << " " << tname[t] << "_p10 " << qr[1] << " " << tname[t] << "_p50 " << qr[2];
    }
    gram << " glob_lmin " << glspec.front() << " glob_lmax " << glspec.back()
         << " glob_logdet " << glogdet << " glob_gmean " << std::exp(glogdet/glspec.size());
    for(int t=0;t<3;t++){
      int c = 0;
      for(auto x : glspec) c += (x > taus[t]);
      gram << " glob_" << tname[t] << " " << c;
    }
    gram << " seconds " << t_gram;
    std::cout << GridLogMessage << gram.str() << std::endl;
    std::vector<RealD> spec;
    for(auto x : logspec) spec.push_back(std::exp(x));
    std::cout << GridLogMessage << "QHMC-DIAG-" << tag << "-SPEC traj " << traj << " step " << step
              << " lambda " << BasisList(spec) << std::endl;
    std::cout << GridLogMessage << "QHMC-DIAG-" << tag << "-GSPEC traj " << traj << " step " << step
              << " lambda " << BasisList(glspec) << std::endl;
    std::cout << GridLogMessage << "QHMC-DIAG-" << tag << "-LIST traj " << traj << " step " << step
              << " lmin_worst " << BasisBlockWorst(BlockGrid,lmin,10,false)
              << " pres_worst " << BasisBlockWorst(BlockGrid,pres,10,false) << std::endl;
  }

  void MakeTest(void)
  {
    DiagT.assign(S.DiagTest*S.DiagTestRounds.size(),LatticeFermionF(FGridsF.FGridF));
    BasisTestVectors(DiagT,S.DiagTestRounds,PVdagM,FGrid,RNGtest);
    DiagTFresh = true;
  }

  // The test vectors against the current coarsening: one QHMC-DIAG-<tag> line
  // and one -LIST line per depth
  void MeasureTest(const std::string &tag,int traj,int step,SpanProjector<LatticeFermionD> *Q)
  {
    for(int d=0;d<S.DiagTestRounds.size();d++){
      RealD t_meas = -usecond();
      std::vector<RealD> defect, adefect, glob, rnorm, p50, p90, bmax;
      std::vector<std::vector<RealD> > blocks;
      BasisDefect<LatticeFermionD,CVec>(Coarsening.MrhsProjectorL1,PVdagM,Q,FGrid,CGrids.Coarse5d,BlockGrid,
                                        DiagT,d*S.DiagTest,S.DiagTest,DiagChunk,
                                        defect,adefect,glob,rnorm,blocks);
      std::vector<LatticeFermionD> tf(S.DiagTest,FGrid);
      std::vector<RealD> trnorm, rq;                                // rq = |<t|A t>|/||t||^2
      for(int i=0;i<S.DiagTest;i++) BasisFieldCopy(DiagT[d*S.DiagTest+i],tf[i]);
      BasisNulliness(tf,PVdagM,trnorm,rq);
      std::string worst;
      for(auto &b : blocks){
        std::vector<RealD> q = BasisQuantiles(b,{0.5,0.9,1.0});
        p50.push_back(q[0]); p90.push_back(q[1]); bmax.push_back(q[2]);
        worst += (worst.size() ? "," : "") + BasisBlockWorst(BlockGrid,b,1,true);
      }
      t_meas = (t_meas+usecond())/1.0e6;
      std::ostringstream line, list;
      line << "QHMC-DIAG-" << tag << " traj " << traj << " step " << step << " rounds " << S.DiagTestRounds[d]
           << BasisStat("defect",defect) << BasisStat("adefect",adefect);
      if ( Q ) line << BasisStat("glob",glob);
      line << BasisStat("rnorm",rnorm) << BasisStat("blk_p50",p50) << BasisStat("blk_p90",p90) << BasisStat("blk_max",bmax)
           << " seconds " << t_meas;
      list << "QHMC-DIAG-" << tag << "-LIST traj " << traj << " step " << step << " rounds " << S.DiagTestRounds[d]
           << " defect " << BasisList(defect) << " adefect " << BasisList(adefect);
      if ( Q ) list << " glob " << BasisList(glob);
      list << " rnorm " << BasisList(rnorm) << " rq " << BasisList(rq) << " blk_p50 " << BasisList(p50) << " blk_p90 " << BasisList(p90)
           << " blk_max " << BasisList(bmax) << " blk_worst " << worst;
      std::cout << GridLogMessage << line.str() << std::endl;
      std::cout << GridLogMessage << list.str() << std::endl;
    }
  }

  // Before an update at a diagnostic step: the test vectors (made now, at this
  // field, if DiagTestRegen) against the coarsening of the last update
  void DiagnoseBefore(int traj,int step)
  {
    if ( !DiagStep(step) || S.DiagTest<=0 ) return;
    if ( DiagT.empty() || S.DiagTestRegen ) MakeTest();
    MeasureTest("PREV",traj,step,nullptr);
  }

  void Diagnose(int traj,int step)
  {
    if ( !DiagStep(step) ) return;
    RealD t_diag = -usecond();
    std::vector<LatticeFermionD> &V = *Basis;
    SpanProjector<LatticeFermionD> Q(V);
    GRID_ASSERT( Q.Ok() );
    std::vector<RealD> rnorm, rq;
    Eigen::MatrixXcd MV;
    BasisNulliness(V,PVdagM,rnorm,rq,&MV);
    Eigen::MatrixXcd GV = BasisCrossGram(V,V);
    std::vector<RealD> rq_re(V.size()), rq_im(V.size());
    for (size_t b = 0; b < V.size(); b++) {
      std::complex<double> q = MV(b,b) / GV(b,b).real();
      rq_re[b] = q.real(); rq_im[b] = q.imag();
    }
    std::vector<std::complex<double> > ritz = SubspaceRayleigh(GV,MV);
    std::vector<RealD> ritz_abs, ritz_re, ritz_im;
    for (auto &z : ritz) { ritz_abs.push_back(std::abs(z)); ritz_re.push_back(z.real()); ritz_im.push_back(z.imag()); }
    std::vector<std::complex<double> > gsrq = GramSchmidtRayleigh(GV,MV);
    std::vector<RealD> gsrq_abs, gsrq_re, gsrq_im;
    for (auto &z : gsrq) { gsrq_abs.push_back(std::abs(z)); gsrq_re.push_back(z.real()); gsrq_im.push_back(z.imag()); }
    std::ostringstream line, lists;
    line.precision(6);
    line << "QHMC-DIAG traj " << traj << " step " << step << BasisStat("rnorm",rnorm) << BasisStat("rq",rq)
         << BasisStat("ritz",ritz_abs) << BasisStat("gsrq",gsrq_abs);
    lists << "QHMC-DIAG-LIST traj " << traj << " step " << step << " rnorm " << BasisList(rnorm) << " rq " << BasisList(rq)
          << " rq_re " << BasisList(rq_re) << " rq_im " << BasisList(rq_im)
          << " ritz_re " << BasisList(ritz_re) << " ritz_im " << BasisList(ritz_im)
          << " gsrq_re " << BasisList(gsrq_re) << " gsrq_im " << BasisList(gsrq_im);
    {   // the eigenvalues of V^dag V, ascending: several small ones would mean the vectors collapse onto fewer directions
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(0.5*(GV + GV.adjoint()),Eigen::EigenvaluesOnly);
      std::vector<RealD> geig(GV.rows());
      for (int k = 0; k < GV.rows(); k++) geig[k] = es.eigenvalues()(k);
      lists << " gram_eig " << BasisList(geig);
    }
    if ( DiagRef.size() ) {
      Eigen::MatrixXcd C  = BasisCrossGram(DiagRef,V);
      std::vector<RealD> cosv = PrincipalCosines(DiagGW,GV,C);
      std::vector<RealD> loc, glob;
      BasisRepresentation<LatticeFermionD,CVec>(Coarsening.MrhsProjectorL1,Q,FGrid,CGrids.Coarse5d,
                                                DiagRef,DiagChunk,loc,glob);
      line << PrincipalStats(cosv) << BasisStat("ref_loc",loc) << BasisStat("ref_glob",glob);
      lists << " cos " << BasisList(cosv) << " ref_loc " << BasisList(loc);
    }
    if ( S.DiagTest>0 ) {
      if ( DiagT.empty() || (S.DiagTestRegen && !DiagTFresh) ) MakeTest();
      MeasureTest("TEST",traj,step,&Q);
      DiagTFresh = false;
    }
    if ( S.DiagBlockGram ) {
      Eigen::MatrixXcd GVb;
      ReportGram("GRAM",traj,step,V,DiagGramKeep,GVb);
    }
    if ( S.DiagBlockNul ) {
      RealD t_bn = -usecond();
      const std::vector<RealD> taus({0.02,0.05,0.1});
      std::vector<RealD> bmin, bmed, bmax, logspec;
      std::vector<std::vector<RealD> > count;
      BasisBlockNulliness(V,PVdagM,BlockGrid,taus,bmin,bmed,bmax,count,logspec);
      t_bn = (t_bn+usecond())/1.0e6;
      std::vector<RealD> q1 = BasisQuantiles(bmin,{0.0,0.1,0.5,0.9});
      std::vector<RealD> qm = BasisQuantiles(bmed,{0.1,0.5,0.9});
      std::vector<RealD> qx = BasisQuantiles(bmax,{0.5,0.9,1.0});
      std::ostringstream bn;
      bn.precision(6);
      bn << "QHMC-DIAG-BNUL traj " << traj << " step " << step
         << " bmin_p0 " << q1[0] << " bmin_p10 " << q1[1] << " bmin_p50 " << q1[2] << " bmin_p90 " << q1[3]
         << " bmed_p10 " << qm[0] << " bmed_p50 " << qm[1] << " bmed_p90 " << qm[2]
         << " bmax_p50 " << qx[0] << " bmax_p90 " << qx[1] << " bmax_max " << qx[2];
      const char *cname[3] = {"n002","n005","n01"};
      for(int t=0;t<3;t++){
        std::vector<RealD> qc = BasisQuantiles(count[t],{0.1,0.5,0.9});
        bn << " " << cname[t] << "_p10 " << qc[0] << " " << cname[t] << "_p50 " << qc[1] << " " << cname[t] << "_p90 " << qc[2];
      }
      bn << " seconds " << t_bn;
      std::vector<RealD> spec;
      for(auto x : logspec) spec.push_back(std::exp(x));
      std::cout << GridLogMessage << bn.str() << std::endl;
      std::cout << GridLogMessage << "QHMC-DIAG-BNUL-SPEC traj " << traj << " step " << step
                << " nul " << BasisList(spec) << std::endl;
      std::cout << GridLogMessage << "QHMC-DIAG-BNUL-LIST traj " << traj << " step " << step
                << " bmed_worst " << BasisBlockWorst(BlockGrid,bmed,10,true)
                << " bmax_worst " << BasisBlockWorst(BlockGrid,bmax,10,true) << std::endl;
    }
    if ( S.DiagResidSplit ) ResidSplit(traj,step,Q);
    t_diag = (t_diag+usecond())/1.0e6;
    std::cout << GridLogMessage << line.str() << " seconds " << t_diag << std::endl;
    std::cout << GridLogMessage << lists.str() << std::endl;
  }

  // QHMC-CR: compatible relaxation with the force solve's own fine smoother.
  // Returns its seconds, which the caller keeps out of solve_seconds.
  template<class Smoother_t>
  RealD CompatibleRelaxation(int traj,int step,Smoother_t &Smoother)
  {
    RealD t_cr = -usecond();
    std::vector<RealD> err, res;
    BasisCompatibleRelaxation<LatticeFermionD,CVec>(Coarsening.MrhsProjectorL1,PVdagM,Smoother,
                                                    FGrid,CGrids.Coarse5d,RNGcr,S.DiagCRVectors,S.DiagCR,err,res);
    t_cr = (t_cr+usecond())/1.0e6;
    RealD rerr = 1.0, rres = 1.0;              // geometric mean over the second half of the sweeps
    int k0 = S.DiagCR/2, nk = S.DiagCR-k0;
    for(int k=k0;k<S.DiagCR;k++){ rerr *= std::pow(err[k],1.0/nk); rres *= std::pow(res[k],1.0/nk); }
    std::cout << GridLogMessage << "QHMC-CR traj " << traj << " step " << step << " sweeps " << S.DiagCR
              << " vectors " << S.DiagCRVectors << " rate_err " << rerr << " rate_res " << rres
              << " err " << BasisList(err) << " res " << BasisList(res) << " seconds " << t_cr << std::endl;
    return t_cr;
  }
};

NAMESPACE_END(Grid);
