/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./examples/Example_qhmc_driver.h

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
// The shared part of the quenched-HMC basis-update drivers
// Example_hmc_qhmc_a0_update.cc and Example_hmc_qhmc_a1_update.cc: quenched HMC
// with the three-level mrhs PVdagM multigrid attached
// (Grid/algorithms/multigrid/PVdagMMultiGrid.h), the passenger force solve at
// every SolveEvery MD steps, and a perturbative update of the near-null basis
// before each solve.  Split from Example_hmc_multigrid_quenched_frontier.cc
// (kept unchanged; it still has the modes dropped here: none, frozen,
// recoarsen, refresh, vcycle, control, the Krylov update CorrPrecon none,
// NoiseBasis, DiagReference 2, TwinUpdate and BlockRepair).  The log lines are
// unchanged.
//
//   1. generate the near-null basis on the starting configuration (timed, fine
//      matvecs counted) and save it, or load a saved one;
//   2. coarsen, build the dense bottom and certify, as Example_pvdagm_multigrid;
//   3. one mrhs and one single-RHS solve on that basis;
//   4. quenched trajectories: Iwasaki gauge action only, MinimumNorm2,
//      momentum refresh, MD, Metropolis.  TrajL and MDsteps are paired lists,
//      with Ntraj trajectories per pair.  With Chain 0 each one starts from the
//      starting configuration, with fresh momenta; with Chain 1 each continues
//      from the end of the last one;
//   5. MG solves at the gauge field of the MD (the passenger): every
//      SolveEvery steps of the trajectories in SolveTraj (empty: all).  The
//      solve does not feed back, so with fixed seeds every run sees the same
//      chain.  Sources are Gaussian, refreshed per trajectory.  Before each
//      solve the driver's update moves the basis, then the coarse operators
//      are rebuilt on it; a rejected trajectory restores the basis of its start.
//
// The update (PerturbativeBasisUpdate): v -> v - w, (Q A Q) w = Q dA v, with
// dA = A(U) - A(U at the last update) and Q the projector off the basis: mrhs
// GCR in batches of CorrNrhs, preconditioned by a V-cycle, to CorrTol, at most
// CorrMaxRestarts restarts.  Q is rebuilt from the current basis for each batch
// (no copy of the old one), an O(eps^2) change.  Two choices make the two
// drivers:
//   the A_0 update  A on the left is A(U at the last update), the operator the
//                   basis and the V-cycle were built for
//                   (CorrOperator old in the original driver)
//   the A_1 update  A on the left is A(U), and the coarse operators are rebuilt
//                   on the current basis at U before the V-cycle is built, so it
//                   is consistent with A(U) (CorrOperator new, CorrRecoarsen 1)
// Same source, inverted with the old or the new operator.
//
// Every parameter is in ONE serialisable struct, read from XML with
// --hmc-params; a parameter file of the original driver reads unchanged (tags
// this struct does not have are ignored; Mode, RunMultiGrid, CorrPrecon,
// NoiseBasis and BlockRepairTau, if present, must be perturbative, 1, mg, 0, 0).
// The basis:
//
//   MultiGrid.Setup.SubspaceFile set    the file is LOADED, and must exist:
//                                       given a missing file, GetSubspace
//                                       would generate and save over that path.
//   MultiGrid.Setup.SubspaceFile empty  the basis is GENERATED, then saved to
//                                       SaveSubspace if that is set.  An
//                                       existing SaveSubspace stops the run
//                                       before generating.
//
// Optional parameters, read only when present (Grid's reader aborts on an absent
// int tag, and a job submitted before these existed writes a parameter file
// without them).  Absent, each takes the default in QHMCOptional.
//   SolveMGEvery      the MG solve at steps with step%SolveMGEvery==0 only; the update,
//                     rebuild and diagnostics still run at every SolveEvery step
//   CorrIterations    >0 takes exactly that many MG iterations (GCR steps, one V-cycle
//                     each, no restart) per batch, and CorrTol and CorrMaxRestarts are
//                     not used; 0: they are
//   CorrProjectEnds   1 solves A w = Q dA v with the plain A and V-cycle and applies Q to
//                     w once, after the solve; 0: (Q A Q) w = Q dA v; 2: A w = dA v and
//                     v -> v - w with no projection anywhere (the unprojected first-order
//                     update, a control for the projection); 3: A w = dA v with the plain
//                     A and V-cycle, then Q on w once (the unprojected solve with the
//                     in-span part of w removed)
//   CorrBlockProject  the blocked projector Q_b = 1 - P P^dag, P the block-orthonormal
//                     basis of the last rebuild (the coarse space).  1: w -> Q_b w after
//                     the solve (and after any Q), so only the part of w that moves the
//                     coarse space is kept; 2: also b -> Q_b b on the right-hand side
//                     before the solve; 0: off
//   KillAfterCaps     >0: end the run after that many consecutive force solves that hit the
//                     outer MG iteration cap (QHMC-KILL line, then a clean exit, so the job
//                     script still compacts the log); 0: off
//   CorrFineNstep     >0 sets the fine smoother's GCR steps in the update's V-cycle only (the
//                     force solve keeps MultiGrid.FineSmoother); 0: the same smoother
//   CorrMmax          >0 sets the search directions the update's GCR keeps (its Mmax); the force
//                     solve keeps MultiGrid.Outer.Mmax; 0: the same Mmax
//   CorrCleanup       >0: after each update of the whole basis and before the rebuild, one
//                     inverse-iteration pass at U on every basis vector, v -> x/|x| with x from
//                     CorrCleanup restarts of unpreconditioned GCR(10,10) on A(U) x = v from zero
//                     (RefineBasisGCR, relative tolerance 0.1).  A weak filter, meant to remove
//                     the high modes the update leaves in v.  QHMC-CLEANUP logs it, outside
//                     update_seconds; not with CorrGroups; 0: off
//   CorrOrthonormalize 1 orthonormalizes the basis after each update, before the rebuild:
//                     modified Gram-Schmidt in index order, done as V -> V L^{-dag} with
//                     V^dag V = L L^dag (Cholesky, from the update's Gram matrix; one
//                     basisRotate).  ran(P) does not depend on the basis chosen for span(V),
//                     so the rebuild gives the same coarse space; only the later updates see
//                     the change.  QHMC-ORTHO logs the Gram condition before it; 0: off
//   DiagCoarseEig     DiagEvery > 0: >0 finds that many eigenvalues of the coarse operator
//                     A_c = P^dag A P with the smallest real part, by Krylov-Schur at Nrhs 1,
//                     after the setup and after each rebuild on a DiagEvery step
//                     (QHMC-COARSE-EIG); 0: off
//   DiagCoarseEigRestarts  DiagCoarseEig: the most Krylov-Schur restarts (default 40)
//   DiagCoarseEigTol    DiagCoarseEig: convergence tolerance on the Ritz estimate, relative to
//                     the largest eigenvalue (default 1e-6)
//   DiagCoarseEigHarmonic  DiagCoarseEig: 1 uses harmonic Ritz values with shift 0 and keeps
//                     the smallest |lambda| (EvalNormSmall), which targets eigenvalues near 0
//                     better than the standard Ritz values; 0: standard, smallest real part
//   DiagCoarseEigInverse  DiagCoarseEig: >0 that many fine inverse-iteration steps from P u of
//                     the two lowest coarse eigenvectors, with the MG solver, on each DiagEvery
//                     step with an MG solve (QHMC-COARSE-EIG-INV); 0: off
//   DiagCorrCoarseEig DiagCoarseEig: 1 also runs the coarse eigensolve on the A_1 update's
//                     V-cycle operator, P^dag A_1 P on the old basis, right after
//                     QHMC-CORR-RECOARSEN on a DiagEvery step (QHMC-COARSE-EIG-UPD, -LOC-UPD).
//                     Only with the recoarsen (the A_1 update); about one more coarse
//                     eigensolve per DiagEvery step, kept out of update_seconds; 0: off
//   DiagCorrCluster   DiagCoarseEig: 1 logs, after each update, how much of each correction
//                     w_i and each old v_i lies on the ten blocks where the last kept coarse
//                     eigenvectors P u_0, P u_1 are largest, and |<P u_k, w_i>|/|w_i|
//                     (QHMC-CORR-CLU), once CoarseEig has kept them; no solves; 0: off
//   DiagResidSplit    DiagEvery: 1 splits each r_i = A v_i, after the rebuild on a DiagEvery
//                     step, into span(V), range(P) outside span(V), and the rest, and logs
//                     where the middle part sits by block, against the kept coarse
//                     eigenvectors when there are any (QHMC-RSPLIT, -LIST); n applications
//                     of A, no solves; not with CutExtra (skipped); 0: off
//   DiagCoarseHerm    DiagCoarseEig: 1 splits <x|A|x> = ||PV x||^2 + <PV x|(M-PV) x> for
//                     x = P u of the first two coarse eigenvectors and of the basis vectors,
//                     and compresses A_c onto the ten blocks where P u is largest for the
//                     smallest eigenvalue of its Hermitian part (QHMC-COARSE-HERM, -BASIS);
//                     about 600 coarse applications and 4 fine M/PV applications per
//                     eigenvector, 2n for the basis; no solves; 0: off
//   CoarseShift       >=0: the force solve's coarse Krylov solves A_c + CoarseShift instead of
//                     A_c = P^dag A P, with the dense bottom coarsened from A_c + CoarseShift
//                     (L2 = P_2^dag A_c P_2 + CoarseShift) and the coarse smoother's shift
//                     taken relative to it.  Only the preconditioner changes: the outer solve
//                     still converges on A, so the force is unchanged.  Caps the coarse
//                     correction along a near-zero coarse eigenvalue at about 1/CoarseShift;
//                     the CoarseEig diagnostics still report the unshifted A_c (RealD; 0: off)
//   CorrGroups        >1: the basis in that many contiguous groups of n/CorrGroups vectors,
//                     and each update corrects one group only, in turn (group u mod
//                     CorrGroups at the u-th update of the trajectory); the other groups stay
//                     as they are and stay in the span Pi_perp projects against.  Each group
//                     keeps the gauge field of its own last update, which supplies A_last in
//                     the source (A(U) - A(U_last)) v and, for the A_0 update, the operator on
//                     the left and the V-cycle's fine level; the coarse operators are those of
//                     the last rebuild, as usual.  n/CorrGroups must be a multiple of CorrNrhs.
//                     Not with CorrOrthonormalize, CorrCompare or DiagCorrCluster; 1: off
//   CorrCoarseShift   >=0: the same for the update's V-cycle (P^dag A_1 P + CorrCoarseShift),
//                     set at the update's recoarsen.  Without the recoarsen (the A_0 update)
//                     the update reuses the force solve's coarsening, so it must equal
//                     CoarseShift (RealD; 0: off)
//   CorrKick          >0: v -> v + CorrKick |v| eta/|eta|, eta Gaussian, on every basis vector
//                     (KickBasis, own RNG, so the MD sources are unchanged), right before the
//                     update on a kick step, so the update and rebuild see the kicked basis.
//                     Global noise of relative size CorrKick lifts each block Gram's smallest
//                     eigenvalue to about CorrKick^2.  QHMC-KICK logs it; 0: off (RealD)
//   CorrKickEvery     CorrKick: kick at the first update of each trajectory and then every
//                     CorrKickEvery-th update (default 1: every update; more than the number of
//                     updates: once per trajectory)
//   CorrKickShape     CorrKick: global (uniform noise, default) or site (shaped to |v(x)|)
// Each driver may add its own (the A_0 driver: CorrCompare).
//
#include <Grid/Grid.h>
#include <Grid/lattice/PaddedCell.h>
#include <Grid/stencil/GeneralLocalStencil.h>
#include <Grid/algorithms/multigrid/PVdagMMultiGrid.h>
#include "Example_mg_hmc.h"
#include "Example_mg_refine.h"
#include "Example_basis_diagnostics.h"
#include "Example_qhmc_diagnostics.h"

NAMESPACE_BEGIN(Grid);

// Q M for an mrhs preconditioner M.  GCR hands it residuals already in the
// range of Q, so only the output needs projecting.  Times M and Q apart.
// project false: M alone.
template<class Field>
class MrhsProjectedPreconditioner : public MrhsLinearFunction<Field> {
  SpanProjector<Field>      &_Q;
  MrhsLinearFunction<Field> &_M;
  bool _project;
public:
  RealD t_M = 0.0, t_Q = 0.0;   // us
  MrhsProjectedPreconditioner(SpanProjector<Field> &Q, MrhsLinearFunction<Field> &M, bool project=true) : _Q(Q), _M(M), _project(project) {};
  void operator()(std::vector<Field> &in, std::vector<Field> &out) {
    t_M -= usecond();
    _M(in,out);
    t_M += usecond();
    if ( !_project ) return;
    t_Q -= usecond();
    for(auto &f : out) _Q.Complement(f,f);
    t_Q += usecond();
  }
};

// Q A, for a GCR whose directions are outputs of Q M: they are already in the
// range of Q, where Q A = Q A Q, so the Q on the right is not applied.  Times A
// and Q apart.  project false: A alone.
template<class Field>
class RangeProjectedOperator : public LinearOperatorBase<Field> {
  SpanProjector<Field>      &_Q;
  LinearOperatorBase<Field> &_A;
  bool _project;
public:
  RealD t_A = 0.0, t_Q = 0.0;   // us
  RangeProjectedOperator(SpanProjector<Field> &Q, LinearOperatorBase<Field> &A, bool project=true) : _Q(Q), _A(A), _project(project) {};
  void OpDiag   (const Field &in, Field &out)                  { assert(0); }
  void OpDir    (const Field &in, Field &out,int dir,int disp) { assert(0); }
  void OpDirAll (const Field &in, std::vector<Field> &out)     { assert(0); }
  void Op(const Field &in, Field &out) {
    t_A -= usecond();
    _A.Op(in,out);
    t_A += usecond();
    if ( !_project ) return;
    t_Q -= usecond();
    _Q.Complement(out,out);
    t_Q += usecond();
  }
  void AdjOp(const Field &in, Field &out)  { assert(0); }
  void HermOp(const Field &in, Field &out) { assert(0); }
  void HermOpAndNorm(const Field &in, Field &out,RealD &n1,RealD &n2) { assert(0); }
};

NAMESPACE_END(Grid);

#ifndef NBASIS
#define NBASIS 60
#endif

#ifdef COARSE_SINGLE
typedef Grid::sTComplexF CoarseScalar_t;
#else
typedef Grid::sTComplexD CoarseScalar_t;
#endif

NAMESPACE_BEGIN(Grid);

struct QHMCParams : Serializable {
  GRID_SERIALIZABLE_CLASS_MEMBERS(QHMCParams,
                                  int,         Ls,
                                  RealD,       Mass,
                                  RealD,       M5,
                                  RealD,       MobiusB,
                                  RealD,       MobiusC,
                                  std::string, Config,          // empty: hot start
                                  std::string, SaveSubspace,    // a generated basis is saved here; empty: not saved
                                  int,         Nrhs,
                                  int,         SolveSingleRHS,  // also run Nrhs=1 through the same objects
                                  RealD,       Beta,            // Iwasaki gauge action
                                  std::vector<RealD>, TrajL,    // one (TrajL,MDsteps) pair per scan point
                                  std::vector<int>,   MDsteps,
                                  int,         Ntraj,           // trajectories per pair
                                  int,         Chain,           // 1: each trajectory continues from the last
                                  int,         SolveEvery,      // MD steps between solves
                                  std::vector<int>, SolveTraj,  // trajectories that get solves; empty: all
                                  RealD,       CorrTol,         // the update: batch GCR tolerance
                                  int,         CorrMaxRestarts, // the update: restarts of the Outer cycle per batch
                                  int,         CorrNrhs,        // the update: batch size, divides the basis size
                                  int,         DiagEvery,       // >0: QHMC-DIAG basis diagnostics after setup and at solves with step%DiagEvery==0
                                  int,         DiagTest,        // DiagEvery: test vectors from fresh noise, made as the setup's; 0: none
                                  int,         DiagTestRegen,   // DiagEvery: 1 makes new test vectors at every diagnostic (moving field); 0 once, after setup
                                  int,         DiagReference,   // DiagEvery: fp32 reference basis for angles and ref_loc: 1 the starting basis; 0 none
                                  std::vector<int>, DiagTestRounds, // DiagTest: depths of the test vectors (rounds of inverse iteration), ascending
                                  int,         DiagBlockGram,   // DiagEvery: 1 adds the block Gram spectrum of the raw basis (QHMC-DIAG-GRAM)
                                  int,         DiagBlockNul,    // DiagEvery: 1 adds the block-resolved nulliness of the basis vectors (QHMC-DIAG-BNUL)
                                  int,         DiagCR,          // DiagEvery: sweeps of compatible relaxation with the fine smoother before each solve (QHMC-CR); 0: none
                                  int,         DiagCRVectors,   // DiagCR: noise vectors
                                  PVdagMMultiGridParams, MultiGrid);
  QHMCParams()
    : Ls(24), Mass(0.00078), M5(1.8), MobiusB(1.5), MobiusC(0.5),
      Config(""), SaveSubspace(""), Nrhs(12), SolveSingleRHS(1),
      Beta(2.13), TrajL({1.0}), MDsteps({20}), Ntraj(1), Chain(0),
      SolveEvery(5), CorrTol(1.0e-2), CorrMaxRestarts(4), CorrNrhs(12),
      DiagEvery(0), DiagTest(10), DiagTestRegen(0), DiagReference(1), DiagTestRounds({3}), DiagBlockGram(0), DiagBlockNul(0), DiagCR(0), DiagCRVectors(2) {};
};

// The optional parameters (see the header comment), and each driver's own in extra
struct QHMCOptional {
  int SolveMGEvery = 1, CorrIterations = 0, CorrProjectEnds = 0, CorrBlockProject = 0, KillAfterCaps = 0;
  int CorrFineNstep = 0, CorrOrthonormalize = 0, CorrCompare = 0;
  int CorrMmax = 0, CorrCleanup = 0;
  int DiagCoarseEig = 0, DiagCoarseEigRestarts = 40, DiagCoarseEigHarmonic = 0, DiagCoarseEigInverse = 0;
  RealD DiagCoarseEigTol = 1.0e-6;
  int DiagCorrCoarseEig = 0, DiagCorrCluster = 0, DiagResidSplit = 0, DiagCoarseHerm = 0;
  RealD CoarseShift = 0.0, CorrCoarseShift = 0.0;
  int CorrGroups = 1;
  RealD CorrKick = 0.0;
  int CorrKickEvery = 1;
  std::string CorrKickShape = "global";
  std::vector<std::pair<std::string,int *> > extra;   // the driver's own optional ints
};

// Reads P and O from --hmc-params, checks them and logs them.  Returns false when
// the file does not exist: a template has been written and the caller should stop.
inline bool ReadQHMCParams(int argc,char **argv,QHMCParams &P,QHMCOptional &O)
{
  std::string pfile("");
  if( GridCmdOptionExists(argv,argv+argc,"--hmc-params") )
    pfile = GridCmdOptionPayload(argv,argv+argc,"--hmc-params");
  if ( pfile.length() ) {
    bool good; { std::ifstream f(pfile); good = f.good(); }
    if ( !good ) {
      if ( GlobalSharedMemory::WorldRank == 0 ) {
        XmlWriter WR(pfile+".templ");
        write(WR, "QuenchedHMCDriver", P);
        std::cout << GridLogMessage << pfile << " does not exist; template written to "
                  << pfile << ".templ" << std::endl;
      }
      return false;
    }
    XmlReader RD(pfile);
    read(RD, "QuenchedHMCDriver", P);
    if ( RD.push("QuenchedHMCDriver") ) {
      std::vector<std::pair<std::string,int *> > optional({{"SolveMGEvery",&O.SolveMGEvery},
                                                           {"CorrIterations",&O.CorrIterations},{"CorrProjectEnds",&O.CorrProjectEnds},
                                                           {"CorrBlockProject",&O.CorrBlockProject},{"KillAfterCaps",&O.KillAfterCaps},
                                                           {"CorrFineNstep",&O.CorrFineNstep},{"CorrOrthonormalize",&O.CorrOrthonormalize},
                                                           {"CorrMmax",&O.CorrMmax},{"CorrCleanup",&O.CorrCleanup},
                                                           {"DiagCoarseEig",&O.DiagCoarseEig},
                                                           {"DiagCoarseEigRestarts",&O.DiagCoarseEigRestarts},
                                                           {"DiagCoarseEigHarmonic",&O.DiagCoarseEigHarmonic},
                                                           {"DiagCoarseEigInverse",&O.DiagCoarseEigInverse},
                                                           {"DiagCorrCoarseEig",&O.DiagCorrCoarseEig},
                                                           {"DiagCorrCluster",&O.DiagCorrCluster},
                                                           {"DiagResidSplit",&O.DiagResidSplit},
                                                           {"DiagCoarseHerm",&O.DiagCoarseHerm},
                                                           {"CorrGroups",&O.CorrGroups},
                                                           {"CorrKickEvery",&O.CorrKickEvery}});
      optional.insert(optional.end(),O.extra.begin(),O.extra.end());
      for(auto &o : optional) if ( RD.push(o.first) ) { RD.pop(); read(RD,o.first,*o.second); }
      if ( RD.push("DiagCoarseEigTol") ) { RD.pop(); read(RD,"DiagCoarseEigTol",O.DiagCoarseEigTol); }
      if ( RD.push("CorrKick") )         { RD.pop(); read(RD,"CorrKick",O.CorrKick); }
      if ( RD.push("CoarseShift") )      { RD.pop(); read(RD,"CoarseShift",O.CoarseShift); }
      if ( RD.push("CorrCoarseShift") )  { RD.pop(); read(RD,"CorrCoarseShift",O.CorrCoarseShift); }
      if ( RD.push("CorrKickShape") )    { RD.pop(); read(RD,"CorrKickShape",O.CorrKickShape); }
      // Tags of the original driver that select what these drivers dropped: they must not
      auto CheckString = [&](const std::string &tag,const std::string &want) {
        if ( !RD.push(tag) ) return;
        RD.pop();
        std::string s; read(RD,tag,s);
        if ( s!=want ) { std::cout << GridLogError << tag << " " << s << ": this driver needs " << want << std::endl; GRID_ASSERT(0); }
      };
      auto CheckInt = [&](const std::string &tag,int want) {
        if ( !RD.push(tag) ) return;
        RD.pop();
        int i; read(RD,tag,i);
        if ( i!=want ) { std::cout << GridLogError << tag << " " << i << ": this driver needs " << want << std::endl; GRID_ASSERT(0); }
      };
      CheckString("Mode","perturbative");
      CheckString("CorrPrecon","mg");
      CheckInt("RunMultiGrid",1);
      CheckInt("NoiseBasis",0);
      if ( RD.push("BlockRepairTau") ) {
        RD.pop();
        RealD tau; read(RD,"BlockRepairTau",tau);
        if ( tau!=0.0 ) { std::cout << GridLogError << "BlockRepairTau " << tau << ": not in this driver" << std::endl; GRID_ASSERT(0); }
      }
      RD.pop();
    }
  }
  CheckValidity(P.MultiGrid);
  GRID_ASSERT( P.MultiGrid.Setup.RetainSubspace );
  GRID_ASSERT( NBASIS%P.CorrNrhs==0 );
  GRID_ASSERT( !P.DiagBlockGram || P.DiagEvery );
  GRID_ASSERT( P.DiagReference>=0 && P.DiagReference<=1 );
  GRID_ASSERT( (!P.DiagBlockNul && !P.DiagCR) || P.DiagEvery );
  GRID_ASSERT( P.DiagTestRounds.size()>0 && P.DiagTestRounds[0]>=1 );
  for(int d=1;d<P.DiagTestRounds.size();d++) GRID_ASSERT( P.DiagTestRounds[d]>P.DiagTestRounds[d-1] );
  GRID_ASSERT( O.SolveMGEvery>=1 );
  GRID_ASSERT( O.CorrIterations>=0 );
  GRID_ASSERT( O.CorrProjectEnds>=0 && O.CorrProjectEnds<=3 );
  GRID_ASSERT( O.CorrBlockProject>=0 && O.CorrBlockProject<=2 );
  GRID_ASSERT( O.KillAfterCaps>=0 );
  GRID_ASSERT( O.CorrFineNstep>=0 );
  GRID_ASSERT( O.CorrMmax>=0 );
  GRID_ASSERT( O.CorrCleanup>=0 && (!O.CorrCleanup || O.CorrGroups==1) );
  GRID_ASSERT( O.CorrOrthonormalize>=0 && O.CorrOrthonormalize<=1 );
  GRID_ASSERT( O.DiagCoarseEig>=0 && (!O.DiagCoarseEig || P.DiagEvery) );
  GRID_ASSERT( O.DiagCoarseEigInverse>=0 && (!O.DiagCoarseEigInverse || O.DiagCoarseEig) );
  GRID_ASSERT( (O.DiagCorrCoarseEig==0 || O.DiagCorrCoarseEig==1) && (!O.DiagCorrCoarseEig || O.DiagCoarseEig) );
  GRID_ASSERT( (O.DiagCorrCluster==0 || O.DiagCorrCluster==1) && (!O.DiagCorrCluster || O.DiagCoarseEig) );
  GRID_ASSERT( (O.DiagResidSplit==0 || O.DiagResidSplit==1) && (!O.DiagResidSplit || P.DiagEvery) );
  GRID_ASSERT( (O.DiagCoarseHerm==0 || O.DiagCoarseHerm==1) && (!O.DiagCoarseHerm || O.DiagCoarseEig) );
  GRID_ASSERT( O.DiagCoarseEigRestarts>=1 && O.DiagCoarseEigTol>0.0 && (O.DiagCoarseEigHarmonic==0 || O.DiagCoarseEigHarmonic==1) );
  GRID_ASSERT( O.CoarseShift>=0.0 && O.CorrCoarseShift>=0.0 );
  GRID_ASSERT( O.CorrGroups>=1 && NBASIS%(O.CorrGroups*P.CorrNrhs)==0 );
  GRID_ASSERT( O.CorrGroups==1 || (!O.CorrOrthonormalize && !O.CorrCompare && !O.DiagCorrCluster) );
  if ( O.CorrKickShape.empty() ) O.CorrKickShape = "global";
  GRID_ASSERT( O.CorrKick>=0.0 && O.CorrKickEvery>=1 && (O.CorrKickShape=="global" || O.CorrKickShape=="site") );
  std::cout << GridLogMessage << "QuenchedHMCDriver parameters ("
            << (pfile.length() ? pfile : std::string("defaults")) << "):" << std::endl;
  std::cout << P << std::endl;
  std::cout << GridLogMessage << "QHMC-PARAMS-OPTIONAL SolveMGEvery " << O.SolveMGEvery
            << " CorrIterations " << O.CorrIterations << " CorrProjectEnds " << O.CorrProjectEnds
            << " CorrBlockProject " << O.CorrBlockProject << " KillAfterCaps " << O.KillAfterCaps
            << " CorrFineNstep " << O.CorrFineNstep << " CorrOrthonormalize " << O.CorrOrthonormalize
            << " CorrMmax " << O.CorrMmax << " CorrCleanup " << O.CorrCleanup
            << " DiagCoarseEig " << O.DiagCoarseEig
            << " DiagCoarseEigRestarts " << O.DiagCoarseEigRestarts << " DiagCoarseEigTol " << O.DiagCoarseEigTol
            << " DiagCoarseEigHarmonic " << O.DiagCoarseEigHarmonic << " DiagCoarseEigInverse " << O.DiagCoarseEigInverse
            << " DiagCorrCoarseEig " << O.DiagCorrCoarseEig << " DiagCorrCluster " << O.DiagCorrCluster
            << " DiagResidSplit " << O.DiagResidSplit << " DiagCoarseHerm " << O.DiagCoarseHerm
            << " CoarseShift " << O.CoarseShift << " CorrCoarseShift " << O.CorrCoarseShift
            << " CorrGroups " << O.CorrGroups
            << " CorrKick " << O.CorrKick << " CorrKickEvery " << O.CorrKickEvery << " CorrKickShape " << O.CorrKickShape;
  for(auto &o : O.extra) std::cout << " " << o.first << " " << *o.second;
  std::cout << std::endl;
  return true;
}

class QHMCDriver {
public:
  typedef PVdagMLinearOperator<MobiusFermionD,LatticeFermionD>          PVdagM_t;
  typedef PVdagMMultiGridCoarsening<vSpinColourVector,CoarseScalar_t,NBASIS> Coarsening_t;
  typedef PVdagMMultiGridSolver<MobiusFermionD,MobiusFermionF,Coarsening_t> Solver_t;
  typedef QHMCDiagnostics<Coarsening_t,PVdagM_t>                         Diagnostics_t;
  // An update of the basis at (traj,step), at the operators already imported; returns
  // its mean outer steps per batch
  typedef std::function<RealD(int,int)>                                  Update_t;

  QHMCParams   P;
  QHMCOptional O;

  GridCartesian         *UGrid;
  GridRedBlackCartesian *UrbGrid;
  GridCartesian         *FGrid;
  GridRedBlackCartesian *FrbGrid;

  GridParallelRNG RNG4;
  GridParallelRNG RNG5;
  GridSerialRNG   sRNG;
  GridParallelRNG RNGkick;    // CorrKick only, seeded only when it is on

  LatticeGaugeField Umu;

  MobiusFermionD Ddwf, Dpv;
  PVdagM_t       PVdagM;
  // A at the U of the last update, for dA
  MobiusFermionD DdwfLast, DpvLast;
  PVdagM_t       PVdagMLast;

  MatvecCounter counter;
  CountingLinearOperator<LatticeFermionD> CountedPVdagM;
  CountingLinearOperator<LatticeFermionD> CountedPVdagMLast;

  MGCoarseGrids CGrids;
  MGFineGridsF  FGridsF;

  LatticeGaugeFieldF UmuF;
  MobiusFermionF DdwfF, DpvF;
  // The fp32 operators at the U of the last update: the fine level of the A_0 update's V-cycle
  LatticeGaugeFieldF UmuLastF;
  MobiusFermionF DdwfLastF, DpvLastF;

  Coarsening_t  Coarsening;
  Diagnostics_t Diag;
  const bool generate;   // the basis is generated, not loaded

  std::vector<LatticeFermionD> mdsrc, mdsol;
  RealD t_corr_resid = 0.0;   // the update's residual checks, kept out of update_seconds
  RealD t_compare    = 0.0;   // a driver's extra time inside the update (us), kept out of update_seconds
  std::string corr_tag = "";  // appended to the update's log tags
  int consecutive_caps = 0;   // KillAfterCaps: force solves in a row that hit the outer cap
  int updates_in_traj  = 0;   // CorrKickEvery, CorrGroups: updates so far in this trajectory
  std::vector<LatticeGaugeField> UlastGroup;   // CorrGroups > 1: each group's field at its last update
  // The raw basis the update, kick and diagnostics act on: the coarsening's rawNull, or a
  // driver's own larger raw set from which PreRebuild forms rawNull (the A_1 driver's
  // block SVD cut).  PostSubspace runs once after the basis is loaded or generated;
  // PreRebuild before every coarsening.  basis_moved: the raw basis changed since the last
  // PreRebuild (kick, update, restore).  cur_traj, cur_step: for the hooks' log lines
  std::vector<LatticeFermionD> *Basis = nullptr;
  std::function<void(void)> PostSubspace, PreRebuild;
  bool basis_moved = true;
  int cur_traj = -1, cur_step = 0;

  static LatticeGaugeField LoadGauge(const QHMCParams &P,GridCartesian *UGrid,GridParallelRNG &RNG4)
  {
    LatticeGaugeField U(UGrid);
    if ( P.Config.length() ) {
      std::cout << GridLogMessage << "Reading gauge field " << P.Config << std::endl;
      FieldMetaData header;
      NerscIO::readConfiguration(U,header,P.Config);
    } else {
      std::cout << GridLogMessage << "Hot start gauge field" << std::endl;
      SU<Nc>::HotConfiguration(RNG4,U);
    }
    return U;
  }
  static LatticeGaugeFieldF ToSingle(const LatticeGaugeField &U,GridCartesian *g)
  {
    LatticeGaugeFieldF UF(g);
    precisionChange(UF,U);
    return UF;
  }
  static QHMCDiagSettings DiagSettings(const QHMCParams &P,const QHMCOptional &O)
  {
    QHMCDiagSettings s;
    s.DiagEvery = P.DiagEvery; s.DiagTest = P.DiagTest; s.DiagTestRegen = P.DiagTestRegen; s.DiagReference = P.DiagReference;
    s.DiagTestRounds = P.DiagTestRounds; s.DiagBlockGram = P.DiagBlockGram; s.DiagBlockNul = P.DiagBlockNul;
    s.DiagCR = P.DiagCR; s.DiagCRVectors = P.DiagCRVectors;
    s.DiagCoarseEig = O.DiagCoarseEig; s.DiagCoarseEigRestarts = O.DiagCoarseEigRestarts;
    s.DiagCoarseEigHarmonic = O.DiagCoarseEigHarmonic; s.DiagCoarseEigTol = O.DiagCoarseEigTol;
    s.DiagCoarseEigInverse = O.DiagCoarseEigInverse;
    s.DiagCorrCluster = O.DiagCorrCluster;
    s.DiagResidSplit = O.DiagResidSplit;
    s.DiagCoarseHerm = O.DiagCoarseHerm;
    return s;
  }

  QHMCDriver(const QHMCParams &p,const QHMCOptional &o)
    : P(p), O(o),
      UGrid(SpaceTimeGrid::makeFourDimGrid(GridDefaultLatt(),GridDefaultSimd(Nd,vComplex::Nsimd()),GridDefaultMpi())),
      UrbGrid(SpaceTimeGrid::makeFourDimRedBlackGrid(UGrid)),
      FGrid(SpaceTimeGrid::makeFiveDimGrid(p.Ls,UGrid)),
      FrbGrid(SpaceTimeGrid::makeFiveDimRedBlackGrid(p.Ls,UGrid)),
      RNG4(UGrid), RNG5(FGrid), RNGkick(FGrid),
      Umu(LoadGauge(p,UGrid,(RNG4.SeedFixedIntegers({1,2,3,4}),RNG4))),
      Ddwf(Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,p.Mass,p.M5,p.MobiusB,p.MobiusC),
      Dpv (Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,1.0,   p.M5,p.MobiusB,p.MobiusC),
      PVdagM(Ddwf,Dpv),
      DdwfLast(Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,p.Mass,p.M5,p.MobiusB,p.MobiusC),
      DpvLast (Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,1.0,   p.M5,p.MobiusB,p.MobiusC),
      PVdagMLast(DdwfLast,DpvLast),
      CountedPVdagM(PVdagM,counter), CountedPVdagMLast(PVdagMLast,counter),
      CGrids(FGrid,p.MultiGrid.Setup), FGridsF(FGrid),
      UmuF(ToSingle(Umu,FGridsF.UGridF)),
      DdwfF(UmuF,*FGridsF.FGridF,*FGridsF.FrbGridF,*FGridsF.UGridF,*FGridsF.UrbGridF,p.Mass,p.M5,p.MobiusB,p.MobiusC),
      DpvF (UmuF,*FGridsF.FGridF,*FGridsF.FrbGridF,*FGridsF.UGridF,*FGridsF.UrbGridF,1.0,   p.M5,p.MobiusB,p.MobiusC),
      UmuLastF(ToSingle(Umu,FGridsF.UGridF)),
      DdwfLastF(UmuLastF,*FGridsF.FGridF,*FGridsF.FrbGridF,*FGridsF.UGridF,*FGridsF.UrbGridF,p.Mass,p.M5,p.MobiusB,p.MobiusC),
      DpvLastF (UmuLastF,*FGridsF.FGridF,*FGridsF.FrbGridF,*FGridsF.UGridF,*FGridsF.UrbGridF,1.0,   p.M5,p.MobiusB,p.MobiusC),
      Coarsening(CGrids,FGridsF,p.MultiGrid.Setup),
      Diag(DiagSettings(p,o),Coarsening,PVdagM,FGrid,CGrids,FGridsF),
      generate(p.MultiGrid.Setup.SubspaceFile.length()==0),
      mdsrc(p.Nrhs,FGrid), mdsol(p.Nrhs,FGrid)
  {
    RNG5.SeedFixedIntegers({5,6,7,8});
    sRNG.SeedFixedIntegers({9,10,11,12});
    if ( O.CorrKick>0.0 ) RNGkick.SeedFixedIntegers({25,26,27,28});
    Basis = &Coarsening.rawNull;
    // M and PV of A = PV^dag M, re-imported in place at every field (QHMC-COARSE-HERM)
    Diag.ApplyM  = [this](const LatticeFermionD &in,LatticeFermionD &out){ Ddwf.M(in,out); };
    Diag.ApplyPV = [this](const LatticeFermionD &in,LatticeFermionD &out){ Dpv.M(in,out); };
    std::cout << GridLogMessage << "Coarse sector precision (compiled): "
              << (sizeof(typename GridTypeMapper<CoarseScalar_t>::scalar_type)==sizeof(ComplexF) ? "fp32" : "fp64")
              << ", nbasis " << NBASIS << std::endl;
    // Basis files are checked before anything expensive runs
    const std::string &SubspaceFile = P.MultiGrid.Setup.SubspaceFile;
    if ( !generate && !FileExists(SubspaceFile) ) {
      std::cout << GridLogError << "SubspaceFile " << SubspaceFile << " does not exist" << std::endl;
      GRID_ASSERT(0);
    }
    if ( generate && P.SaveSubspace.length() && FileExists(P.SaveSubspace) ) {
      std::cout << GridLogError << "SaveSubspace " << P.SaveSubspace << " exists; not overwriting" << std::endl;
      GRID_ASSERT(0);
    }
  }

  bool FileExists(const std::string &f)
  {
    uint64_t e=0;
    if ( FGrid->IsBoss() ){ std::ifstream s(f); e = s.good()?1:0; }
    FGrid->GlobalSum(e);
    return e!=0;
  }

  // The last-update operators follow U, in both precisions
  void ImportLast(void) { ImportLast(Umu); }
  void ImportLast(const LatticeGaugeField &U)
  {
    DdwfLast.ImportGauge(U);
    DpvLast.ImportGauge(U);
    precisionChange(UmuLastF,U);
    DdwfLastF.ImportGauge(UmuLastF);
    DpvLastF.ImportGauge(UmuLastF);
  }

  void RunSolve(int nr)
  {
    Solver_t Solver(Ddwf,Dpv,DdwfF,DpvF,Coarsening,P.MultiGrid,nr,O.CoarseShift);
    std::vector<LatticeFermionD> src(nr,FGrid), sol(nr,FGrid);
    for(int r=0;r<nr;r++){ gaussian(RNG5,src[r]); sol[r]=Zero(); }
    Solver.Solve(src,sol);
  }

  // The inverse-iteration solves under another name, so qhmc_compact does not count
  // them as force solves
  RealD CoarseEigInverse(Solver_t &Solver,int traj,int step)
  {
    Solver.L1PGCR.Name("Finv");
    RealD t = Diag.CoarseEigInverse(traj,step,P.Nrhs,
                [&](std::vector<LatticeFermionD> &s,std::vector<LatticeFermionD> &x){ Solver.Solve(s,x); });
    Solver.L1PGCR.Name("Fouter");
    return t;
  }

  // shift: the coarse shift the next solver on this coarsening will use (CoarseShift, CorrCoarseShift)
  void Rebuild(RealD shift)
  {
    if ( PreRebuild ) PreRebuild();
    Coarsening.Coarsen(PVdagM,0,shift);
    Coarsening.BuildDenseBottom();
  }

  // Free device memory in MB on the emptiest rank, so growth shows in the log
  // before an allocation fails.  For the QHMC-MEM line of each solve.
  RealD FreeDeviceMB(void)
  {
    size_t free_t=0,total_t=0;
#if defined(GRID_HIP)
    auto discard = hipMemGetInfo(&free_t,&total_t);
#elif defined(GRID_CUDA)
    cudaMemGetInfo(&free_t,&total_t);
#endif
    RealD neg = -(RealD)(free_t>>20);
    FGrid->GlobalMax(neg);
    return -neg;
  }

  template<class M_t>
  static std::string VcycleParts(M_t &M)   // the V-cycle's parts, in s, summed over its calls
  {
    std::stringstream s;
    s << " vc_calls " << M.Calls << " vc_fine " << M.TimeFine/1.0e6 << " vc_project " << M.TimeProject/1.0e6
      << " vc_coarse " << M.TimeCoarse/1.0e6 << " vc_promote " << M.TimePromote/1.0e6 << " vc_smooth " << M.TimeSmooth/1.0e6;
    return s.str();
  }

  //////////////////////////////////////////////////////////////////////
  // Sections 1-3: basis, coarsening, the first solves
  //////////////////////////////////////////////////////////////////////
  void Setup(void)
  {
    counter.Set("subspace");
    RealD t_subspace = -usecond();
    Coarsening.GetSubspace(RNG5, CountedPVdagM);
    t_subspace = (t_subspace+usecond())/1.0e6;
    std::cout << GridLogMessage << "QHMC-SUBSPACE " << (generate ? "generated" : "loaded")
              << " seconds " << t_subspace << " fine_matvecs " << counter.Get("subspace") << std::endl;

    if ( generate && P.SaveSubspace.length() ) {
      RealD t_save = -usecond();
      saveSubspace(Coarsening.rawNull, P.SaveSubspace);
      t_save = (t_save+usecond())/1.0e6;
      std::cout << GridLogMessage << "QHMC-SAVE " << P.SaveSubspace << " seconds " << t_save << std::endl;
    }
    if ( PostSubspace ) PostSubspace();

    Diag.TakeReference();

    RealD t_coarsen = -usecond();
    if ( PreRebuild ) PreRebuild();
    Coarsening.Coarsen(PVdagM,0,O.CoarseShift);
    t_coarsen = (t_coarsen+usecond())/1.0e6;
    RealD t_dense = -usecond();
    Coarsening.BuildDenseBottom();
    t_dense = (t_dense+usecond())/1.0e6;
    Coarsening.CertifyCoarsening(PVdagM);
    if ( O.DiagCoarseEig ) Diag.CoarseEig(0,0);
    std::cout << GridLogMessage << "QHMC-SETUP coarsen_seconds " << t_coarsen
              << " dense_seconds " << t_dense << std::endl;
    Diag.Diagnose(0,0);

    RunSolve(P.Nrhs);
    if ( P.SolveSingleRHS && P.Nrhs != 1 ) RunSolve(1);
    if ( O.DiagCoarseEigInverse ) {
      Solver_t Solver(Ddwf,Dpv,DdwfF,DpvF,Coarsening,P.MultiGrid,P.Nrhs,O.CoarseShift);
      CoarseEigInverse(Solver,0,0);
    }
  }

  //////////////////////////////////////////////////////////////////////
  // The perturbative update, at the operators already imported; the coarse
  // operators are still those of the last update.  old: A on the left and the
  // V-cycle's fine level both at the last update's U, where the basis and the
  // coarse operators were built (the A_0 update).  recoarsen: the coarse
  // operators at U on the current basis first, so the V-cycle is consistent
  // with A(U) (the A_1 update, with old false); SolveAtU rebuilds again after
  // the update.  Returns the mean outer steps per batch.
  //////////////////////////////////////////////////////////////////////
  RealD PerturbativeBasisUpdate(int traj,int step,bool old,bool recoarsen)
  {
    std::vector<LatticeFermionD> &V = *Basis;
    const int n = V.size();
    // CorrGroups: this update corrects the vectors [g0,g1) of group g only, from the field
    // of that group's own last update (SolveAtU counts the update before calling it)
    const int ng = n/O.CorrGroups;
    const int g  = (updates_in_traj-1)%O.CorrGroups;
    const int g0 = g*ng, g1 = g0+ng;
    if ( O.CorrGroups>1 ) {
      if ( (int)UlastGroup.size()!=O.CorrGroups ) UlastGroup.assign(O.CorrGroups,Umu);   // not reset yet: as at the start
      ImportLast(UlastGroup[g]);
      std::cout << GridLogMessage << "QHMC-CORR-GROUP" << corr_tag << " traj " << traj << " step " << step
                << " group " << g << " first " << g0 << " last " << g1-1 << std::endl;
    }
    LinearOperatorBase<LatticeFermionD> &Acorr = old ? (LinearOperatorBase<LatticeFermionD> &)CountedPVdagMLast
                                                     : (LinearOperatorBase<LatticeFermionD> &)CountedPVdagM;
    if ( recoarsen ) {
      RealD t_rc = -usecond();
      Rebuild(O.CorrCoarseShift);
      t_rc = (t_rc+usecond())/1.0e6;
      std::cout << GridLogMessage << "QHMC-CORR-RECOARSEN" << corr_tag << " traj " << traj << " step " << step << " seconds " << t_rc << std::endl;
      // DiagCorrCoarseEig: the spectrum of P^dag A_1 P on the old basis, the V-cycle's coarse
      // operator.  Before the Solver is built, whose SetNrhs restores CorrNrhs
      if ( O.DiagCorrCoarseEig && Diag.DiagStep(step) ) {
        t_compare -= usecond();
        Diag.CoarseEig(traj,step,"-UPD");
        t_compare += usecond();
      }
    }
    auto MGcorr = P.MultiGrid;                                   // CorrFineNstep: a deeper smoother for the update only
    if ( O.CorrFineNstep ) MGcorr.FineSmoother.Nstep = O.CorrFineNstep;
    if ( !recoarsen && O.CorrCoarseShift != O.CoarseShift ) {   // the force solve's coarsening is reused
      std::cout << GridLogError << "CorrCoarseShift " << O.CorrCoarseShift << " != CoarseShift " << O.CoarseShift
                << ": needs the update's recoarsen (the A_1 update)" << std::endl;
      GRID_ASSERT(0);
    }
    const RealD corr_shift = recoarsen ? O.CorrCoarseShift : O.CoarseShift;
    std::unique_ptr<Solver_t> Solver;
    if ( old ) Solver.reset(new Solver_t(DdwfLast,DpvLast,DdwfLastF,DpvLastF,Coarsening,MGcorr,P.CorrNrhs,corr_shift));
    else       Solver.reset(new Solver_t(Ddwf,Dpv,DdwfF,DpvF,Coarsening,MGcorr,P.CorrNrhs,corr_shift));
    RealD mem_solver = FreeDeviceMB();
    RealD t_rhs = 0.0, t_M = 0.0, t_A = 0.0, t_QM = 0.0, t_QA = 0.0, t_gcr = 0.0;   // QHMC-UPDATE-TIME

    // No copy of the old basis (60 fine fields): Q is rebuilt from the current
    // V for each batch, so later batches project off a span in which earlier
    // vectors have already moved by O(eps).  w is O(eps), so this changes it at
    // O(eps^2), inside the first-order update.
    // Q is factored from GramV = V^dag V, which is kept current across the
    // batches: computed once per update (one innerProductMulti per vector),
    // then only the columns of the vectors the last batch changed.  Building
    // Q from V directly would take N(N+1)/2 single reductions per batch.
    Eigen::MatrixXcd GramV(n,n);
    std::vector<const LatticeFermionD *> Vp;
    for(auto &v : V) Vp.push_back(&v);
    auto GramColumn = [&](int j) {
      std::vector<ComplexD> ip;
      innerProductMulti(ip,Vp,V[j]);   // ip[i] = <V_i, V_j>
      for(int i=0;i<n;i++){
        GramV(i,j) = ip[i];
        GramV(j,i) = std::conj(GramV(i,j));
      }
      GramV(j,j) = GramV(j,j).real();
    };
    RealD t_gram = -usecond(), t_y = 0.0;   // init: GramV and Q; y = dA v and its projections
    for(int j=0;j<n;j++) GramColumn(j);
    t_gram += usecond();
    std::vector<LatticeFermionD> rhs(P.CorrNrhs,FGrid), w(P.CorrNrhs,FGrid), vold(P.CorrNrhs,FGrid);
    LatticeFermionD Aold(FGrid);
    RealD steps = 0.0;
    std::vector<RealD> resid(ng);
    std::vector<RealD> outside(ng);  // |(1-PP^dag) w| / |w|, P the blocked basis of the last rebuild; this group's vectors
    RealD rsum = 0.0, bsum = 0.0;
    t_corr_resid = 0.0;
    // x -> Q_b x = x - P P^dag x for one batch, with scratch the same size (overwritten)
    std::vector<typename Coarsening_t::CoarseVector> cb(O.CorrBlockProject ? P.CorrNrhs : 0,CGrids.Coarse5d);
    auto BlockComplement = [&](std::vector<LatticeFermionD> &x,std::vector<LatticeFermionD> &scratch) {
      Coarsening.MrhsProjectorL1.blockProject(x,cb);
      Coarsening.MrhsProjectorL1.blockPromote(scratch,cb);
      for(int r=0;r<P.CorrNrhs;r++) x[r] = x[r] - scratch[r];
      Coarsening.MrhsProjectorL1.ReleaseScratch();
    };
    RealD t_qb = 0.0;
    const bool clu = Diag.CorrClusterOn();   // DiagCorrCluster
    RealD t_clu = 0.0;
    if ( clu ) Diag.CorrClusterBegin(n);
    for(int b0=g0;b0<g1;b0+=P.CorrNrhs){
      t_gram -= usecond();
      SpanProjector<LatticeFermionD> Q(V,GramV);
      GRID_ASSERT( Q.Ok() );
      t_gram += usecond();
      t_y -= usecond();
      for(int r=0;r<P.CorrNrhs;r++){
        vold[r] = V[b0+r];
        CountedPVdagM.Op(vold[r],rhs[r]);
        PVdagMLast.Op(vold[r],Aold);
        rhs[r] = rhs[r] - Aold;
        if ( O.CorrProjectEnds<2 ) Q.Complement(rhs[r],rhs[r]);   // 2, 3: the unprojected dA v
      }
      if ( O.CorrBlockProject==2 ) BlockComplement(rhs,w);       // w is scratch: the solve starts from zero
      t_y += usecond();
      RealD t_batch = -usecond();
      RealD batch_steps = 0.0;
      {
        MrhsProjectedPreconditioner<LatticeFermionD> QM(Q,Solver->ThreeLevelPrecon,!O.CorrProjectEnds);
        RangeProjectedOperator<LatticeFermionD> QA(Q,Acorr,!O.CorrProjectEnds);
        MrhsPGCRNonHermitian<LatticeFermionD> GCR(O.CorrIterations ? 0.0 : P.CorrTol,O.CorrIterations ? 1 : P.CorrMaxRestarts,
                                                  QA,QM,O.CorrMmax ? O.CorrMmax : P.MultiGrid.Outer.Mmax,
                                                  O.CorrIterations ? O.CorrIterations : P.MultiGrid.Outer.Nstep);
        GCR.Name("Fcorrect");
        GCR.SetZeroGuess(1);
        GCR(rhs,w);
        batch_steps = GCR.steps;
        t_M += QM.t_M; t_QM += QM.t_Q; t_A += QA.t_A; t_QA += QA.t_Q;
      }
      t_batch = (t_batch+usecond())/1.0e6;
      // CorrProjectEnds: the residual of the solve as run, |b - A w| / |b| with b the right-hand
      // side (Q dA v for 1, dA v for 2 and 3), and |w|/|v| with the part in the span.  For 2 and 3
      // also the part of that residual outside the span, |Q (dA v - A w)| / |Q dA v|, which
      // says how well the solve resolved the out-of-span correction.  Then Q w, timed with
      // the solve
      RealD rsolve = 0.0, wfull = 0.0, rperp = -1.0;
      if ( O.CorrProjectEnds ) {
        t_corr_resid -= usecond();
        RealD bsolve = 0.0, rp = 0.0, bp = 0.0;
        for(int r=0;r<P.CorrNrhs;r++){
          (old ? PVdagMLast : PVdagM).Op(w[r],Aold);   // not counted
          Aold = rhs[r] - Aold;
          rsolve += norm2(Aold); bsolve += norm2(rhs[r]);
          wfull  += std::sqrt(norm2(w[r])/norm2(vold[r]))/P.CorrNrhs;
          if ( O.CorrProjectEnds>=2 ) {
            Q.Complement(Aold,Aold);   rp += norm2(Aold);
            Q.Complement(rhs[r],Aold); bp += norm2(Aold);
          }
        }
        rsolve = std::sqrt(rsolve/bsolve);
        if ( O.CorrProjectEnds>=2 ) rperp = std::sqrt(rp/bp);
        t_corr_resid += usecond();
        RealD t_end = -usecond();
        if ( O.CorrProjectEnds!=2 ) for(int r=0;r<P.CorrNrhs;r++) Q.Complement(w[r],w[r]);   // 2: w as solved
        t_end += usecond();
        t_QM += t_end;
        t_batch += t_end/1.0e6;
      }
      t_gcr += t_batch;
      steps += batch_steps*P.CorrNrhs/ng;
      // The true residual of each correction solve, |Q dA v - Q A Q w| / |Q dA v|
      t_corr_resid -= usecond();
      RealD rbatch = 0.0, bbatch = 0.0;
      {
        ProjectedLinearOperator<LatticeFermionD> QAQcheck(Q,old ? PVdagMLast : PVdagM);   // not counted
        for(int r=0;r<P.CorrNrhs;r++){
          QAQcheck.Op(w[r],Aold);
          Aold = rhs[r] - Aold;
          RealD rr = norm2(Aold), bb = norm2(rhs[r]);
          resid[b0-g0+r] = std::sqrt(rr/bb);
          rbatch += rr; bbatch += bb;
        }
      }
      rsum += rbatch; bsum += bbatch;
      // The part of each final w outside ran(P): only this part moves the coarse space
      {
        std::vector<RealD> loc, glob;
        BasisRepresentation<LatticeFermionD,typename Coarsening_t::CoarseVector>(Coarsening.MrhsProjectorL1,Q,FGrid,CGrids.Coarse5d,
                                                                                  w,P.CorrNrhs,loc,glob);
        for(int r=0;r<P.CorrNrhs;r++) outside[b0-g0+r] = loc[r];
      }
      // CorrCompare: kappa = |Q dA w| / |Q dA v| over the batch, the size of the term dA w the
      // first-order update drops, relative to the term it keeps.  Not counted
      RealD kappa = -1.0;
      if ( O.CorrCompare ) {
        LatticeFermionD dAw(FGrid);
        RealD kn = 0.0, kd = 0.0;
        for(int r=0;r<P.CorrNrhs;r++){
          PVdagM.Op(w[r],dAw);
          PVdagMLast.Op(w[r],Aold);
          dAw = dAw - Aold;
          Q.Complement(dAw,dAw);    kn += norm2(dAw);
          Q.Complement(rhs[r],dAw); kd += norm2(dAw);
        }
        kappa = std::sqrt(kn/kd);
      }
      t_corr_resid += usecond();
      // CorrBlockProject: keep only the part of w outside ran(P), the fraction just logged as
      // outside; rhs is no longer needed and is the scratch
      if ( O.CorrBlockProject ) {
        t_qb -= usecond();
        BlockComplement(w,rhs);
        t_qb += usecond();
      }
      if ( clu ) {   // w as it is added, v before it; kept out of update_seconds
        t_clu -= usecond();
        for(int r=0;r<P.CorrNrhs;r++) Diag.CorrClusterVector(b0+r,w[r],vold[r]);
        t_clu += usecond();
      }
      RealD wratio = 0.0;
      for(int r=0;r<P.CorrNrhs;r++){
        wratio += std::sqrt(norm2(w[r])/norm2(vold[r]))/P.CorrNrhs;
        V[b0+r] = vold[r] - w[r];
        V[b0+r] = V[b0+r]*std::pow(norm2(V[b0+r]),-0.5);
      }
      if ( b0+P.CorrNrhs < g1 ) {  // the next batch's Q: the columns of the vectors just changed
        t_gram -= usecond();
        for(int r=0;r<P.CorrNrhs;r++) GramColumn(b0+r);
        t_gram += usecond();
      }
      std::cout << GridLogMessage << "QHMC-CORRECT" << corr_tag << " traj " << traj << " step " << step << " first " << b0
                << " steps " << batch_steps << " seconds " << t_batch << " wratio " << wratio
                << " resid " << std::sqrt(rbatch/bbatch) << " rhs_norm2 " << bbatch
                << " solve_resid " << (O.CorrProjectEnds ? rsolve : std::sqrt(rbatch/bbatch))
                << " wfull " << (O.CorrProjectEnds ? wfull : wratio)
                << " solve_resid_perp " << rperp << " kappa " << kappa
                << " free_solver_MB " << mem_solver << " free_batch_MB " << FreeDeviceMB() << std::endl;
    }
    // CorrOrthonormalize: V -> V L^{-dag}, V^dag V = L L^dag, which is modified Gram-Schmidt in index
    // order.  basisRotate sets V[j] <- sum_k Qt(j,k) V[k] in place, so Qt(j,k) = (L^{-dag})_{kj}
    // = conj((L^{-1})_{jk}), lower triangular
    if ( O.CorrOrthonormalize ) {
      RealD t_ortho = -usecond();
      for(int j=n-P.CorrNrhs;j<n;j++) GramColumn(j);   // the last batch's columns, skipped above
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(GramV,Eigen::EigenvaluesOnly);
      RealD gmin = es.eigenvalues().minCoeff(), gmax = es.eigenvalues().maxCoeff();
      Eigen::LLT<Eigen::MatrixXcd> L(GramV);
      GRID_ASSERT( L.info()==Eigen::Success );
      Eigen::MatrixXcd Linv = L.matrixL().solve(Eigen::MatrixXcd::Identity(n,n));
      KSCoeffMat Qt(n);
      for(int j=0;j<n;j++) for(int k=0;k<n;k++) Qt(j,k) = ComplexD(Linv(j,k).real(),-Linv(j,k).imag());
      basisRotate(V,Qt,0,n,0,n,n);
      t_ortho += usecond();
      std::cout << GridLogMessage << "QHMC-ORTHO traj " << traj << " step " << step << " gram_cond " << gmax/gmin
                << " gram_min " << gmin << " gram_max " << gmax << " seconds " << t_ortho/1.0e6 << std::endl;
    }
    if ( clu ) {
      Diag.CorrClusterReport(traj,step,corr_tag,t_clu/1.0e6);
      t_compare += t_clu;
    }
    if ( O.CorrGroups>1 ) UlastGroup[g] = Umu;   // this group is now current at U
    std::cout << GridLogMessage << "QHMC-UPDATE-RESID" << corr_tag << " traj " << traj << " step " << step << " iterations " << steps
              << " resid " << std::sqrt(rsum/bsum) << " max " << *std::max_element(resid.begin(),resid.end())
              << " list " << BasisList(resid) << BasisStat("outside",outside)
              << " outside_list " << BasisList(outside) << std::endl;
    t_rhs = t_gram + t_y;
    // Seconds summed over the batches.  rhs: the init, init_gram (GramV and Q) plus init_y
    // (y = dA v, two applications of A per vector, and Q y); gcr: the solves,
    // of which vcycle, operator (A) and the Q after each are timed (CorrProjectEnds: q_precon
    // is the one Q on w); other: the rest of the GCR
    std::cout << GridLogMessage << "QHMC-UPDATE-TIME" << corr_tag << " traj " << traj << " step " << step << " iterations " << steps
              << " rhs " << t_rhs/1.0e6 << " init_gram " << t_gram/1.0e6 << " init_y " << t_y/1.0e6 << " gcr " << t_gcr << " vcycle " << t_M/1.0e6 << " operator " << t_A/1.0e6
              << " q_precon " << t_QM/1.0e6 << " q_operator " << t_QA/1.0e6
              << " other " << t_gcr-(t_M+t_A+t_QM+t_QA)/1.0e6 << " q_block " << t_qb/1.0e6
              << VcycleParts(Solver->ThreeLevelPrecon) << std::endl;
    return steps;
  }

  //////////////////////////////////////////////////////////////////////
  // Section 5: the update, rebuild, diagnostics and the passenger solve at
  // the field of an MD step
  //////////////////////////////////////////////////////////////////////
  void SolveAtU(int traj,int step,RealD t_MD,const Update_t &Update)
  {
    cur_traj = traj; cur_step = step;
    RealD t_import = -usecond();
    Ddwf.ImportGauge(Umu);
    Dpv.ImportGauge(Umu);
    precisionChange(UmuF,Umu);
    DdwfF.ImportGauge(UmuF);
    DpvF.ImportGauge(UmuF);
    t_import = (t_import+usecond())/1.0e6;
    Diag.DiagnoseBefore(traj,step);

    // CorrKick: noise on the basis right before the update, outside update_seconds
    if ( O.CorrKick>0.0 && updates_in_traj%O.CorrKickEvery==0 ) {
      RealD t_kick = -usecond();
      RealD null_prekick = InvarianceResidual((*Basis),PVdagM);
      KickBasis((*Basis),RNGkick,O.CorrKick,O.CorrKickShape=="site");
      basis_moved = true;
      RealD null_kicked = InvarianceResidual((*Basis),PVdagM);
      t_kick = (t_kick+usecond())/1.0e6;
      std::cout << GridLogMessage << "QHMC-KICK traj " << traj << " step " << step << " update " << updates_in_traj
                << " kick " << O.CorrKick << " shape " << O.CorrKickShape
                << " null_before " << null_prekick << " null_after " << null_kicked
                << " seconds " << t_kick << std::endl;
    }
    updates_in_traj++;

    RealD mem_start = FreeDeviceMB();
    RealD null_before = InvarianceResidual((*Basis),PVdagM);
    counter.Set("update");
    uint64_t m0 = counter.Get("update");
    RealD t_update = -usecond();
    t_compare = 0.0;
    RealD update_steps = Update(traj,step);
    basis_moved = true;
    t_update -= t_corr_resid + t_compare;
    t_update = (t_update+usecond())/1.0e6;
    uint64_t mv_update = counter.Get("update") - m0;
    RealD mem_update = FreeDeviceMB();

    // CorrCleanup: one shallow inverse-iteration pass per vector at U, after the whole update
    // (Pi_perp is rebuilt from the current basis for each batch) and outside update_seconds
    if ( O.CorrCleanup ) {
      RealD null_update = InvarianceResidual((*Basis),PVdagM);
      counter.Set("cleanup");
      uint64_t c0 = counter.Get("cleanup");
      RealD t_clean = -usecond();
      RefineBasisGCR((*Basis),CountedPVdagM,(int)Basis->size(),0.1,O.CorrCleanup);
      t_clean = (t_clean+usecond())/1.0e6;
      RealD null_clean = InvarianceResidual((*Basis),PVdagM);
      std::cout << GridLogMessage << "QHMC-CLEANUP traj " << traj << " step " << step << " restarts " << O.CorrCleanup
                << " null_before " << null_update << " null_after " << null_clean
                << " matvecs " << counter.Get("cleanup")-c0 << " seconds " << t_clean << std::endl;
    }

    RealD t_rebuild = -usecond();
    Rebuild(O.CoarseShift);
    t_rebuild = (t_rebuild+usecond())/1.0e6;
    Coarsening.CertifyCoarsening(PVdagM);
    if ( O.DiagCoarseEig && Diag.DiagStep(step) ) Diag.CoarseEig(traj,step);
    RealD mem_rebuild = FreeDeviceMB();
    RealD null_resid = InvarianceResidual((*Basis),PVdagM);
    RealD gram_cond  = SpanProjector<LatticeFermionD>((*Basis)).GramCondition();
    {
      // Fraction of each basis vector's norm^2 on each s slice (dimension 0 of the 5d grid):
      // the mean over the basis, and vector 0
      std::vector<RealD> sn, mean(P.Ls,0.0), first;
      for(int b=0;b<(int)Basis->size();b++){
        sliceNorm(sn,(*Basis)[b],0);
        RealD tot = 0.0;
        for(auto x : sn) tot += x;
        for(int s=0;s<P.Ls;s++) sn[s] /= tot;
        for(int s=0;s<P.Ls;s++) mean[s] += sn[s]/(int)Basis->size();
        if ( b==0 ) first = sn;
      }
      std::stringstream line;
      line << "QHMC-SPROFILE traj " << traj << " step " << step << " mean ";
      for(int s=0;s<P.Ls;s++) line << (s ? "," : "") << mean[s];
      line << " v0 ";
      for(int s=0;s<P.Ls;s++) line << (s ? "," : "") << first[s];
      std::cout << GridLogMessage << line.str() << std::endl;
    }
    Diag.Diagnose(traj,step);

    const bool mgsolve = step%O.SolveMGEvery==0;
    const bool cr      = Diag.DiagStep(step) && P.DiagCR>0;
    RealD t_solve = 0.0;
    if ( mgsolve || cr ) {
      t_solve = -usecond();
      Solver_t Solver(Ddwf,Dpv,DdwfF,DpvF,Coarsening,P.MultiGrid,P.Nrhs,O.CoarseShift);
      if ( cr ) {
        RealD t_cr = Diag.CompatibleRelaxation(traj,step,Solver.SmootherGCR);
        t_solve -= t_cr*1.0e6;
      }
      if ( mgsolve ) {
        for(int r=0;r<P.Nrhs;r++) mdsol[r]=Zero();
        Solver.Solve(mdsrc,mdsol);
        // Capped: the outer GCR used every step it is allowed (a solve converging on exactly
        // the last step also counts; harmless for a count of consecutive caps)
        auto &Fo = Solver.L1PGCR;
        if ( Fo.steps >= Fo.MaxIterations*Fo.nstep ) consecutive_caps++;
        else                                         consecutive_caps = 0;
        // The force solve's V-cycles by part, in s (fp64 and fp32 fine level; only one is used)
        auto &V64 = Solver.ThreeLevelPrecon; auto &V32 = Solver.ThreeLevelPreconF;
        std::cout << GridLogMessage << "QHMC-SOLVE-VCYCLE traj " << traj << " step " << step
                  << " vc_calls " << V64.Calls+V32.Calls << " vc_fine " << (V64.TimeFine+V32.TimeFine)/1.0e6
                  << " vc_project " << (V64.TimeProject+V32.TimeProject)/1.0e6 << " vc_coarse " << (V64.TimeCoarse+V32.TimeCoarse)/1.0e6
                  << " vc_promote " << (V64.TimePromote+V32.TimePromote)/1.0e6 << " vc_smooth " << (V64.TimeSmooth+V32.TimeSmooth)/1.0e6 << std::endl;
        if ( O.DiagCoarseEigInverse && Diag.DiagStep(step) ) t_solve -= CoarseEigInverse(Solver,traj,step)*1.0e6;
      }
      t_solve = (t_solve+usecond())/1.0e6;
    }
    RealD mem_solve = FreeDeviceMB();
    std::cout << GridLogMessage << "QHMC-SOLVE traj " << traj << " step " << step << " t_MD " << t_MD
              << " import_seconds " << t_import << " rebuild_seconds " << t_rebuild
              << " solve_seconds " << t_solve << " null_resid " << null_resid
              << " null_before " << null_before << " update_seconds " << t_update
              << " update_matvecs " << mv_update << " update_steps " << update_steps
              << " gram_cond " << gram_cond << " mg_solve " << mgsolve << std::endl;
    std::cout << GridLogMessage << "QHMC-MEM traj " << traj << " step " << step
              << " free_start_MB " << mem_start << " free_update_MB " << mem_update
              << " free_rebuild_MB " << mem_rebuild << " free_solve_MB " << mem_solve
              << " grid_cache_MB " << (MemoryManager::DeviceCacheBytes()>>20) << std::endl;
    ImportLast();
    if ( O.KillAfterCaps && consecutive_caps>=O.KillAfterCaps ) {
      std::cout << GridLogMessage << "QHMC-KILL traj " << traj << " step " << step << " consecutive_caps "
                << consecutive_caps << " -- ending the run" << std::endl;
      counter.Report("QHMC-MATVECS");
      Grid_finalize();
      std::exit(0);
    }
  }

  //////////////////////////////////////////////////////////////////////
  // Section 4: quenched trajectories, Ntraj per (TrajL,MDsteps) pair, with
  // Update before each passenger solve
  //////////////////////////////////////////////////////////////////////
  void Run(const Update_t &Update)
  {
    typedef PeriodicGimplR                     Gimpl;
    typedef NoSmearing<Gimpl>                  SmearingPolicy;
    typedef MinimumNorm2<Gimpl,SmearingPolicy> IntegratorType;
    IwasakiGaugeActionR GaugeAction(P.Beta);
    ActionLevel<LatticeGaugeField> Level1(1);
    Level1.push_back(&GaugeAction);
    ActionSet<LatticeGaugeField,NoHirep> FullSet;
    FullSet.push_back(Level1);
    GRID_ASSERT( P.TrajL.size()>0 && P.TrajL.size()==P.MDsteps.size() );

    auto SolvesIn = [&](int traj) -> bool {
      if ( P.SolveTraj.empty() ) return true;
      return std::find(P.SolveTraj.begin(),P.SolveTraj.end(),traj)!=P.SolveTraj.end();
    };

    std::cout.precision(15);
    LatticeGaugeField U0 = Umu;
    for(int s=0;s<P.TrajL.size();s++){
      RealD tau = P.TrajL[s];
      int   N   = P.MDsteps[s];
      IntegratorParameters MDpar(N,tau);
      SmearingPolicy Smearing;
      IntegratorType MD(UGrid,MDpar,FullSet,Smearing);

      for(int t=0;t<P.Ntraj;t++){
        if ( !P.Chain ) Umu = U0;
        LatticeGaugeField Ustart = Umu;
        const bool solves = SolvesIn(t);
        std::vector<LatticeFermionD> Vstart;
        if ( P.Ntraj>1 ) Vstart = (*Basis);
        updates_in_traj = 0;
        if ( O.CorrGroups>1 ) UlastGroup.assign(O.CorrGroups,Umu);   // every group current at the start
        ImportLast();
        if ( solves ) for(int r=0;r<P.Nrhs;r++) gaussian(RNG5,mdsrc[r]);
        RealD t_traj = -usecond();
        MD.refresh(Umu,sRNG,RNG4);
        RealD H0 = MD.Sinitial(Umu);
        std::cout << GridLogMessage << "QHMC-STEP 0 t_MD 0 plaquette "
                  << WilsonLoops<Gimpl>::avgPlaquette(Umu) << " seconds 0" << std::endl;

        RealD t_last = usecond();
        IntegrateWithHook(MD,Umu,[&](int step) {
          RealD t_step = (usecond()-t_last)/1.0e6;
          std::cout << GridLogMessage << "QHMC-STEP " << step << " t_MD " << step*tau/N
                    << " plaquette " << WilsonLoops<Gimpl>::avgPlaquette(Umu)
                    << " seconds " << t_step << std::endl;
          if ( solves && step%P.SolveEvery==0 ) SolveAtU(t,step,step*tau/N,Update);
          t_last = usecond();
        });

        RealD H1 = MD.S(Umu);
        RealD dH = H1 - H0;
        bool accept = MetropolisAccept(dH,sRNG);
        if ( !accept ) {
          Umu = Ustart;
          if ( !Vstart.empty() ) { (*Basis) = Vstart; basis_moved = true; }
        }
        t_traj = (t_traj+usecond())/1.0e6;
        std::cout << GridLogMessage << "QHMC-TRAJ tau " << tau << " N " << N << " traj " << t
                  << " H0 " << H0 << " H1 " << H1 << " dH " << dH
                  << " accept " << accept << " plaquette " << WilsonLoops<Gimpl>::avgPlaquette(Umu)
                  << " seconds " << t_traj << std::endl;
      }
    }
    counter.Report("QHMC-MATVECS");
  }
};

NAMESPACE_END(Grid);
