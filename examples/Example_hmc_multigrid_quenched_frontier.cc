/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./examples/Example_hmc_multigrid_quenched_frontier.cc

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
// Quenched HMC with the three-level mrhs PVdagM multigrid attached
// (Grid/algorithms/multigrid/PVdagMMultiGrid.h).  This is diagnostic test 1
// of the deflation-basis-in-HMC plan (research hub, projects/multigrid,
// writeups/deflation_basis_evolution):
//
//   1. generate the near-null basis on the starting configuration (timed, fine
//      matvecs counted) and save it, or load a saved one;
//   2. coarsen, build the dense bottom and certify, as Example_pvdagm_multigrid;
//   3. one mrhs and one single-RHS solve on that basis;
//   4. quenched trajectories: Iwasaki gauge action only, MinimumNorm2,
//      momentum refresh, MD, Metropolis.  No solve is attached to the MD yet;
//      every step logs MD time, plaquette and wall time.  TrajL and MDsteps are
//      paired lists, with Ntraj trajectories per pair.  With Chain 0 each one
//      starts from the starting configuration, with fresh momenta; with Chain 1
//      each continues from the end of the last one;
//   5. with Mode set, MG solves at the gauge field of the MD (the passenger):
//      every SolveEvery steps of the trajectories in SolveTraj (empty: all).
//      The solve does not feed back, so with fixed seeds every Mode sees the
//      same chain.  Sources are Gaussian, refreshed per trajectory.
//
//   Mode none        no solves in the MD
//   Mode frozen      the fine operators follow U; basis and coarse operators
//                    stay at the starting configuration
//   Mode recoarsen   the same, and the coarse operators are rebuilt at U on
//                    the frozen basis (needs Setup.RetainSubspace)
//   Mode refresh     the live basis gets RefreshPasses sloppy inverse-iteration
//                    passes per vector at U (RefreshTol, RefreshMaxOuter restarts
//                    of GCR(10,10)), then the same rebuild.  A rejected
//                    trajectory restores the basis of its start.
//                    RefreshOrthonormalise 1 orthonormalises the basis after
//                    each pass (subspace iteration).  RefreshKick > 0 adds
//                    Gaussian noise of that size relative to |v| to every
//                    vector once per update, before the first pass, from its
//                    own RNG so the MD sources are unchanged.  Large kicks
//                    tend to a fresh setup of RefreshPasses rounds.
//                    RefreshKickShape global: the noise is uniform over sites;
//                    site: it is shaped to |v(x)| site by site, so the kick is
//                    about RefreshKick relative to v everywhere, walls included.
//                    Each solve logs QHMC-SPROFILE, the basis norm per s slice.
//                    RefreshGroup n > 0 (rolling refresh): each update gives the
//                    full refresh above, noise included, to the next n vectors in
//                    turn, and RefreshRestPasses passes of RefreshRestMaxOuter
//                    restarts, without noise, to the others (QHMC-ROLLING).
//   Mode perturbative  the first-order update v -> v - w, (Q A Q) w = Q dA v,
//                    with dA = A(U) - A(U at the last update) and Q the
//                    projector off the basis: mrhs GCR in batches of CorrNrhs,
//                    preconditioned by the V-cycle from the last update, to
//                    CorrTol, at most CorrMaxRestarts restarts.  Q is rebuilt
//                    from the current basis for each batch (no copy of the
//                    old one), an O(eps^2) change.  Then the same rebuild and
//                    the same restore on rejection.
//                    CorrOperator new (default): A on the left is A(U), and the
//                    V-cycle has its fine level at U and its coarse operators
//                    from the last update.  CorrOperator old: A on the left is
//                    A(U at the last update), the operator the basis and the
//                    V-cycle were built for; equal at first order.
//                    CorrRecoarsen 1 (CorrOperator new only): the coarse
//                    operators are rebuilt on the current basis at U before
//                    the V-cycle is built, so it is consistent with A(U).
//                    CorrCompare 1 (optional): also the all-orders update from
//                    the same basis, and the angles between the spans
//                    (QHMC-COMPARE); see the optional parameters below.
//   Mode vcycle      one V-cycle per basis vector at every MD step, v -> M v / |M v|,
//                    M the three-level V-cycle (an approximate A^{-1}): one step
//                    of inverse iteration with the set-up MG, as Luscher's
//                    one-step update.  Reordered so one rebuild serves both: at
//                    each step the coarse operators are rebuilt at U on the
//                    basis from the last step, the force solve runs on them, and
//                    then that same MG, now entirely at U, updates the basis in
//                    batches of CorrNrhs.  So the solve at step n uses the basis
//                    updated at step n-1, and update_seconds on step n's
//                    QHMC-SOLVE line is the update made after its solve.
//   Mode control     no MG (RunMultiGrid 0): the same system PV^dag M x = b
//                    at U by Krylov.  PV^dag y = b by CG on PV^dag PV (y = PV z),
//                    then M x = y by red-black CG to Outer.Tol on the Schur
//                    system.  The true residual of PV^dag M is logged after.
//
// RunMultiGrid 0 skips 1-3, for an HMC-only scan of the integrator.
//
// Every parameter is in ONE serialisable struct, read from XML with
// --hmc-params, as in Example_pvdagm_multigrid.  The basis:
//
//   MultiGrid.Setup.SubspaceFile set    the file is LOADED, and must exist:
//                                       given a missing file, GetSubspace
//                                       would generate and save over that path.
//   MultiGrid.Setup.SubspaceFile empty  the basis is GENERATED, then saved to
//                                       SaveSubspace if that is set.  An
//                                       existing SaveSubspace stops the run
//                                       before generating.
//
//   NoiseBasis 1 then replaces the basis by normalised Gaussian noise, from
//   its own RNG, before coarsening: with Mode refresh at a fixed field, the
//   solve before the MD has k = 0 rounds of inverse iteration and MD step n
//   has k = n RefreshPasses.
//
#include <Grid/Grid.h>
#include <Grid/lattice/PaddedCell.h>
#include <Grid/stencil/GeneralLocalStencil.h>
#include <Grid/algorithms/iterative/PrecGeneralisedConjugateResidualNonHermitian.h>
#include <Grid/algorithms/multigrid/PVdagMMultiGrid.h>
#include "Example_mg_hmc.h"
#include "Example_mg_refine.h"
#include "Example_basis_diagnostics.h"

using namespace std;
using namespace Grid;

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

#ifndef NBASIS
#define NBASIS 60
#endif

#ifdef COARSE_SINGLE
typedef sTComplexF CoarseScalar_t;
#else
typedef sTComplexD CoarseScalar_t;
#endif

struct QuenchedHMCDriverParams : Serializable {
  GRID_SERIALIZABLE_CLASS_MEMBERS(QuenchedHMCDriverParams,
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
                                  int,         RunMultiGrid,    // 0: skip sections 1-3, HMC only
                                  std::vector<RealD>, TrajL,    // one (TrajL,MDsteps) pair per scan point
                                  std::vector<int>,   MDsteps,
                                  int,         Ntraj,           // trajectories per pair
                                  int,         Chain,           // 1: each trajectory continues from the last
                                  std::string, Mode,            // none, frozen, recoarsen, refresh, perturbative or control
                                  int,         SolveEvery,      // MD steps between solves
                                  std::vector<int>, SolveTraj,  // trajectories that get solves; empty: all
                                  RealD,       RefreshTol,      // Mode refresh: GCR tolerance per vector
                                  int,         RefreshMaxOuter, // Mode refresh: restarts of GCR(10,10) per vector
                                  int,         RefreshPasses,   // Mode refresh: inverse-iteration passes per update
                                  int,         RefreshOrthonormalise, // Mode refresh: 1 orthonormalises after each pass
                                  RealD,       RefreshKick,     // Mode refresh: noise once per update, before the first pass, relative to |v|; 0: none
                                  std::string, RefreshKickShape, // Mode refresh: global (uniform noise) or site (noise shaped to |v(x)|)
                                  int,         NoiseBasis,      // 1: replace the basis by Gaussian noise before coarsening (k = 0)
                                  RealD,       CorrTol,         // Mode perturbative: batch GCR tolerance
                                  int,         CorrMaxRestarts, // Mode perturbative: restarts of the Outer cycle per batch
                                  int,         CorrNrhs,        // Mode perturbative: batch size, divides the basis size
                                  std::string, CorrOperator,    // Mode perturbative: new (A(U) on the left) or old (A at the last update)
                                  int,         CorrRecoarsen,   // Mode perturbative, CorrOperator new: 1 rebuilds the coarse operators at U before the V-cycle
                                  std::string, CorrPrecon,      // Mode perturbative: mg (mrhs GCR, V-cycle) or none (plain GCR per vector)
                                  int,         CorrKrylovNstep, // CorrPrecon none: GCR(Nstep,Nstep), CorrMaxRestarts restarts
                                  int,         DiagEvery,       // >0: QHMC-DIAG basis diagnostics after setup and at solves with step%DiagEvery==0
                                  int,         DiagTest,        // DiagEvery: test vectors from fresh noise, made as the setup's; 0: none
                                  int,         DiagTestRegen,   // DiagEvery: 1 makes new test vectors at every diagnostic (moving field); 0 once, after setup
                                  int,         DiagReference,   // DiagEvery: fp32 reference basis for angles, pair_cos and ref_loc: 1 the starting basis; 2 (Mode refresh) the basis before each update; 0 none
                                  std::vector<int>, DiagTestRounds, // DiagTest: depths of the test vectors (rounds of inverse iteration), ascending
                                  int,         DiagBlockGram,   // DiagEvery: 1 adds the block Gram spectrum of the raw basis (QHMC-DIAG-GRAM)
                                  int,         DiagBlockNul,    // DiagEvery: 1 adds the block-resolved nulliness of the basis vectors (QHMC-DIAG-BNUL)
                                  int,         DiagCR,          // DiagEvery: sweeps of compatible relaxation with the fine smoother before each solve (QHMC-CR); 0: none
                                  int,         DiagCRVectors,   // DiagCR: noise vectors
                                  PVdagMMultiGridParams, MultiGrid);
  QuenchedHMCDriverParams()
    : Ls(24), Mass(0.00078), M5(1.8), MobiusB(1.5), MobiusC(0.5),
      Config(""), SaveSubspace(""), Nrhs(12), SolveSingleRHS(1),
      Beta(2.13), RunMultiGrid(1), TrajL({1.0}), MDsteps({20}), Ntraj(1), Chain(0),
      Mode("none"), SolveEvery(5), RefreshTol(0.1), RefreshMaxOuter(1), RefreshPasses(1), RefreshOrthonormalise(0), RefreshKick(0.0), RefreshKickShape("global"), NoiseBasis(0),
      CorrTol(1.0e-2), CorrMaxRestarts(4), CorrNrhs(12), CorrOperator("new"), CorrRecoarsen(0), CorrPrecon("mg"), CorrKrylovNstep(10),
      DiagEvery(0), DiagTest(10), DiagTestRegen(0), DiagReference(1), DiagTestRounds({3}), DiagBlockGram(0), DiagBlockNul(0), DiagCR(0), DiagCRVectors(2) {};
};

int main (int argc, char ** argv)
{
  Grid_init(&argc,&argv);

  QuenchedHMCDriverParams P;
  // Read only when present, outside QuenchedHMCDriverParams: Grid's reader aborts
  // on an absent int tag, and a job submitted before these existed writes a
  // parameter file without them.  Absent, each takes the value below.
  //   TwinUpdate        Mode refresh, DiagReference 2: at each diagnostic step every
  //                     basis vector is also refreshed without the kick, its twin F(v),
  //                     next to the run's F(v + eps eta) (QHMC-TWIN, QHMC-DIAG-TWIN-*)
  //   TwinBaseline      TwinUpdate: that many evenly spaced vectors also refresh their
  //                     noise alone, F(eta); 0: none
  //   TwinBaselineEvery TwinBaseline: at steps with step%TwinBaselineEvery==0
  //   SolveMGEvery      the MG solve at steps with step%SolveMGEvery==0 only; the update,
  //                     rebuild and diagnostics still run at every SolveEvery step
  //   CorrIterations    Mode perturbative, CorrPrecon mg: >0 takes exactly that many MG
  //                     iterations (GCR steps, one V-cycle each, no restart) per batch,
  //                     and CorrTol and CorrMaxRestarts are not used; 0: they are
  //   CorrProjectEnds   Mode perturbative, CorrPrecon mg: 1 solves A w = Q dA v with the plain
  //                     A and V-cycle and applies Q to w once, after the solve; 0: (Q A Q) w = Q dA v;
  //                     2: A w = dA v and v -> v - w with no projection anywhere (the
  //                     unprojected first-order update, a control for the projection);
  //                     3: A w = dA v with the plain A and V-cycle, then Q on w once (the
  //                     unprojected solve with the in-span part of w removed)
  //   CorrBlockProject  Mode perturbative, CorrPrecon mg: the blocked projector Q_b = 1 - P P^dag,
  //                     P the block-orthonormal basis of the last rebuild (the coarse space).
  //                     1: w -> Q_b w after the solve (and after any Q), so only the part of w
  //                     that moves the coarse space is kept; 2: also b -> Q_b b on the right-hand
  //                     side before the solve; 0: off
  //   KillAfterCaps     >0: end the run after that many consecutive force solves that hit the
  //                     outer MG iteration cap (QHMC-KILL line, then a clean exit, so the job
  //                     script still compacts the log); 0: off
  //   CorrFineNstep     Mode perturbative, CorrPrecon mg: >0 sets the fine smoother's GCR steps in
  //                     the update's V-cycle only (the force solve keeps MultiGrid.FineSmoother);
  //                     0: the same smoother as the force solve
  //   CorrOrthonormalize Mode perturbative, CorrPrecon mg: 1 orthonormalizes the basis after each
  //                     update, before the rebuild: modified Gram-Schmidt in index order, done as
  //                     V -> V L^{-dag} with V^dag V = L L^dag (Cholesky, from the update's Gram
  //                     matrix; one basisRotate).  ran(P) does not depend on the basis chosen
  //                     for span(V), so the rebuild gives the same coarse space; only the later
  //                     updates see the change.  QHMC-ORTHO logs the Gram condition before it; 0: off
  //   CorrCompare       Mode perturbative, CorrPrecon mg, CorrOperator old, CorrProjectEnds 0: 1 also runs,
  //                     from the same basis, the same update with A(U) on the left (CorrOperator new,
  //                     CorrRecoarsen 1).  That one solves Q A(U) Q w = Q dA v, the projection of the
  //                     exact equation A(U)(v - w) = A(U_last) v, so it differs from the first-order
  //                     update only by the term dA w the first-order update drops.  QHMC-COMPARE logs
  //                     the principal angles between the three spans; the run continues from the
  //                     first-order update.  QHMC-CORRECT then also logs kappa = |Q dA w|/|Q dA v| per
  //                     batch, the dropped term relative to the kept one.  0: off
  //   DiagCoarseEig     RunMultiGrid 1, DiagEvery > 0: >0 finds that many eigenvalues of the coarse operator
  //                     A_c = P^dag A P with the smallest real part, by Krylov-Schur at Nrhs 1,
  //                     after the setup and after each rebuild on a DiagEvery step
  //                     (QHMC-COARSE-EIG); 0: off
  //   DiagCoarseEigRestarts  DiagCoarseEig: the most Krylov-Schur restarts (default 40)
  //   DiagCoarseEigTol    DiagCoarseEig: convergence tolerance on the Ritz estimate, relative to the
  //                     largest eigenvalue (default 1e-6)
  //   DiagCoarseEigHarmonic  DiagCoarseEig: 1 uses harmonic Ritz values with shift 0 and keeps the
  //                     smallest |lambda| (EvalNormSmall), which targets eigenvalues near 0 better than
  //                     the standard Ritz values; 0: standard, smallest real part (default)
  //   BlockRepairTau    RunMultiGrid 1, a Mode that rebuilds: >0 replaces, after each MD step's solve,
  //                     the directions of the raw basis on a block whose normalised block-Gram
  //                     eigenvalue is below this with fresh content (QHMC-REPAIR, below); 0: off
  //   BlockRepairVectors  fresh vectors, and the most directions replaced per block (default 2)
  //   BlockRepairSource   0: MG sweeps f <- (1 - M A) f from noise; 1: Krylov inverse iteration from noise
  //   BlockRepairRounds   the sweeps (source 0) or inverse-iteration rounds (source 1) (default 3)
  //   RefreshGroup      Mode refresh: n > 0 kicks and fully refreshes only n vectors per update,
  //                     the next n in index order, wrapping round; n divides the basis size, so each
  //                     vector gets it every NBASIS/n updates; 0: every vector (default)
  //   RefreshRestPasses   RefreshGroup: passes on the other vectors, without the kick; 0 leaves them alone (default 3)
  //   RefreshRestMaxOuter RefreshGroup: restarts of GCR(10,10) in each of those passes (default 1)
  int RefreshGroup = 0, RefreshRestPasses = 3, RefreshRestMaxOuter = 1;
  int TwinUpdate = 0, TwinBaseline = 0, TwinBaselineEvery = 1, SolveMGEvery = 1, CorrIterations = 0, CorrProjectEnds = 0;
  int CorrBlockProject = 0, KillAfterCaps = 0, CorrFineNstep = 0, CorrOrthonormalize = 0, CorrCompare = 0;
  int DiagCoarseEig = 0, DiagCoarseEigRestarts = 40, DiagCoarseEigHarmonic = 0;
  RealD DiagCoarseEigTol = 1.0e-6;
  int BlockRepairVectors = 2, BlockRepairSource = 0, BlockRepairRounds = 3;
  RealD BlockRepairTau = 0.0;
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
        Grid_finalize(); return 0;
      }
      XmlReader RD(pfile);
      read(RD, "QuenchedHMCDriver", P);
      if ( RD.push("QuenchedHMCDriver") ) {
        std::vector<std::pair<std::string,int *> > optional({{"TwinUpdate",&TwinUpdate},{"TwinBaseline",&TwinBaseline},
                                                             {"TwinBaselineEvery",&TwinBaselineEvery},{"SolveMGEvery",&SolveMGEvery},
                                                             {"CorrIterations",&CorrIterations},{"CorrProjectEnds",&CorrProjectEnds},
                                                             {"CorrBlockProject",&CorrBlockProject},{"KillAfterCaps",&KillAfterCaps},
                                                             {"CorrFineNstep",&CorrFineNstep},{"CorrOrthonormalize",&CorrOrthonormalize},
                                                             {"CorrCompare",&CorrCompare},{"DiagCoarseEig",&DiagCoarseEig},
                                                             {"DiagCoarseEigRestarts",&DiagCoarseEigRestarts},
                                                             {"DiagCoarseEigHarmonic",&DiagCoarseEigHarmonic},
                                                             {"BlockRepairVectors",&BlockRepairVectors},
                                                             {"BlockRepairSource",&BlockRepairSource},
                                                             {"BlockRepairRounds",&BlockRepairRounds},
                                                             {"RefreshGroup",&RefreshGroup},
                                                             {"RefreshRestPasses",&RefreshRestPasses},
                                                             {"RefreshRestMaxOuter",&RefreshRestMaxOuter}});
        for(auto &o : optional) if ( RD.push(o.first) ) { RD.pop(); read(RD,o.first,*o.second); }
        if ( RD.push("BlockRepairTau") ) { RD.pop(); read(RD,"BlockRepairTau",BlockRepairTau); }
        if ( RD.push("DiagCoarseEigTol") ) { RD.pop(); read(RD,"DiagCoarseEigTol",DiagCoarseEigTol); }
        RD.pop();
      }
    }
    CheckValidity(P.MultiGrid);
    GRID_ASSERT( P.Mode=="none" || P.Mode=="frozen" || P.Mode=="recoarsen" || P.Mode=="refresh" || P.Mode=="perturbative" || P.Mode=="vcycle" || P.Mode=="control" );
    GRID_ASSERT( P.Mode=="none" || P.Mode=="control" || P.RunMultiGrid );
    GRID_ASSERT( (P.Mode!="recoarsen" && P.Mode!="refresh" && P.Mode!="perturbative" && P.Mode!="vcycle") || P.MultiGrid.Setup.RetainSubspace );
    GRID_ASSERT( (P.Mode!="perturbative" && P.Mode!="vcycle") || NBASIS%P.CorrNrhs==0 );
    GRID_ASSERT( P.CorrPrecon=="mg" || P.CorrPrecon=="none" );
    GRID_ASSERT( P.CorrOperator=="new" || P.CorrOperator=="old" );
    GRID_ASSERT( !P.CorrRecoarsen || P.CorrOperator=="new" );
    GRID_ASSERT( !P.DiagEvery || (P.RunMultiGrid && P.MultiGrid.Setup.RetainSubspace) );
    GRID_ASSERT( !P.DiagBlockGram || P.DiagEvery );
    if ( P.RefreshKickShape.empty() ) P.RefreshKickShape = "global";   // a parameter file from before RefreshKickShape
    GRID_ASSERT( P.RefreshKickShape=="global" || P.RefreshKickShape=="site" );
    GRID_ASSERT( P.DiagReference>=0 && P.DiagReference<=2 );
    GRID_ASSERT( (!P.DiagBlockNul && !P.DiagCR) || P.DiagEvery );
    GRID_ASSERT( P.DiagReference!=2 || P.Mode=="refresh" );
    GRID_ASSERT( P.DiagTestRounds.size()>0 && P.DiagTestRounds[0]>=1 );
    for(int d=1;d<P.DiagTestRounds.size();d++) GRID_ASSERT( P.DiagTestRounds[d]>P.DiagTestRounds[d-1] );
    // The twin refreshes each vector on its own, which is the run's refresh only without RefreshOrthonormalise
    GRID_ASSERT( !TwinUpdate || (P.Mode=="refresh" && P.RefreshKick>0.0 && P.DiagReference==2 && !P.RefreshOrthonormalise) );
    // A group's refresh does not orthonormalise and has no twin
    GRID_ASSERT( RefreshGroup>=0 && (!RefreshGroup || (P.Mode=="refresh" && NBASIS%RefreshGroup==0 && !P.RefreshOrthonormalise && !TwinUpdate)) );
    GRID_ASSERT( RefreshRestPasses>=0 && RefreshRestMaxOuter>=1 );
    GRID_ASSERT( !TwinBaseline || (TwinUpdate && TwinBaseline<=NBASIS && TwinBaselineEvery>=1) );
    GRID_ASSERT( SolveMGEvery>=1 );
    GRID_ASSERT( CorrIterations>=0 && (!CorrIterations || (P.Mode=="perturbative" && P.CorrPrecon=="mg")) );
    GRID_ASSERT( CorrProjectEnds==0 || (CorrProjectEnds>=1 && CorrProjectEnds<=3 && P.Mode=="perturbative" && P.CorrPrecon=="mg") );
    GRID_ASSERT( CorrBlockProject>=0 && CorrBlockProject<=2 && (!CorrBlockProject || (P.Mode=="perturbative" && P.CorrPrecon=="mg")) );
    GRID_ASSERT( KillAfterCaps>=0 );
    GRID_ASSERT( CorrFineNstep>=0 && (!CorrFineNstep || (P.Mode=="perturbative" && P.CorrPrecon=="mg")) );
    GRID_ASSERT( CorrOrthonormalize>=0 && CorrOrthonormalize<=1 && (!CorrOrthonormalize || (P.Mode=="perturbative" && P.CorrPrecon=="mg")) );
    GRID_ASSERT( CorrCompare>=0 && CorrCompare<=1 && (!CorrCompare || (P.Mode=="perturbative" && P.CorrPrecon=="mg" && P.CorrOperator=="old"
                                                                       && CorrProjectEnds==0 && !CorrBlockProject && !CorrOrthonormalize)) );
    GRID_ASSERT( DiagCoarseEig>=0 && (!DiagCoarseEig || (P.RunMultiGrid && P.DiagEvery)) );
    GRID_ASSERT( DiagCoarseEigRestarts>=1 && DiagCoarseEigTol>0.0 && (DiagCoarseEigHarmonic==0 || DiagCoarseEigHarmonic==1) );
    GRID_ASSERT( BlockRepairTau>=0.0 && (BlockRepairTau==0.0 || (P.RunMultiGrid && P.MultiGrid.Setup.RetainSubspace
                 && (P.Mode=="recoarsen" || P.Mode=="refresh" || P.Mode=="perturbative" || P.Mode=="vcycle"))) );
    GRID_ASSERT( BlockRepairVectors>=1 && BlockRepairRounds>=1 && (BlockRepairSource==0 || BlockRepairSource==1) );
    std::cout << GridLogMessage << "QuenchedHMCDriver parameters ("
              << (pfile.length() ? pfile : std::string("defaults")) << "):" << std::endl;
    std::cout << P << std::endl;
    std::cout << GridLogMessage << "QHMC-PARAMS-OPTIONAL TwinUpdate " << TwinUpdate << " TwinBaseline " << TwinBaseline
              << " TwinBaselineEvery " << TwinBaselineEvery << " SolveMGEvery " << SolveMGEvery
              << " CorrIterations " << CorrIterations << " CorrProjectEnds " << CorrProjectEnds
              << " CorrBlockProject " << CorrBlockProject << " KillAfterCaps " << KillAfterCaps
              << " CorrFineNstep " << CorrFineNstep << " CorrOrthonormalize " << CorrOrthonormalize
              << " CorrCompare " << CorrCompare << " DiagCoarseEig " << DiagCoarseEig
              << " DiagCoarseEigRestarts " << DiagCoarseEigRestarts << " DiagCoarseEigTol " << DiagCoarseEigTol
              << " DiagCoarseEigHarmonic " << DiagCoarseEigHarmonic
              << " RefreshGroup " << RefreshGroup << " RefreshRestPasses " << RefreshRestPasses << " RefreshRestMaxOuter " << RefreshRestMaxOuter
              << " BlockRepairTau " << BlockRepairTau << " BlockRepairVectors " << BlockRepairVectors
              << " BlockRepairSource " << BlockRepairSource << " BlockRepairRounds " << BlockRepairRounds << std::endl;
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
  GridParallelRNG RNGkick(FGrid); RNGkick.SeedFixedIntegers({9,10,11,12});  // Mode refresh kicks only
  GridParallelRNG RNGnoise(FGrid); RNGnoise.SeedFixedIntegers({13,14,15,16});  // NoiseBasis only
  GridSerialRNG   sRNG;        sRNG.SeedFixedIntegers({9,10,11,12});

  LatticeGaugeField Umu(UGrid);
  if ( P.Config.length() ) {
    std::cout << GridLogMessage << "Reading gauge field " << P.Config << std::endl;
    FieldMetaData header;
    NerscIO::readConfiguration(Umu,header,P.Config);
  } else {
    std::cout << GridLogMessage << "Hot start gauge field" << std::endl;
    SU<Nc>::HotConfiguration(RNG4,Umu);
  }

  //////////////////////////////////////////////////////////////////////
  // Basis files are checked before anything expensive runs
  //////////////////////////////////////////////////////////////////////
  auto FileExists = [&](const std::string &f) -> bool {
    uint64_t e=0;
    if ( FGrid->IsBoss() ){ std::ifstream s(f); e = s.good()?1:0; }
    FGrid->GlobalSum(e);
    return e!=0;
  };
  const std::string &SubspaceFile = P.MultiGrid.Setup.SubspaceFile;
  const int generate = ( SubspaceFile.length() == 0 );
  if ( P.RunMultiGrid && !generate && !FileExists(SubspaceFile) ) {
    std::cout << GridLogError << "SubspaceFile " << SubspaceFile << " does not exist" << std::endl;
    GRID_ASSERT(0);
  }
  if ( P.RunMultiGrid && generate && P.SaveSubspace.length() && FileExists(P.SaveSubspace) ) {
    std::cout << GridLogError << "SaveSubspace " << P.SaveSubspace << " exists; not overwriting" << std::endl;
    GRID_ASSERT(0);
  }

  MobiusFermionD Ddwf(Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,P.Mass,P.M5,P.MobiusB,P.MobiusC);
  MobiusFermionD Dpv (Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,1.0,   P.M5,P.MobiusB,P.MobiusC);

  typedef PVdagMLinearOperator<MobiusFermionD,LatticeFermionD> PVdagM_t;
  PVdagM_t PVdagM(Ddwf,Dpv);

  // A at the U of the last update, for dA in Mode perturbative
  MobiusFermionD DdwfLast(Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,P.Mass,P.M5,P.MobiusB,P.MobiusC);
  MobiusFermionD DpvLast (Umu,*FGrid,*FrbGrid,*UGrid,*UrbGrid,1.0,   P.M5,P.MobiusB,P.MobiusC);
  PVdagM_t PVdagMLast(DdwfLast,DpvLast);

  MatvecCounter counter;
  CountingLinearOperator<LatticeFermionD> CountedPVdagM(PVdagM,counter);
  CountingLinearOperator<LatticeFermionD> CountedPVdagMLast(PVdagMLast,counter);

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

  // The fp32 operators at the U of the last update: the fine level of the
  // correction's V-cycle under CorrOperator old
  LatticeGaugeFieldF UmuLastF(FGridsF.UGridF);
  UmuLastF = UmuF;
  MobiusFermionF DdwfLastF(UmuLastF,*FGridsF.FGridF,*FGridsF.FrbGridF,*FGridsF.UGridF,*FGridsF.UrbGridF,P.Mass,P.M5,P.MobiusB,P.MobiusC);
  MobiusFermionF DpvLastF (UmuLastF,*FGridsF.FGridF,*FGridsF.FrbGridF,*FGridsF.UGridF,*FGridsF.UrbGridF,1.0,   P.M5,P.MobiusB,P.MobiusC);
  // The last-update operators follow U, in both precisions
  auto ImportLast = [&]()
  {
    DdwfLast.ImportGauge(Umu);
    DpvLast.ImportGauge(Umu);
    precisionChange(UmuLastF,Umu);
    DdwfLastF.ImportGauge(UmuLastF);
    DpvLastF.ImportGauge(UmuLastF);
  };

  Coarsening_t  Coarsening(CGrids, FGridsF, P.MultiGrid.Setup);

  auto RunSolve = [&](int nr)
  {
    PVdagMMultiGridSolver<MobiusFermionD,MobiusFermionF,Coarsening_t> Solver(Ddwf,Dpv,DdwfF,DpvF,Coarsening,P.MultiGrid,nr);
    std::vector<LatticeFermionD> src(nr,FGrid), sol(nr,FGrid);
    for(int r=0;r<nr;r++){ gaussian(RNG5,src[r]); sol[r]=Zero(); }
    Solver.Solve(src,sol);
  };

  auto Rebuild = [&]()
  {
    Coarsening.Coarsen(PVdagM);
    Coarsening.BuildDenseBottom();
  };

  //////////////////////////////////////////////////////////////////////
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
  //                 measured before the update (Mode refresh, perturbative): the
  //                 gain from this update.  DiagTestRegen 1 makes the vectors at
  //                 the field of each diagnostic, before the update
  //   QHMC-DIAG-GRAM  section 3.2 (DiagBlockGram 1): per-block spectrum of the
  //                 column-normalised Gram of the raw basis, as quantiles over blocks,
  //                 with gmean = (det C_b)^{1/N} and the numerical ranks at 1e-2,
  //                 1e-3, 1e-4; QHMC-DIAG-GRAM-SPEC the typical sorted spectrum,
  //                 exp of the mean over blocks of log lambda_k
  // With DiagReference 2 (rolling: the reference is the basis before this update):
  //   QHMC-OVERLAP    during the update, |<v_old|v>|/(|v_old| |v|) per vector after
  //                 the kick and after each pass
  //   pair_cos        the same after the update, on the QHMC-DIAG line
  //   QHMC-DIAG-ANGLES section 3.3 (with DiagBlockGram 1 at the previous step too):
  //                 principal angles between the old and new block spans, per block
  //   QHMC-DIAG-BNUL  (DiagBlockNul 1): ||A v_i||_b/||v_i||_b, the nulliness of each
  //                 basis vector measured on each block (A on the whole vector): per
  //                 block the min, median and max over the vectors, as quantiles over
  //                 blocks, the counts of vectors below 0.02, 0.05, 0.1, and the
  //                 typical sorted local spectrum
  //   QHMC-CR         (DiagCR > 0): compatible relaxation, the solver's fine smoother
  //                 on A e = 0 with (1 - P P^dag) after each sweep, from DiagCRVectors
  //                 noise vectors: ||e_k||/||e_{k-1}|| and ||A e_k||/||A e_{k-1}|| per sweep
  // With TwinUpdate 1 (DiagReference 2), F the refresh, v a basis vector before the
  // update and eta its kick:
  //   QHMC-TWIN-KICK  rnorm of v, of eta and of v + eps eta, and cos(v, v + eps eta)
  //   QHMC-TWIN       after each pass: cos(F(v + eps eta), F(v)) and the rnorm and GCR
  //                 steps of both; with the baseline, also cos(F(v + eps eta), F(eta)),
  //                 cos(F(v), F(eta)), and the rnorm and steps of F(eta)
  //   QHMC-DIAG-TWIN-GRAM, -TWIN-ANGLES, -TWIN-GLOB (DiagBlockGram 1): the block and
  //                 global Gram of the twin basis F(V), the collapse without the kick;
  //                 principal angles between its block spans and the run's; and
  //                 between the two global spans
  // The twin basis is NBASIS fp32 fields; the per-vector work 5 fp64 fields more.
  // Uses PVdagM, not the counted operator, so update_matvecs is unchanged.
  // Device memory: the reference is NBASIS fp32 fields (half the basis), the
  // test vectors DiagTest x (number of depths) fp32 fields and DiagTest fp64
  // fields while they are made, the chunks of the projections 2 x 10 fp64
  // fields more while they run.
  //////////////////////////////////////////////////////////////////////
  GridParallelRNG RNGtest(FGrid); RNGtest.SeedFixedIntegers({17,18,19,20});  // diagnostic test vectors only
  GridParallelRNG RNGcr(FGrid);   RNGcr.SeedFixedIntegers({21,22,23,24});    // compatible relaxation only
  std::vector<LatticeFermionF> DiagRef;
  std::vector<LatticeFermionF> DiagT;      // DiagTest vectors per depth, depth-major
  bool DiagTFresh = false;                 // made at this field, before an update, not yet measured after it
  Eigen::MatrixXcd DiagGW;
  std::vector<Eigen::MatrixXcd> DiagGramKeep;   // per-block Grams of the basis at the last QHMC-DIAG-GRAM
  std::vector<Eigen::MatrixXcd> DiagGramRef;    // the same for the rolling reference, when they match it
  int DiagBasisVersion = 0;                     // counts the updates of the basis
  int DiagGramVersion  = -1;                    // DiagBasisVersion when DiagGramKeep was taken
  std::vector<LatticeFermionF> TwinF;           // TwinUpdate: the twin basis F(V) of the last update
  int TwinVersion      = -1;                    // DiagBasisVersion of the basis TwinF was refreshed next to
  const int DiagChunk = 10;
  GridCartesian *BlockGrid = (P.DiagEvery || BlockRepairTau>0.0) ? BasisBlockGrid(FGrid,CGrids.Coarse5d) : nullptr;
  auto DiagStep = [&](int step) -> bool { return P.DiagEvery && step%P.DiagEvery==0; };

  //////////////////////////////////////////////////////////////////////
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
  // The Krylov-Schur run uses Nk = 3 DiagCoarseEig, Nm = 6 DiagCoarseEig, at most
  // DiagCoarseEigRestarts restarts and tolerance DiagCoarseEigTol relative to the largest
  // eigenvalue; with DiagCoarseEigHarmonic 1, harmonic Ritz values with shift 0 and the
  // smallest |lambda| kept.  ritz_est is its Ritz estimate per eigenvalue, and nconv the
  // number of them below the tolerance: lam and u are eigenpairs only where resid << |lam|.
  // The caller's Nrhs is restored by the next solver's SetNrhs.
  //////////////////////////////////////////////////////////////////////
  auto CoarseEig = [&](int traj,int step)
  {
    typedef Coarsening_t::CoarseVector       CVec;
    typedef Coarsening_t::CoarseCoarseVector CCVec;
    RealD t_ce = -usecond();
    const int nev = DiagCoarseEig, nk = 3*DiagCoarseEig, nm = 6*DiagCoarseEig, restarts = DiagCoarseEigRestarts;
    const RealD tol = DiagCoarseEigTol;
    Coarsening.SetNrhs(1);
    GridBase *cg = Coarsening.CMrhs;
    NonHermitianLinearOperator<Coarsening_t::CoarseOperator,CVec> LinOpC(Coarsening.CoarseOpPV);
    KrylovSchur<CVec> KS(LinOpC,cg,tol,DiagCoarseEigHarmonic ? EvalNormSmall : EvalReSmall);
    CVec v0(cg);
    GridParallelRNG eRNG(cg); eRNG.SeedFixedIntegers(std::vector<int>({31,32,33,34}));
    gaussian(eRNG,v0);
    ComplexD shift0(0.0,0.0);
    if ( DiagCoarseEigHarmonic ) KS(v0,restarts,nm,nk,nev,&shift0);
    else                         KS(v0,restarts,nm,nk,nev);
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
    BasisBlockGram<LatticeFermionD>(Coarsening.rawNull,FGrid,BlockGrid,lmin,kappa,deff,pres,gmean,
                                    std::vector<RealD>({1.0e-2}),grank,logspec,glspec);
    std::vector<int64_t> byl(lmin.size());
    for(size_t b=0;b<byl.size();b++) byl[b] = b;
    std::sort(byl.begin(),byl.end(),[&](int64_t a,int64_t b){ return lmin[a] < lmin[b]; });
    std::vector<RealD> lrank(lmin.size());
    for(size_t r=0;r<byl.size();r++) lrank[byl[r]] = RealD(r)/byl.size();
    LatticeComplexD ipb(BlockGrid);
    std::vector<ComplexD> locb;
    std::vector<RealD> wloc, w;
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
        loc << "QHMC-COARSE-EIG-LOC traj " << traj << " step " << step << " vec " << k
            << " w_top10 " << w10 << " w_lmin10 " << wl10 << " w_lmin100 " << wl100 << " top ";
        Coordinate c(BlockGrid->Nd());
        for(int i=0;i<10;i++){
          Lexicographic::CoorFromIndex(c,top[i],BlockGrid->FullDimensions());
          loc << (i ? "," : "");
          for(int d=0;d<BlockGrid->Nd();d++) loc << (d ? "." : "") << c[d];
          loc << ":" << w[top[i]] << ":" << lmin[top[i]] << ":" << lrank[top[i]];
        }
        std::cout << GridLogMessage << loc.str() << std::endl;
      }
    }
    t_ce = (t_ce+usecond())/1.0e6;
    std::cout << GridLogMessage << "QHMC-COARSE-EIG traj " << traj << " step " << step << " nev " << n
              << " seconds " << t_ce << " nconv " << nconv << " ritz_est " << BasisList(ritz)
              << " lam_re " << BasisList(lre) << " lam_im " << BasisList(lim) << " resid " << BasisList(res)
              << " cc " << BasisList(ccf) << " pr " << BasisList(pr) << " rnorm " << BasisList(rn) << std::endl;
  };
  //////////////////////////////////////////////////////////////////////
  // QHMC-REPAIR (BlockRepairTau > 0): after each MD step's solve, the nearly
  // dependent directions of the raw basis on each block are replaced with fresh
  // content.  On block b, with D_b = diag G_b and the normalised block Gram
  //   C_b = D_b^{-1/2} G_b D_b^{-1/2} = sum_k lambda_k g_k g_k^dag   (lambda ascending),
  // a direction with lambda_k < BlockRepairTau is nearly a combination of the
  // others, and the coarsening's block orthonormalisation scales it up by
  // 1/sqrt(lambda_k).  The fresh vectors f_q, q < BlockRepairVectors:
  //   BlockRepairSource 0  Gaussian, then BlockRepairRounds sweeps of the MG on
  //                        A x = 0, f <- (1 - M A) f renormalised: what survives
  //                        is the error the current MG reduces least
  //   BlockRepairSource 1  Gaussian, then BlockRepairRounds rounds of inverse
  //                        iteration f <- A^{-1} f by unpreconditioned GCR(10,10) to
  //                        5e-4, as the setup and the diagnostic test vectors
  //                        (BasisTestVectors; bracketed by QHMC-TESTGEN lines)
  // On each block f_q is projected off span{V_b D_b^{-1/2} g_k : lambda_k >= tau}
  // and off the earlier f_p, normalised on b to fhat_q, and replaces direction q:
  //   v_j <- v_j + sqrt(D_jj) conj(g_q,j) fhat_q,
  // so that C_b gains g_q g_q^dag (lambda_q -> about lambda_q + 1) and its other
  // eigenpairs are unchanged.  At most BlockRepairVectors directions per block; a
  // pair (b,q) with |P f_q|_b/|f_q|_b < 1e-3 (f_q already in the span) is skipped.
  // The vectors are then renormalised.  QHMC-REPAIR: blocks (with a direction
  // below tau), dirs (replaced), beyond (below tau, past BlockRepairVectors),
  // skipped; ratio_min/med, |P f|_b/|f|_b over the replaced pairs; rho, |f| after
  // each sweep per vector (source 0); lmin quantiles
  // (p0,p10,p50) and the ten lowest-lmin blocks before and after; seconds.
  //////////////////////////////////////////////////////////////////////
  GridParallelRNG RNGrepair(FGrid); RNGrepair.SeedFixedIntegers({35,36,37,38});   // BlockRepair only
  auto BlockRepair = [&](int traj,int step)
  {
    typedef std::complex<double> cplx;
    const RealD tau = BlockRepairTau, ratio_floor = 1.0e-3;
    const int m = BlockRepairVectors;
    std::vector<LatticeFermionD> &V = Coarsening.rawNull;
    const int n = V.size();
    const int nloc = BlockGrid->lSites();
    const std::vector<RealD> qs({0.0,0.1,0.5});
    RealD t_all = -usecond(), t_gram = -usecond(), t_fresh = 0.0, t_apply = 0.0;
    std::vector<RealD> lmin, kappa, deff, pres, gmean, logspec, glspec;
    std::vector<std::vector<RealD> > grank;
    std::vector<Eigen::MatrixXcd> Gb;
    BasisBlockGram<LatticeFermionD>(V,FGrid,BlockGrid,lmin,kappa,deff,pres,gmean,std::vector<RealD>({tau}),
                                    grank,logspec,glspec,&Gb);
    const std::vector<RealD> lq0 = BasisQuantiles(lmin,qs);
    const std::string worst0 = BasisBlockWorst(BlockGrid,lmin,10,false);
    // The local blocks with a direction below tau: D^{-1/2}, the eigenpairs of C_b, the count below tau
    std::vector<int> fl, cnt;
    std::vector<Eigen::VectorXd> sc, ev;
    std::vector<Eigen::MatrixXcd> gv;
    RealD nblocks = 0.0, nbeyond = 0.0, ndirs = 0.0, nskip = 0.0;
    for(int b=0;b<nloc;b++){
      Eigen::VectorXd s = Gb[b].diagonal().real().cwiseSqrt().cwiseInverse();
      Eigen::MatrixXcd C = s.cast<cplx>().asDiagonal() * Gb[b] * s.cast<cplx>().asDiagonal();
      C = 0.5*(C + C.adjoint());
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es0(C,Eigen::EigenvaluesOnly);
      if ( es0.eigenvalues()(0) >= tau ) continue;
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(C);
      int c = 0;
      while ( c<n && es.eigenvalues()(c)<tau ) c++;
      fl.push_back(b); cnt.push_back(c); sc.push_back(s);
      ev.push_back(es.eigenvalues()); gv.push_back(es.eigenvectors());
      nblocks += 1.0; nbeyond += std::max(0,c-m);
    }
    Gb.clear(); Gb.shrink_to_fit();
    BlockGrid->GlobalSum(nblocks);
    BlockGrid->GlobalSum(nbeyond);
    t_gram += usecond();
    std::vector<RealD> ratios;
    std::vector<std::vector<RealD> > rho(m);
    std::vector<RealD> lq1 = lq0;
    std::string worst1 = worst0;
    if ( nblocks > 0.0 ) {
      // The fresh vectors
      t_fresh = -usecond();
      std::vector<LatticeFermionD> f(m,FGrid);
      if ( BlockRepairSource==0 ) {
        std::vector<LatticeFermionD> Af(m,FGrid), Mf(m,FGrid);
        PVdagMMultiGridSolver<MobiusFermionD,MobiusFermionF,Coarsening_t> RSolver(Ddwf,Dpv,DdwfF,DpvF,Coarsening,P.MultiGrid,m);
        for(int q=0;q<m;q++){ gaussian(RNGrepair,f[q]); f[q] = f[q]*std::pow(norm2(f[q]),-0.5); }
        for(int r=0;r<BlockRepairRounds;r++){
          for(int q=0;q<m;q++) PVdagM.Op(f[q],Af[q]);
          RSolver.ThreeLevelPrecon(Af,Mf);
          for(int q=0;q<m;q++){
            f[q] = f[q] - Mf[q];
            RealD nf = norm2(f[q]);
            rho[q].push_back(std::sqrt(nf));
            f[q] = f[q]*std::pow(nf,-0.5);
          }
        }
      } else {
        BasisTestVectors<LatticeFermionD,LatticeFermionD>(f,std::vector<int>({BlockRepairRounds}),PVdagM,FGrid,RNGrepair);
      }
      t_fresh += usecond();
      // Project, then replace
      t_apply = -usecond();
      const int nf = fl.size();
      LatticeComplexD ip(BlockGrid), coef(BlockGrid);
      std::vector<ComplexD> loc;
      std::vector<TComplexD> cs(nloc);
      auto Upload = [&](const std::vector<cplx> &x) {           // x on the flagged blocks, zero elsewhere
        for(int b=0;b<nloc;b++) cs[b] = Zero();
        for(int i=0;i<nf;i++) cs[fl[i]]()()() = ComplexD(x[i].real(),x[i].imag());
        vectorizeFromLexOrdArray(cs,coef);
      };
      auto BlockIP = [&](const LatticeFermionD &a, const LatticeFermionD &c, std::vector<cplx> &x) {  // <a|c>_b
        blockInnerProductD(ip,a,c);
        BasisBlockLocal(ip,loc);
        x.resize(nf);
        for(int i=0;i<nf;i++) x[i] = loc[fl[i]];
      };
      std::vector<std::vector<char> > use(m,std::vector<char>(nf,0));
      std::vector<std::vector<RealD> > fnorm(m,std::vector<RealD>(nf,0.0));   // |P f_q|_b
      std::vector<std::vector<RealD> > rloc(m,std::vector<RealD>(nloc,0.0));  // |P f_q|_b/|f_q|_b
      std::vector<cplx> x, y(nf), n0, n1;
      for(int q=0;q<m;q++){
        BlockIP(f[q],f[q],n0);
        // Off span{V_b D^{-1/2} g_k : lambda_k >= tau}: f -= V_b y, y = D^{-1/2} sum_k g_k g_k^dag D^{-1/2} V_b^dag f / lambda_k
        std::vector<Eigen::VectorXcd> h(nf,Eigen::VectorXcd(n)), yv(nf);
        for(int j=0;j<n;j++){
          BlockIP(V[j],f[q],x);
          for(int i=0;i<nf;i++) h[i](j) = x[i];
        }
        for(int i=0;i<nf;i++){
          Eigen::VectorXcd u = sc[i].cast<cplx>().cwiseProduct(h[i]);
          Eigen::VectorXcd c = Eigen::VectorXcd::Zero(n);
          for(int k=cnt[i];k<n;k++) c += gv[i].col(k) * (gv[i].col(k).dot(u) / ev[i](k));
          yv[i] = sc[i].cast<cplx>().cwiseProduct(c);
        }
        for(int j=0;j<n;j++){
          for(int i=0;i<nf;i++) y[i] = -yv[i](j);
          Upload(y);
          blockZAXPY(f[q],coef,V[j],f[q]);
        }
        // Off the earlier fresh vectors, where they are used
        for(int p=0;p<q;p++){
          BlockIP(f[p],f[q],x);
          for(int i=0;i<nf;i++) y[i] = use[p][i] ? -x[i]/(fnorm[p][i]*fnorm[p][i]) : cplx(0.0);
          Upload(y);
          blockZAXPY(f[q],coef,f[p],f[q]);
        }
        BlockIP(f[q],f[q],n1);
        for(int i=0;i<nf;i++){
          if ( q>=cnt[i] ) continue;
          RealD r = std::sqrt(n1[i].real()/n0[i].real());
          if ( r<ratio_floor ) { nskip += 1.0; continue; }
          use[q][i] = 1; fnorm[q][i] = std::sqrt(n1[i].real()); rloc[q][fl[i]] = r; ndirs += 1.0;
        }
      }
      // v_j += sqrt(D_jj) conj(g_q,j) fhat_q on each block where q is used
      for(int j=0;j<n;j++){
        for(int q=0;q<m;q++){
          for(int i=0;i<nf;i++) y[i] = use[q][i] ? std::conj(gv[i](j,q))/(sc[i](j)*fnorm[q][i]) : cplx(0.0);
          Upload(y);
          blockZAXPY(V[j],coef,f[q],V[j]);
        }
        V[j] = V[j]*std::pow(norm2(V[j]),-0.5);
      }
      DiagBasisVersion++;
      BlockGrid->GlobalSum(ndirs);
      BlockGrid->GlobalSum(nskip);
      for(int q=0;q<m;q++){
        std::vector<RealD> all;
        BasisBlockGather(BlockGrid,rloc[q],all);
        for(auto r : all) if ( r>0.0 ) ratios.push_back(r);
      }
      t_apply += usecond();
      // After
      t_gram -= usecond();
      BasisBlockGram<LatticeFermionD>(V,FGrid,BlockGrid,lmin,kappa,deff,pres,gmean,std::vector<RealD>({tau}),
                                      grank,logspec,glspec);
      lq1 = BasisQuantiles(lmin,qs);
      worst1 = BasisBlockWorst(BlockGrid,lmin,10,false);
      t_gram += usecond();
    }
    std::vector<RealD> rq = ratios.size() ? BasisQuantiles(ratios,std::vector<RealD>({0.0,0.5})) : std::vector<RealD>({0.0,0.0});
    std::ostringstream rs;
    for(int q=0;q<m;q++) rs << (q ? ";" : "") << BasisList(rho[q]);
    t_all = (t_all+usecond())/1.0e6;
    std::cout << GridLogMessage << "QHMC-REPAIR traj " << traj << " step " << step << " tau " << tau
              << " source " << (BlockRepairSource ? "krylov" : "mg") << " blocks " << nblocks << " dirs " << ndirs
              << " beyond " << nbeyond << " skipped " << nskip << " ratio_min " << rq[0] << " ratio_med " << rq[1]
              << " rho " << (BlockRepairSource ? std::string("-") : rs.str())
              << " lmin_before " << BasisList(lq0) << " lmin_after " << BasisList(lq1)
              << " worst_before " << worst0 << " worst_after " << worst1
              << " seconds " << t_all << " gram " << t_gram/1.0e6 << " fresh " << t_fresh/1.0e6
              << " apply " << t_apply/1.0e6 << std::endl;
  };
  // Principal cosines as mean sin^2, smallest cosine, and counts above 0.99 and 0.9
  auto PrincipalStats = [&](const std::vector<RealD> &cosv) -> std::string
  {
    RealD sin2 = 0.0;
    int n99 = 0, n90 = 0;
    for(auto c : cosv){ sin2 += (1.0-c*c)/cosv.size(); n99 += (c>0.99); n90 += (c>0.9); }
    std::ostringstream s;
    s.precision(6);
    s << " sin2_mean " << sin2 << " cos_min " << cosv.back() << " n_cos99 " << n99 << " n_cos90 " << n90;
    return s.str();
  };
  // QHMC-DIAG-<tag>, -SPEC, -GSPEC and -LIST: the block and global Gram of a basis W,
  // fp64 or fp32; keep receives its per-block Grams and G its global Gram
  auto ReportGram = [&](const std::string &tag,int traj,int step,auto &W,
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
  };
  // QHMC-DIAG-<tag> and -LIST: principal angles between the block spans of W (its
  // per-block Grams GW) and of the current basis V (its per-block Grams GV)
  auto ReportAngles = [&](const std::string &tag,int traj,int step,std::vector<LatticeFermionF> &W,
                          const std::vector<Eigen::MatrixXcd> &GW,std::vector<LatticeFermionD> &V,
                          const std::vector<Eigen::MatrixXcd> &GV)
  {
    RealD t_ang = -usecond();
    std::vector<RealD> sin2, cmin;
    BasisBlockAngles(W,GW,V,GV,BlockGrid,1.0e-10,sin2,cmin);
    t_ang = (t_ang+usecond())/1.0e6;
    std::vector<RealD> qs = BasisQuantiles(sin2,{0.1,0.5,0.9,1.0});
    std::vector<RealD> qc = BasisQuantiles(cmin,{0.0,0.1,0.5});
    std::cout << GridLogMessage << "QHMC-DIAG-" << tag << " traj " << traj << " step " << step
              << " sin2_p10 " << qs[0] << " sin2_p50 " << qs[1] << " sin2_p90 " << qs[2] << " sin2_max " << qs[3]
              << " cmin_p0 " << qc[0] << " cmin_p10 " << qc[1] << " cmin_p50 " << qc[2]
              << " seconds " << t_ang << std::endl;
    std::cout << GridLogMessage << "QHMC-DIAG-" << tag << "-LIST traj " << traj << " step " << step
              << " sin2_worst " << BasisBlockWorst(BlockGrid,sin2,10,true) << std::endl;
  };
  auto MakeTest = [&]()
  {
    DiagT.assign(P.DiagTest*P.DiagTestRounds.size(),LatticeFermionF(FGridsF.FGridF));
    BasisTestVectors(DiagT,P.DiagTestRounds,PVdagM,FGrid,RNGtest);
    DiagTFresh = true;
  };
  // The test vectors against the current coarsening: one QHMC-DIAG-<tag> line
  // and one -LIST line per depth
  auto MeasureTest = [&](const std::string &tag,int traj,int step,SpanProjector<LatticeFermionD> *Q)
  {
    for(int d=0;d<P.DiagTestRounds.size();d++){
      RealD t_meas = -usecond();
      std::vector<RealD> defect, adefect, glob, rnorm, p50, p90, bmax;
      std::vector<std::vector<RealD> > blocks;
      BasisDefect<LatticeFermionD,Coarsening_t::CoarseVector>(Coarsening.MrhsProjectorL1,PVdagM,Q,FGrid,CGrids.Coarse5d,BlockGrid,
                                                               DiagT,d*P.DiagTest,P.DiagTest,DiagChunk,
                                                               defect,adefect,glob,rnorm,blocks);
      std::vector<LatticeFermionD> tf(P.DiagTest,FGrid);
      std::vector<RealD> trnorm, rq;                                // rq = |<t|A t>|/||t||^2
      for(int i=0;i<P.DiagTest;i++) BasisFieldCopy(DiagT[d*P.DiagTest+i],tf[i]);
      BasisNulliness(tf,PVdagM,trnorm,rq);
      std::string worst;
      for(auto &b : blocks){
        std::vector<RealD> q = BasisQuantiles(b,{0.5,0.9,1.0});
        p50.push_back(q[0]); p90.push_back(q[1]); bmax.push_back(q[2]);
        worst += (worst.size() ? "," : "") + BasisBlockWorst(BlockGrid,b,1,true);
      }
      t_meas = (t_meas+usecond())/1.0e6;
      std::ostringstream line, list;
      line << "QHMC-DIAG-" << tag << " traj " << traj << " step " << step << " rounds " << P.DiagTestRounds[d]
           << BasisStat("defect",defect) << BasisStat("adefect",adefect);
      if ( Q ) line << BasisStat("glob",glob);
      line << BasisStat("rnorm",rnorm) << BasisStat("blk_p50",p50) << BasisStat("blk_p90",p90) << BasisStat("blk_max",bmax)
           << " seconds " << t_meas;
      list << "QHMC-DIAG-" << tag << "-LIST traj " << traj << " step " << step << " rounds " << P.DiagTestRounds[d]
           << " defect " << BasisList(defect) << " adefect " << BasisList(adefect);
      if ( Q ) list << " glob " << BasisList(glob);
      list << " rnorm " << BasisList(rnorm) << " rq " << BasisList(rq) << " blk_p50 " << BasisList(p50) << " blk_p90 " << BasisList(p90)
           << " blk_max " << BasisList(bmax) << " blk_worst " << worst;
      std::cout << GridLogMessage << line.str() << std::endl;
      std::cout << GridLogMessage << list.str() << std::endl;
    }
  };
  // Before an update at a diagnostic step: the test vectors (made now, at this
  // field, if DiagTestRegen) against the coarsening of the last update
  auto DiagnoseBefore = [&](int traj,int step)
  {
    if ( !DiagStep(step) || P.DiagTest<=0 ) return;
    if ( DiagT.empty() || P.DiagTestRegen ) MakeTest();
    MeasureTest("PREV",traj,step,nullptr);
  };
  auto Diagnose = [&](int traj,int step)
  {
    if ( !DiagStep(step) ) return;
    RealD t_diag = -usecond();
    std::vector<LatticeFermionD> &V = Coarsening.rawNull;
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
      BasisRepresentation<LatticeFermionD,Coarsening_t::CoarseVector>(Coarsening.MrhsProjectorL1,Q,FGrid,CGrids.Coarse5d,
                                                                       DiagRef,DiagChunk,loc,glob);
      line << PrincipalStats(cosv) << BasisStat("ref_loc",loc) << BasisStat("ref_glob",glob);
      lists << " cos " << BasisList(cosv) << " ref_loc " << BasisList(loc);
      if ( P.DiagReference==2 ) {
        std::vector<RealD> pc = BasisPairCosines(DiagRef,V);
        line << BasisStat("pair_cos",pc);
        lists << " pair_cos " << BasisList(pc);
      }
    }
    if ( P.DiagTest>0 ) {
      if ( DiagT.empty() || (P.DiagTestRegen && !DiagTFresh) ) MakeTest();
      MeasureTest("TEST",traj,step,&Q);
      DiagTFresh = false;
    }
    if ( P.DiagBlockGram ) {
      Eigen::MatrixXcd GV;
      ReportGram("GRAM",traj,step,V,DiagGramKeep,GV);
      DiagGramVersion = DiagBasisVersion;
      if ( P.DiagReference==2 && DiagGramRef.size() ) {
        ReportAngles("ANGLES",traj,step,DiagRef,DiagGramRef,V,DiagGramKeep);
        DiagGramRef.clear();
      }
      if ( TwinVersion==DiagBasisVersion ) {
        // The twin basis F(V), refreshed without the kick in this update, against the run's
        std::vector<Eigen::MatrixXcd> GTb;
        Eigen::MatrixXcd GT;
        ReportGram("TWIN-GRAM",traj,step,TwinF,GTb,GT);
        ReportAngles("TWIN-ANGLES",traj,step,TwinF,GTb,V,DiagGramKeep);
        RealD t_glob = -usecond();
        std::ostringstream glob;
        glob.precision(6);
        glob << "QHMC-DIAG-TWIN-GLOB traj " << traj << " step " << step;
        // PrincipalCosines asserts on a Gram that is not positive definite in working precision
        if ( Eigen::LLT<Eigen::MatrixXcd>(GT).info()==Eigen::Success && Eigen::LLT<Eigen::MatrixXcd>(GV).info()==Eigen::Success ) {
          std::vector<RealD> cosv = PrincipalCosines(GT,GV,BasisCrossGram(TwinF,V));
          t_glob = (t_glob+usecond())/1.0e6;
          glob << PrincipalStats(cosv) << " seconds " << t_glob << " cos " << BasisList(cosv);
        } else {
          glob << " singular 1";
        }
        std::cout << GridLogMessage << glob.str() << std::endl;
      }
    }
    if ( P.DiagBlockNul ) {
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
    t_diag = (t_diag+usecond())/1.0e6;
    std::cout << GridLogMessage << line.str() << " seconds " << t_diag << std::endl;
    std::cout << GridLogMessage << lists.str() << std::endl;
  };

  if ( P.RunMultiGrid ) {
    //////////////////////////////////////////////////////////////////////
    // 1. Basis: generate (or load), then save a generated one
    //////////////////////////////////////////////////////////////////////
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

    // The reference for the diagnostics: the basis as loaded or generated,
    // before NoiseBasis replaces it
    if ( P.DiagEvery && P.DiagReference==1 ) {
      DiagRef.assign(NBASIS,LatticeFermionF(FGridsF.FGridF));
      for(int b=0;b<NBASIS;b++) precisionChange(DiagRef[b],Coarsening.rawNull[b]);
      DiagGW = BasisCrossGram(Coarsening.rawNull,Coarsening.rawNull);
    }

    // The A^{-k} scan from k = 0: noise in place of the basis, so that each
    // Mode refresh pass adds one round of inverse iteration
    if ( P.NoiseBasis ) {
      for(auto &v : Coarsening.rawNull){
        gaussian(RNGnoise,v);
        v = v*std::pow(norm2(v),-0.5);
      }
      std::cout << GridLogMessage << "QHMC-NOISEBASIS basis replaced by normalised Gaussian noise" << std::endl;
    }

    //////////////////////////////////////////////////////////////////////
    // 2. Coarsen, dense bottom, certificate
    //////////////////////////////////////////////////////////////////////
    RealD t_coarsen = -usecond();
    Coarsening.Coarsen(PVdagM);
    t_coarsen = (t_coarsen+usecond())/1.0e6;
    RealD t_dense = -usecond();
    Coarsening.BuildDenseBottom();
    t_dense = (t_dense+usecond())/1.0e6;
    Coarsening.CertifyCoarsening(PVdagM);
    if ( DiagCoarseEig ) CoarseEig(0,0);
    std::cout << GridLogMessage << "QHMC-SETUP coarsen_seconds " << t_coarsen
              << " dense_seconds " << t_dense << std::endl;
    Diagnose(0,0);

    //////////////////////////////////////////////////////////////////////
    // 3. Solves: mrhs then (optionally) single RHS through the SAME objects
    //////////////////////////////////////////////////////////////////////
    RunSolve(P.Nrhs);
    if ( P.SolveSingleRHS && P.Nrhs != 1 ) RunSolve(1);

    // The rebuild path against the first solve: same U, same basis
    if ( P.Mode=="recoarsen" ) {
      Rebuild();
      std::cout << GridLogMessage << "QHMC-REBUILD-CHECK solve after a rebuild at the starting configuration" << std::endl;
      RunSolve(P.Nrhs);
    }
  }

  //////////////////////////////////////////////////////////////////////
  // 4. Quenched trajectories, Ntraj per (TrajL,MDsteps) pair
  //////////////////////////////////////////////////////////////////////
  typedef PeriodicGimplR                     Gimpl;
  typedef NoSmearing<Gimpl>                  SmearingPolicy;
  typedef MinimumNorm2<Gimpl,SmearingPolicy> IntegratorType;
  IwasakiGaugeActionR GaugeAction(P.Beta);
  ActionLevel<LatticeGaugeField> Level1(1);
  Level1.push_back(&GaugeAction);
  ActionSet<LatticeGaugeField,NoHirep> FullSet;
  FullSet.push_back(Level1);
  GRID_ASSERT( P.TrajL.size()>0 && P.TrajL.size()==P.MDsteps.size() );

  //////////////////////////////////////////////////////////////////////
  // 5. The passenger solve, at the field of an MD step
  //////////////////////////////////////////////////////////////////////
  std::vector<LatticeFermionD> mdsrc(P.Mode=="none" ? 0 : P.Nrhs,FGrid);
  std::vector<LatticeFermionD> mdsol(P.Mode=="none" ? 0 : P.Nrhs,FGrid);
  const bool updates  = ( P.Mode=="refresh" || P.Mode=="perturbative" );
  const bool vcycle   = ( P.Mode=="vcycle" );      // updates after the solve, not before the rebuild
  const bool rebuilds = ( P.Mode=="recoarsen" || updates || vcycle );

  // Free device memory in MB on the emptiest rank, so growth shows in the log
  // before an allocation fails.  For the QHMC-MEM line of each solve.
  auto FreeDeviceMB = [&]() -> RealD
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
  };

  // One first-order update of the basis, at the operators already imported;
  // the coarse operators are still those of the last update.  Returns the mean
  // outer steps per batch.  t_corr_resid: the time of the residuals it logs,
  // kept out of update_seconds.
  RealD t_corr_resid = 0.0;
  std::string corr_tag = "";   // appended to the update's log tags: -EX for CorrCompare's all-orders update
  auto VcycleParts = [](auto &M) -> std::string {   // the V-cycle's parts, in s, summed over its calls
    std::stringstream s;
    s << " vc_calls " << M.Calls << " vc_fine " << M.TimeFine/1.0e6 << " vc_project " << M.TimeProject/1.0e6
      << " vc_coarse " << M.TimeCoarse/1.0e6 << " vc_promote " << M.TimePromote/1.0e6 << " vc_smooth " << M.TimeSmooth/1.0e6;
    return s.str();
  };
  auto PerturbativeBasisUpdate = [&](int traj,int step) -> RealD
  {
    std::vector<LatticeFermionD> &V = Coarsening.rawNull;
    // CorrPrecon none needs no MG solver: plain GCR on QAQ per vector, as the
    // refresh's GCR(10,10) but on the correction equation.
    // CorrOperator old: A on the left and the V-cycle's fine level both at the
    // last update's U, where the basis and the coarse operators were built.
    const bool old = ( P.CorrOperator=="old" );
    LinearOperatorBase<LatticeFermionD> &Acorr = old ? (LinearOperatorBase<LatticeFermionD> &)CountedPVdagMLast
                                                     : (LinearOperatorBase<LatticeFermionD> &)CountedPVdagM;
    // CorrRecoarsen: the coarse operators at U on the current basis first, so
    // the V-cycle is consistent with A(U); SolveAtU rebuilds again after the update
    if ( P.CorrRecoarsen && P.CorrPrecon=="mg" ) {
      RealD t_rc = -usecond();
      Rebuild();
      t_rc = (t_rc+usecond())/1.0e6;
      std::cout << GridLogMessage << "QHMC-CORR-RECOARSEN" << corr_tag << " traj " << traj << " step " << step << " seconds " << t_rc << std::endl;
    }
    std::unique_ptr<PVdagMMultiGridSolver<MobiusFermionD,MobiusFermionF,Coarsening_t>> Solver;
    if ( P.CorrPrecon=="mg" ) {
      auto MGcorr = P.MultiGrid;                                   // CorrFineNstep: a deeper smoother for the update only
      if ( CorrFineNstep ) MGcorr.FineSmoother.Nstep = CorrFineNstep;
      if ( old ) Solver.reset(new PVdagMMultiGridSolver<MobiusFermionD,MobiusFermionF,Coarsening_t>(DdwfLast,DpvLast,DdwfLastF,DpvLastF,Coarsening,MGcorr,P.CorrNrhs));
      else       Solver.reset(new PVdagMMultiGridSolver<MobiusFermionD,MobiusFermionF,Coarsening_t>(Ddwf,Dpv,DdwfF,DpvF,Coarsening,MGcorr,P.CorrNrhs));
    }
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
    Eigen::MatrixXcd GramV(NBASIS,NBASIS);
    std::vector<const LatticeFermionD *> Vp;
    for(auto &v : V) Vp.push_back(&v);
    auto GramColumn = [&](int j) {
      std::vector<ComplexD> ip;
      innerProductMulti(ip,Vp,V[j]);   // ip[i] = <V_i, V_j>
      for(int i=0;i<NBASIS;i++){
        GramV(i,j) = ip[i];
        GramV(j,i) = std::conj(GramV(i,j));
      }
      GramV(j,j) = GramV(j,j).real();
    };
    RealD t_gram = -usecond(), t_y = 0.0;   // init: GramV and Q; y = dA v and its projections
    for(int j=0;j<NBASIS;j++) GramColumn(j);
    t_gram += usecond();
    std::vector<LatticeFermionD> rhs(P.CorrNrhs,FGrid), w(P.CorrNrhs,FGrid), vold(P.CorrNrhs,FGrid);
    LatticeFermionD Aold(FGrid);
    RealD steps = 0.0;
    std::vector<RealD> resid(NBASIS);
    std::vector<RealD> outside(NBASIS);   // |(1-PP^dag) w| / |w|, P the blocked basis of the last rebuild
    RealD rsum = 0.0, bsum = 0.0;
    t_corr_resid = 0.0;
    // x -> Q_b x = x - P P^dag x for one batch, with scratch the same size (overwritten)
    std::vector<Coarsening_t::CoarseVector> cb(CorrBlockProject ? P.CorrNrhs : 0,CGrids.Coarse5d);
    auto BlockComplement = [&](std::vector<LatticeFermionD> &x,std::vector<LatticeFermionD> &scratch) {
      Coarsening.MrhsProjectorL1.blockProject(x,cb);
      Coarsening.MrhsProjectorL1.blockPromote(scratch,cb);
      for(int r=0;r<P.CorrNrhs;r++) x[r] = x[r] - scratch[r];
      Coarsening.MrhsProjectorL1.ReleaseScratch();
    };
    RealD t_qb = 0.0;
    for(int b0=0;b0<NBASIS;b0+=P.CorrNrhs){
      t_gram -= usecond();
      SpanProjector<LatticeFermionD> Q(V,GramV);
      GRID_ASSERT( Q.Ok() );
      t_gram += usecond();
      ProjectedLinearOperator<LatticeFermionD> QAQ(Q,Acorr);
      t_y -= usecond();
      for(int r=0;r<P.CorrNrhs;r++){
        vold[r] = V[b0+r];
        CountedPVdagM.Op(vold[r],rhs[r]);
        PVdagMLast.Op(vold[r],Aold);
        rhs[r] = rhs[r] - Aold;
        if ( CorrProjectEnds<2 ) Q.Complement(rhs[r],rhs[r]);   // 2, 3: the unprojected dA v
      }
      if ( CorrBlockProject==2 ) BlockComplement(rhs,w);       // w is scratch: the solve starts from zero
      t_y += usecond();
      RealD t_batch = -usecond();
      RealD batch_steps = 0.0;
      if ( P.CorrPrecon=="mg" ) {
        MrhsProjectedPreconditioner<LatticeFermionD> QM(Q,Solver->ThreeLevelPrecon,!CorrProjectEnds);
        RangeProjectedOperator<LatticeFermionD> QA(Q,Acorr,!CorrProjectEnds);
        MrhsPGCRNonHermitian<LatticeFermionD> GCR(CorrIterations ? 0.0 : P.CorrTol,CorrIterations ? 1 : P.CorrMaxRestarts,
                                                  QA,QM,P.MultiGrid.Outer.Mmax,CorrIterations ? CorrIterations : P.MultiGrid.Outer.Nstep);
        GCR.Name("Fcorrect");
        GCR.SetZeroGuess(1);
        GCR(rhs,w);
        batch_steps = GCR.steps;
        t_M += QM.t_M; t_QM += QM.t_Q; t_A += QA.t_A; t_QA += QA.t_Q;
      } else {
        TrivialPrecon<LatticeFermionD> simple;
        PrecGeneralisedConjugateResidualNonHermitian<LatticeFermionD> GCR(P.CorrTol,P.CorrMaxRestarts,QAQ,simple,P.CorrKrylovNstep,P.CorrKrylovNstep);
        for(int r=0;r<P.CorrNrhs;r++){
          w[r] = Zero();
          GCR(rhs[r],w[r]);
          batch_steps += (RealD)GCR.Steps()/P.CorrNrhs;
        }
      }
      t_batch = (t_batch+usecond())/1.0e6;
      // CorrProjectEnds: the residual of the solve as run, |b - A w| / |b| with b the right-hand
      // side (Q dA v for 1, dA v for 2 and 3), and |w|/|v| with the part in the span.  For 2 and 3
      // also the part of that residual outside the span, |Q (dA v - A w)| / |Q dA v|, which
      // says how well the solve resolved the out-of-span correction.  Then Q w, timed with
      // the solve
      RealD rsolve = 0.0, wfull = 0.0, rperp = -1.0;
      if ( CorrProjectEnds ) {
        t_corr_resid -= usecond();
        RealD bsolve = 0.0, rp = 0.0, bp = 0.0;
        for(int r=0;r<P.CorrNrhs;r++){
          (old ? PVdagMLast : PVdagM).Op(w[r],Aold);   // not counted
          Aold = rhs[r] - Aold;
          rsolve += norm2(Aold); bsolve += norm2(rhs[r]);
          wfull  += std::sqrt(norm2(w[r])/norm2(vold[r]))/P.CorrNrhs;
          if ( CorrProjectEnds>=2 ) {
            Q.Complement(Aold,Aold);   rp += norm2(Aold);
            Q.Complement(rhs[r],Aold); bp += norm2(Aold);
          }
        }
        rsolve = std::sqrt(rsolve/bsolve);
        if ( CorrProjectEnds>=2 ) rperp = std::sqrt(rp/bp);
        t_corr_resid += usecond();
        RealD t_end = -usecond();
        if ( CorrProjectEnds!=2 ) for(int r=0;r<P.CorrNrhs;r++) Q.Complement(w[r],w[r]);   // 2: w as solved
        t_end += usecond();
        t_QM += t_end;
        t_batch += t_end/1.0e6;
      }
      t_gcr += t_batch;
      steps += batch_steps*P.CorrNrhs/NBASIS;
      // The true residual of each correction solve, |Q dA v - Q A Q w| / |Q dA v|
      t_corr_resid -= usecond();
      RealD rbatch = 0.0, bbatch = 0.0;
      {
        ProjectedLinearOperator<LatticeFermionD> QAQcheck(Q,old ? PVdagMLast : PVdagM);   // not counted
        for(int r=0;r<P.CorrNrhs;r++){
          QAQcheck.Op(w[r],Aold);
          Aold = rhs[r] - Aold;
          RealD rr = norm2(Aold), bb = norm2(rhs[r]);
          resid[b0+r] = std::sqrt(rr/bb);
          rbatch += rr; bbatch += bb;
        }
      }
      rsum += rbatch; bsum += bbatch;
      // The part of each final w outside ran(P): only this part moves the coarse space
      {
        std::vector<RealD> loc, glob;
        BasisRepresentation<LatticeFermionD,Coarsening_t::CoarseVector>(Coarsening.MrhsProjectorL1,Q,FGrid,CGrids.Coarse5d,
                                                                         w,P.CorrNrhs,loc,glob);
        for(int r=0;r<P.CorrNrhs;r++) outside[b0+r] = loc[r];
      }
      // CorrCompare: kappa = |Q dA w| / |Q dA v| over the batch, the size of the term dA w the
      // first-order update drops, relative to the term it keeps.  Not counted
      RealD kappa = -1.0;
      if ( CorrCompare ) {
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
      if ( CorrBlockProject ) {
        t_qb -= usecond();
        BlockComplement(w,rhs);
        t_qb += usecond();
      }
      RealD wratio = 0.0;
      for(int r=0;r<P.CorrNrhs;r++){
        wratio += std::sqrt(norm2(w[r])/norm2(vold[r]))/P.CorrNrhs;
        V[b0+r] = vold[r] - w[r];
        V[b0+r] = V[b0+r]*std::pow(norm2(V[b0+r]),-0.5);
      }
      if ( b0+P.CorrNrhs < NBASIS ) {   // the next batch's Q: the columns of the vectors just changed
        t_gram -= usecond();
        for(int r=0;r<P.CorrNrhs;r++) GramColumn(b0+r);
        t_gram += usecond();
      }
      std::cout << GridLogMessage << "QHMC-CORRECT" << corr_tag << " traj " << traj << " step " << step << " first " << b0
                << " steps " << batch_steps << " seconds " << t_batch << " wratio " << wratio
                << " resid " << std::sqrt(rbatch/bbatch) << " rhs_norm2 " << bbatch
                << " solve_resid " << (CorrProjectEnds ? rsolve : std::sqrt(rbatch/bbatch))
                << " wfull " << (CorrProjectEnds ? wfull : wratio)
                << " solve_resid_perp " << rperp << " kappa " << kappa
                << " free_solver_MB " << mem_solver << " free_batch_MB " << FreeDeviceMB() << std::endl;
    }
    // CorrOrthonormalize: V -> V L^{-dag}, V^dag V = L L^dag, which is modified Gram-Schmidt in index
    // order.  basisRotate sets V[j] <- sum_k Qt(j,k) V[k] in place, so Qt(j,k) = (L^{-dag})_{kj}
    // = conj((L^{-1})_{jk}), lower triangular
    if ( CorrOrthonormalize ) {
      RealD t_ortho = -usecond();
      for(int j=NBASIS-P.CorrNrhs;j<NBASIS;j++) GramColumn(j);   // the last batch's columns, skipped above
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(GramV,Eigen::EigenvaluesOnly);
      RealD gmin = es.eigenvalues().minCoeff(), gmax = es.eigenvalues().maxCoeff();
      Eigen::LLT<Eigen::MatrixXcd> L(GramV);
      GRID_ASSERT( L.info()==Eigen::Success );
      Eigen::MatrixXcd Linv = L.matrixL().solve(Eigen::MatrixXcd::Identity(NBASIS,NBASIS));
      KSCoeffMat Qt(NBASIS);
      for(int j=0;j<NBASIS;j++) for(int k=0;k<NBASIS;k++) Qt(j,k) = ComplexD(Linv(j,k).real(),-Linv(j,k).imag());
      basisRotate(V,Qt,0,NBASIS,0,NBASIS,NBASIS);
      t_ortho += usecond();
      std::cout << GridLogMessage << "QHMC-ORTHO traj " << traj << " step " << step << " gram_cond " << gmax/gmin
                << " gram_min " << gmin << " gram_max " << gmax << " seconds " << t_ortho/1.0e6 << std::endl;
    }
    std::cout << GridLogMessage << "QHMC-UPDATE-RESID" << corr_tag << " traj " << traj << " step " << step << " iterations " << steps
              << " resid " << std::sqrt(rsum/bsum) << " max " << *std::max_element(resid.begin(),resid.end())
              << " list " << BasisList(resid) << BasisStat("outside",outside)
              << " outside_list " << BasisList(outside) << std::endl;
    t_rhs = t_gram + t_y;
    // Seconds summed over the batches.  rhs: the init, init_gram (GramV and Q) plus init_y
    // (y = dA v, two applications of A per vector, and Q y); gcr: the solves,
    // of which vcycle, operator (A) and the Q after each are timed (CorrProjectEnds: q_precon
    // is the one Q on w); other: the rest of the GCR
    if ( P.CorrPrecon=="mg" )
      std::cout << GridLogMessage << "QHMC-UPDATE-TIME" << corr_tag << " traj " << traj << " step " << step << " iterations " << steps
                << " rhs " << t_rhs/1.0e6 << " init_gram " << t_gram/1.0e6 << " init_y " << t_y/1.0e6 << " gcr " << t_gcr << " vcycle " << t_M/1.0e6 << " operator " << t_A/1.0e6
                << " q_precon " << t_QM/1.0e6 << " q_operator " << t_QA/1.0e6
                << " other " << t_gcr-(t_M+t_A+t_QM+t_QA)/1.0e6 << " q_block " << t_qb/1.0e6
                << VcycleParts(Solver->ThreeLevelPrecon) << std::endl;
    return steps;
  };
  // CorrCompare: the first-order update against its all-orders version.  From the basis V0,
  // the configured update gives V1 and the same update with A(U) on the left gives Vex.  The
  // principal angles theta_i between two spans: cos theta_i are the singular values of
  // Lx^{-1} Cxy Ly^{-dag}, with Cxy = X^dag Y and X^dag X = Lx Lx^dag (Cholesky), that is of
  // Qx^dag Qy for orthonormal bases Qx = X Lx^{-dag}, Qy = Y Ly^{-dag}.  QHMC-COMPARE logs
  //   tan_1, tan_ex  rms over i of tan theta_i between span(V0) and span(V1), span(Vex):
  //                  how far each update moves the span
  //   sin_gap        rms of sin theta_i between span(V1) and span(Vex)
  //   eta            sin_gap / (rms of sin theta_i between span(V0) and span(Vex)): the
  //                  fraction of the all-orders motion that the first-order update gets wrong
  // V0 is kept in double and V1 in single precision, 1.5 NBASIS fine fields on top of the
  // basis.  The run continues from V1, rounded to single precision.  t_compare: the extra
  // time, kept out of update_seconds.
  RealD t_compare = 0.0;
  auto CompareUpdates = [&](int traj,int step) -> RealD
  {
    std::vector<LatticeFermionD> &V = Coarsening.rawNull;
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
    RealD steps = PerturbativeBasisUpdate(traj,step);                 // the configured update: V = V1
    t_first += usecond();
    RealD resid_first = t_corr_resid;
    Eigen::MatrixXcd G11 = Overlap(V,V), C01 = Overlap(V0,V);
    std::vector<LatticeFermionF> V1(NBASIS,LatticeFermionF(FGridsF.FGridF));
    for(int b=0;b<NBASIS;b++) precisionChange(V1[b],V[b]);
    V = V0;
    const std::string op = P.CorrOperator;
    const int rc = P.CorrRecoarsen;
    P.CorrOperator = "new"; P.CorrRecoarsen = 1; corr_tag = "-EX";
    PerturbativeBasisUpdate(traj,step);                               // all orders: V = Vex
    P.CorrOperator = op; P.CorrRecoarsen = rc; corr_tag = "";
    Eigen::MatrixXcd Gee = Overlap(V,V), C0e = Overlap(V0,V), Ce1(NBASIS,NBASIS);
    V0.clear();
    LatticeFermionD tmp(FGrid);
    for(int j=0;j<NBASIS;j++){ precisionChange(tmp,V1[j]); Column(Ce1,V,tmp,j); }   // Ce1(i,j) = <Vex_i, V1_j>
    for(int b=0;b<NBASIS;b++) precisionChange(V[b],V1[b]);                         // continue from V1
    std::vector<RealD> c01 = Cosines(G00,G11,C01), c0e = Cosines(G00,Gee,C0e), ce1 = Cosines(Gee,G11,Ce1);
    std::vector<RealD> tan1 = Tans(c01), tanex = Tans(c0e), gap = Sines(ce1);
    t_all += usecond();
    t_compare = t_all - t_first;
    t_corr_resid = resid_first;
    std::cout << GridLogMessage << "QHMC-COMPARE traj " << traj << " step " << step
              << " tan_1 " << Rms(tan1) << " tan_ex " << Rms(tanex) << " sin_gap " << Rms(gap)
              << " eta " << Rms(gap)/Rms(Sines(c0e)) << " seconds " << t_compare/1.0e6
              << " tan_1_list " << BasisList(tan1) << " tan_ex_list " << BasisList(tanex)
              << " sin_gap_list " << BasisList(gap) << std::endl;
    return steps;
  };
  int group_first = 0;        // RefreshGroup: first vector of the next group to get the full refresh
  int consecutive_caps = 0;   // KillAfterCaps: force solves in a row that hit the outer cap
  auto SolveAtU = [&](int traj,int step,RealD t_MD)
  {
    RealD t_import = -usecond();
    Ddwf.ImportGauge(Umu);
    Dpv.ImportGauge(Umu);
    precisionChange(UmuF,Umu);
    DdwfF.ImportGauge(UmuF);
    DpvF.ImportGauge(UmuF);
    t_import = (t_import+usecond())/1.0e6;
    if ( updates ) DiagnoseBefore(traj,step);

    RealD mem_start = FreeDeviceMB();
    RealD null_before = InvarianceResidual(Coarsening.rawNull,PVdagM);
    RealD t_update = 0.0;
    uint64_t mv_update = 0;
    RealD update_steps = 0.0;
    if ( updates ) {
      counter.Set("update");
      uint64_t m0 = counter.Get("update");
      t_update = -usecond();
      if ( P.Mode=="refresh" ) {
        // DiagReference 2: the basis before this update becomes the reference, with its
        // block Grams when the last QHMC-DIAG-GRAM was taken on it
        const bool overlap = DiagStep(step) && P.DiagReference==2;
        RealD t_overlap = 0.0;   // kept out of update_seconds
        auto Overlap = [&](const std::string &stage) {
          t_overlap -= usecond();
          std::vector<RealD> c = BasisPairCosines(DiagRef,Coarsening.rawNull);
          std::cout << GridLogMessage << "QHMC-OVERLAP traj " << traj << " step " << step << " stage " << stage
                    << BasisStat("cos",c) << " list " << BasisList(c) << std::endl;
          t_overlap += usecond();
        };
        if ( overlap ) {
          t_overlap -= usecond();
          if ( DiagRef.size()!=NBASIS ) DiagRef.assign(NBASIS,LatticeFermionF(FGridsF.FGridF));
          for(int b=0;b<NBASIS;b++) precisionChange(DiagRef[b],Coarsening.rawNull[b]);
          DiagGW = BasisCrossGram(Coarsening.rawNull,Coarsening.rawNull);
          DiagGramRef.clear();
          if ( DiagGramVersion==DiagBasisVersion ) DiagGramRef = std::move(DiagGramKeep);
          t_overlap += usecond();
        }
        const bool site = P.RefreshKickShape=="site";
        std::vector<int> steps;
        if ( overlap && TwinUpdate ) {
          // Each vector on its own, in index order (RefreshOrthonormalise 0, so this is the
          // same refresh): its kick draws the same noise as KickBasis, and the run's basis
          // is the one it would be without the twin.  The run's vector F(v + eps eta) with
          // the counted operator; its twin F(v), from the unkicked v, and for the baseline
          // vectors the noise alone F(eta), with PVdagM.  Stage 0 is after the kick, p+1
          // after pass p.  Everything but the run's kick and passes is kept out of
          // update_seconds.
          const int  np   = P.RefreshPasses;
          const bool base = TwinBaseline>0 && step%TwinBaselineEvery==0;
          std::vector<int> bidx;                                       // the baseline vectors, evenly spaced
          if ( base ) for(int k=0;k<TwinBaseline;k++) bidx.push_back((k*NBASIS)/TwinBaseline);
          if ( TwinF.size()!=NBASIS ) TwinF.assign(NBASIS,LatticeFermionF(FGridsF.FGridF));
          std::vector<LatticeFermionD> run(1,FGrid), tw(1,FGrid), bl(1,FGrid);
          LatticeFermionD eta(FGrid), Av(FGrid);
          typedef std::vector<std::vector<RealD> > Table;
          Table cos_ref(np+1,std::vector<RealD>(NBASIS)), cos_twin(np,std::vector<RealD>(NBASIS));
          Table rnorm_run(np,std::vector<RealD>(NBASIS)), rnorm_twin(np,std::vector<RealD>(NBASIS));
          Table steps_run(np,std::vector<RealD>(NBASIS)), steps_twin(np,std::vector<RealD>(NBASIS));
          Table cos_base(np), cos_tb(np), rnorm_base(np), steps_base(np);
          std::vector<RealD> rnorm_v(NBASIS), rnorm_eta(NBASIS), rnorm_kick(NBASIS);
          steps.assign(NBASIS,0);
          RealD t_twin = 0.0;
          auto RQ = [&](const LatticeFermionD &x) -> RealD { return abs(innerProduct(x,Av)) / norm2(x); };   // after BasisVectorNulliness(x,..,Av)
          Table rq_run(np,std::vector<RealD>(NBASIS)), rq_twin(np,std::vector<RealD>(NBASIS)), rq_base(np);
          std::vector<RealD> rq_v(NBASIS), rq_eta(NBASIS), rq_kick(NBASIS);
          for(int b=0,kb=0;b<NBASIS;b++){
            LatticeFermionD &v = Coarsening.rawNull[b];
            const bool isb = kb<(int)bidx.size() && bidx[kb]==b;
            t_twin -= usecond();
            tw[0] = v;
            t_twin += usecond();
            KickVector(v,eta,RNGkick,P.RefreshKick,site);
            t_twin -= usecond();
            rnorm_v[b]    = BasisVectorNulliness(tw[0],PVdagM,Av); rq_v[b]    = RQ(tw[0]);
            rnorm_eta[b]  = BasisVectorNulliness(eta,PVdagM,Av);   rq_eta[b]  = RQ(eta);
            rnorm_kick[b] = BasisVectorNulliness(v,PVdagM,Av);     rq_kick[b] = RQ(v);
            cos_ref[0][b] = BasisCosine(tw[0],v);
            if ( isb ) bl[0] = eta;
            run[0] = v;
            t_twin += usecond();
            for(int p=0;p<np;p++){
              steps_run[p][b] = RefineBasisGCR(run,CountedPVdagM,1,P.RefreshTol,P.RefreshMaxOuter)[0];
              t_twin -= usecond();
              steps_twin[p][b] = RefineBasisGCR(tw,PVdagM,1,P.RefreshTol,P.RefreshMaxOuter)[0];
              BasisFieldCopy(DiagRef[b],Av);
              cos_ref[p+1][b] = BasisCosine(Av,run[0]);
              cos_twin[p][b]  = BasisCosine(run[0],tw[0]);
              rnorm_run[p][b]   = BasisVectorNulliness(run[0],PVdagM,Av); rq_run[p][b]  = RQ(run[0]);
              rnorm_twin[p][b]  = BasisVectorNulliness(tw[0],PVdagM,Av);  rq_twin[p][b] = RQ(tw[0]);
              if ( isb ) {
                steps_base[p].push_back(RefineBasisGCR(bl,PVdagM,1,P.RefreshTol,P.RefreshMaxOuter)[0]);
                cos_base[p].push_back(BasisCosine(run[0],bl[0]));
                cos_tb[p].push_back(BasisCosine(tw[0],bl[0]));
                rnorm_base[p].push_back(BasisVectorNulliness(bl[0],PVdagM,Av));
                rq_base[p].push_back(RQ(bl[0]));
              }
              t_twin += usecond();
            }
            v = run[0];
            steps[b] = steps_run[np-1][b];
            t_twin -= usecond();
            precisionChange(TwinF[b],tw[0]);
            t_twin += usecond();
            kb += isb;
          }
          t_twin -= usecond();
          std::cout << GridLogMessage << "QHMC-TWIN-KICK traj " << traj << " step " << step << " kick " << P.RefreshKick
                    << BasisStat("rnorm_v",rnorm_v) << BasisStat("rnorm_eta",rnorm_eta) << BasisStat("rnorm_kick",rnorm_kick)
                    << BasisStat("cos",cos_ref[0]) << std::endl;
          std::cout << GridLogMessage << "QHMC-TWIN-KICK-LIST traj " << traj << " step " << step
                    << " rnorm_v " << BasisList(rnorm_v) << " rnorm_eta " << BasisList(rnorm_eta)
                    << " rnorm_kick " << BasisList(rnorm_kick) << " rq_v " << BasisList(rq_v) << " rq_eta " << BasisList(rq_eta)
                    << " rq_kick " << BasisList(rq_kick) << " cos " << BasisList(cos_ref[0]) << std::endl;
          for(int k=0;k<=np;k++)                                       // as Overlap: cos(v_old, the run's vector)
            std::cout << GridLogMessage << "QHMC-OVERLAP traj " << traj << " step " << step
                      << " stage " << (k ? "pass"+std::to_string(k) : std::string("kick"))
                      << BasisStat("cos",cos_ref[k]) << " list " << BasisList(cos_ref[k]) << std::endl;
          std::vector<RealD> bidxr(bidx.begin(),bidx.end());
          for(int p=0;p<np;p++){
            std::ostringstream line, list;
            line << "QHMC-TWIN traj " << traj << " step " << step << " pass " << p+1
                 << BasisStat("cos_twin",cos_twin[p]) << BasisStat("rnorm_run",rnorm_run[p]) << BasisStat("rnorm_twin",rnorm_twin[p])
                 << BasisStat("steps_run",steps_run[p]) << BasisStat("steps_twin",steps_twin[p]) << " baseline " << bidx.size();
            list << "QHMC-TWIN-LIST traj " << traj << " step " << step << " pass " << p+1
                 << " cos_twin " << BasisList(cos_twin[p]) << " rnorm_run " << BasisList(rnorm_run[p])
                 << " rnorm_twin " << BasisList(rnorm_twin[p]) << " rq_run " << BasisList(rq_run[p]) << " rq_twin " << BasisList(rq_twin[p]);
            if ( base ) {
              line << BasisStat("cos_base",cos_base[p]) << BasisStat("cos_tb",cos_tb[p]) << BasisStat("rnorm_base",rnorm_base[p])
                   << BasisStat("steps_base",steps_base[p]);
              list << " base_idx " << BasisList(bidxr) << " cos_base " << BasisList(cos_base[p])
                   << " cos_tb " << BasisList(cos_tb[p]) << " rnorm_base " << BasisList(rnorm_base[p]) << " rq_base " << BasisList(rq_base[p]);
            }
            std::cout << GridLogMessage << line.str() << std::endl;
            std::cout << GridLogMessage << list.str() << std::endl;
          }
          TwinVersion = DiagBasisVersion+1;                            // the basis after this update
          t_twin += usecond();
          t_overlap += t_twin;
        } else if ( RefreshGroup ) {
          // Rolling refresh.  Vectors are refreshed independently, so the order of the two parts does not matter.
          std::vector<LatticeFermionD> &V = Coarsening.rawNull;
          const int b0 = group_first, b1 = group_first+RefreshGroup;
          RealD t_group = 0.0, t_rest = 0.0;
          auto Pass = [&](const std::string &part,int p) {
            std::cout << GridLogMessage << "QHMC-ROLLING traj " << traj << " step " << step << " part " << part << " pass " << p+1
                      << " group_first " << b0 << " group_size " << RefreshGroup << std::endl;
          };
          t_group -= usecond();
          if ( P.RefreshKick>0.0 ) {
            LatticeFermionD eta(FGrid);
            for(int b=b0;b<b1;b++) KickVector(V[b],eta,RNGkick,P.RefreshKick,site);
          }
          for(int p=0;p<P.RefreshPasses;p++){
            Pass("group",p);
            steps = RefineBasisGCR(V,CountedPVdagM,RefreshGroup,P.RefreshTol,P.RefreshMaxOuter,b0);
          }
          t_group += usecond();
          t_rest  -= usecond();
          std::vector<int> rest;
          for(int p=0;p<RefreshRestPasses;p++){
            Pass("rest",p);
            rest = RefineBasisGCR(V,CountedPVdagM,b0,P.RefreshTol,RefreshRestMaxOuter,0);
            std::vector<int> after = RefineBasisGCR(V,CountedPVdagM,NBASIS-b1,P.RefreshTol,RefreshRestMaxOuter,b1);
            rest.insert(rest.end(),after.begin(),after.end());
          }
          t_rest += usecond();
          steps.insert(steps.end(),rest.begin(),rest.end());          // update_steps: the last pass's mean over the vectors refreshed
          std::cout << GridLogMessage << "QHMC-ROLLING-TIME traj " << traj << " step " << step << " group_seconds " << t_group/1.0e6
                    << " rest_seconds " << t_rest/1.0e6 << std::endl;
          group_first = b1%NBASIS;
          if ( overlap ) Overlap("rolling");
        } else {
          for(int p=0;p<P.RefreshPasses;p++){
            if ( p==0 && P.RefreshKick>0.0 ) {
              KickBasis(Coarsening.rawNull,RNGkick,P.RefreshKick,site);
              if ( overlap ) Overlap("kick");
            }
            steps = RefineBasisGCR(Coarsening.rawNull,CountedPVdagM,NBASIS,P.RefreshTol,P.RefreshMaxOuter);
            if ( P.RefreshOrthonormalise ) OrthonormaliseBasis(Coarsening.rawNull);
            if ( overlap ) Overlap("pass"+std::to_string(p+1));
          }
        }
        for(auto s : steps) update_steps += (RealD)s/steps.size();
        t_update -= t_overlap;
      } else {
        t_compare = 0.0;
        update_steps = CorrCompare ? CompareUpdates(traj,step) : PerturbativeBasisUpdate(traj,step);
        t_update -= t_corr_resid + t_compare;
      }
      t_update = (t_update+usecond())/1.0e6;
      mv_update = counter.Get("update") - m0;
      DiagBasisVersion++;
    }
    RealD mem_update = FreeDeviceMB();

    RealD t_rebuild = -usecond();
    if ( rebuilds ) Rebuild();
    t_rebuild = (t_rebuild+usecond())/1.0e6;
    if ( rebuilds ) Coarsening.CertifyCoarsening(PVdagM);
    if ( rebuilds && DiagCoarseEig && DiagStep(step) ) CoarseEig(traj,step);
    RealD mem_rebuild = FreeDeviceMB();
    RealD null_resid = InvarianceResidual(Coarsening.rawNull,PVdagM);
    RealD gram_cond  = SpanProjector<LatticeFermionD>(Coarsening.rawNull).GramCondition();
    {
      // Fraction of each basis vector's norm^2 on each s slice (dimension 0 of the 5d grid):
      // the mean over the basis, and vector 0
      std::vector<RealD> sn, mean(P.Ls,0.0), first;
      for(int b=0;b<NBASIS;b++){
        sliceNorm(sn,Coarsening.rawNull[b],0);
        RealD tot = 0.0;
        for(auto x : sn) tot += x;
        for(int s=0;s<P.Ls;s++) sn[s] /= tot;
        for(int s=0;s<P.Ls;s++) mean[s] += sn[s]/NBASIS;
        if ( b==0 ) first = sn;
      }
      std::stringstream line;
      line << "QHMC-SPROFILE traj " << traj << " step " << step << " mean ";
      for(int s=0;s<P.Ls;s++) line << (s ? "," : "") << mean[s];
      line << " v0 ";
      for(int s=0;s<P.Ls;s++) line << (s ? "," : "") << first[s];
      std::cout << GridLogMessage << line.str() << std::endl;
    }
    Diagnose(traj,step);

    const bool mgsolve = step%SolveMGEvery==0;
    const bool cr      = DiagStep(step) && P.DiagCR>0;
    RealD t_solve = 0.0;
    if ( mgsolve || cr ) {
      t_solve = -usecond();
      PVdagMMultiGridSolver<MobiusFermionD,MobiusFermionF,Coarsening_t> Solver(Ddwf,Dpv,DdwfF,DpvF,Coarsening,P.MultiGrid,P.Nrhs);
      if ( cr ) {
        // Compatible relaxation with this solve's own fine smoother; kept out of solve_seconds
        RealD t_cr = -usecond();
        std::vector<RealD> err, res;
        BasisCompatibleRelaxation<LatticeFermionD,Coarsening_t::CoarseVector>(Coarsening.MrhsProjectorL1,PVdagM,Solver.SmootherGCR,
                                                                              FGrid,CGrids.Coarse5d,RNGcr,P.DiagCRVectors,P.DiagCR,err,res);
        t_cr = (t_cr+usecond())/1.0e6;
        t_solve -= t_cr*1.0e6;
        RealD rerr = 1.0, rres = 1.0;              // geometric mean over the second half of the sweeps
        int k0 = P.DiagCR/2, nk = P.DiagCR-k0;
        for(int k=k0;k<P.DiagCR;k++){ rerr *= std::pow(err[k],1.0/nk); rres *= std::pow(res[k],1.0/nk); }
        std::cout << GridLogMessage << "QHMC-CR traj " << traj << " step " << step << " sweeps " << P.DiagCR
                  << " vectors " << P.DiagCRVectors << " rate_err " << rerr << " rate_res " << rres
                  << " err " << BasisList(err) << " res " << BasisList(res) << " seconds " << t_cr << std::endl;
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
      }
      t_solve = (t_solve+usecond())/1.0e6;
    }
    // Mode vcycle: one V-cycle per basis vector with the MG just used, at U, for the next step
    if ( vcycle ) {
      t_update = -usecond();
      PVdagMMultiGridSolver<MobiusFermionD,MobiusFermionF,Coarsening_t> VSolver(Ddwf,Dpv,DdwfF,DpvF,Coarsening,P.MultiGrid,P.CorrNrhs);
      std::vector<LatticeFermionD> &V = Coarsening.rawNull;
      std::vector<LatticeFermionD> in(P.CorrNrhs,FGrid), out(P.CorrNrhs,FGrid);
      for(int b0=0;b0<NBASIS;b0+=P.CorrNrhs){
        for(int r=0;r<P.CorrNrhs;r++) in[r] = V[b0+r];
        VSolver.ThreeLevelPrecon(in,out);
        for(int r=0;r<P.CorrNrhs;r++) V[b0+r] = out[r]*std::pow(norm2(out[r]),-0.5);
      }
      t_update = (t_update+usecond())/1.0e6;
      update_steps = 1.0;
      DiagBasisVersion++;
      std::cout << GridLogMessage << "QHMC-VCYCLE-UPDATE traj " << traj << " step " << step
                << " seconds " << t_update << VcycleParts(VSolver.ThreeLevelPrecon) << std::endl;
    }
    if ( BlockRepairTau>0.0 ) BlockRepair(traj,step);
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
    if ( P.Mode=="perturbative" ) ImportLast();
    if ( KillAfterCaps && consecutive_caps>=KillAfterCaps ) {
      std::cout << GridLogMessage << "QHMC-KILL traj " << traj << " step " << step << " consecutive_caps "
                << consecutive_caps << " -- ending the run" << std::endl;
      counter.Report("QHMC-MATVECS");
      Grid_finalize();
      std::exit(0);
    }
  };
  auto ControlAtU = [&](int traj,int step,RealD t_MD)
  {
    Ddwf.ImportGauge(Umu);
    Dpv.ImportGauge(Umu);
    MdagMLinearOperator<MobiusFermionD,LatticeFermionD> PVdagPV(Dpv);
    ConjugateGradient<LatticeFermionD> CGpv(1.0e-2*P.MultiGrid.Outer.Tol,100000,false);
    ConjugateGradient<LatticeFermionD> CG(P.MultiGrid.Outer.Tol,100000,false);
    SchurRedBlackDiagMooeeSolve<LatticeFermionD> RBCG(CG);
    std::vector<LatticeFermionD> sol(1,FGrid), y(1,FGrid);
    LatticeFermionD z(FGrid), r(FGrid);
    sol[0] = Zero();
    z = Zero();
    RealD t_pv = -usecond();
    CGpv(PVdagPV,mdsrc[0],z);
    Dpv.M(z,y[0]);
    t_pv = (t_pv+usecond())/1.0e6;
    RealD t_solve = -usecond();
    RBCG(Ddwf,y,sol);
    t_solve = (t_solve+usecond())/1.0e6;
    PVdagM.Op(sol[0],r);
    r = r - mdsrc[0];
    std::cout << GridLogMessage << "QHMC-CONTROL traj " << traj << " step " << step << " t_MD " << t_MD
              << " pv_seconds " << t_pv << " pv_iters " << CGpv.IterationsToComplete
              << " solve_seconds " << t_solve << " iters " << CG.IterationsToComplete
              << " true_resid " << std::sqrt(norm2(r)/norm2(mdsrc[0])) << std::endl;
  };
  auto SolvesIn = [&](int traj) -> bool {
    if ( P.Mode=="none" ) return false;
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
      if ( (updates || vcycle) && P.Ntraj>1 ) Vstart = Coarsening.rawNull;
      if ( P.Mode=="perturbative" ) ImportLast();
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
        if ( solves && step%P.SolveEvery==0 ) {
          if ( P.Mode=="control" ) ControlAtU(t,step,step*tau/N);
          else                     SolveAtU(t,step,step*tau/N);
        }
        t_last = usecond();
      });

      RealD H1 = MD.S(Umu);
      RealD dH = H1 - H0;
      bool accept = MetropolisAccept(dH,sRNG);
      if ( !accept ) {
        Umu = Ustart;
        if ( !Vstart.empty() ) Coarsening.rawNull = Vstart;
      }
      t_traj = (t_traj+usecond())/1.0e6;
      std::cout << GridLogMessage << "QHMC-TRAJ tau " << tau << " N " << N << " traj " << t
                << " H0 " << H0 << " H1 " << H1 << " dH " << dH
                << " accept " << accept << " plaquette " << WilsonLoops<Gimpl>::avgPlaquette(Umu)
                << " seconds " << t_traj << std::endl;
    }
  }

  counter.Report("QHMC-MATVECS");
  Grid_finalize();
}
