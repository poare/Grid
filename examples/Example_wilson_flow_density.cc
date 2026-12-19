/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./examples/Example_wilson_flow_density.cc

    Copyright (C) 2026

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License along
    with this program; if not, write to the Free Software Foundation, Inc.,
    51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

    See the full license in the file "LICENSE" in the top level distribution directory
    *************************************************************************************/
    /*  END LEGAL */

// Wilson flow of one NERSC configuration, saving at chosen flow times
//   (i)   the 5Li topological charge density q_5Li(x)   -> <densDir>/q5Li_t<t>.scidac
//   (ii)  the 1x1 clover charge density q_1x1(x)        -> <densDir>/q1x1_t<t>.scidac
//   (iii) the flowed gauge field (NERSC)                -> <cfgDir>/U_flow_t<t>
// and logging the plaquette, the clover charge and the 5Li charge every LOG_EVERY flow-time units.
// Densities are LatticeComplexD SciDAC records, read by read_scidac_field in $LQCD/multigrid/python_scripts/utils.py.
// The flowed fields feed the harmonic Krylov-Schur step of the Krein index-density test
// (hub: projects/krein/notes/krein-topology/04-index-densities.md, section 4.4).
//
// Usage:
//   Example_wilson_flow_density <config> <densDir> <cfgDir> <eps> <tmax> <t1,t2,...> [--grid ... --mpi ...]
// Flow times are matched to the step grid t = step*eps, so each t_k should be a multiple of eps.

#include <Grid/Grid.h>
#include <sstream>
#include <iomanip>

using namespace std;
using namespace Grid;

typedef PeriodicGimplR Gimpl;
typedef Gimpl::GaugeField GaugeField;
typedef Gimpl::GaugeLinkField GaugeMat;
typedef Gimpl::ComplexField ComplexField;
typedef WilsonLoops<Gimpl> WL;

template <class T> void writeFile(T &in, std::string const fname){
  #ifdef HAVE_LIME
    std::cout << GridLogMessage << "Writing: " << fname << std::endl;
    emptyUserRecord record;
    ScidacWriter SW(in.Grid()->IsBoss());
    SW.open(fname);
    SW.writeScidacFieldRecord(in, record);
    SW.close();
  #else
    std::cout << GridLogError << "Grid built without LIME: cannot write " << fname << std::endl;
  #endif
}

// Per-site version of WilsonLoops::TimesliceTopologicalChargeMxN (same coefficient, sign and epsilon combination;
// that function forms this field and slice-sums it without exposing it). Summed over the lattice it equals
// WilsonLoops::TopologicalChargeMxN(U, M, N).
void TopologicalChargeDensityMxN(ComplexField &q, const GaugeField &U, int M, int N){
  GRID_ASSERT(Nd == 4);
  static const int combs[3][4] = { {0,1,2,3}, {0,2,1,3}, {0,3,1,2} };
  static const int signs[3] = { 1, -1, 1 };
  Real coeff = -1./(32 * M_PI*M_PI * M*M * N*N);
  GaugeMat Fmn(U.Grid()), Frs(U.Grid());
  q = Zero();
  for (int c = 0; c < 3; c++) {
    WL::FieldStrengthMxN(Fmn, U, combs[c][0], combs[c][1], M, N);
    WL::FieldStrengthMxN(Frs, U, combs[c][2], combs[c][3], M, N);
    q = q + (8. * coeff * signs[c]) * trace(Fmn * Frs);
  }
}

// Per-site version of WilsonLoops::TopologicalCharge5Li (hep-lat/9701012 coefficients, as there).
void TopologicalChargeDensity5Li(ComplexField &q, const GaugeField &U){
  static const int exts[5][2] = { {1,1}, {2,2}, {1,2}, {1,3}, {3,3} };
  const double c5 = 1./20.;
  const double c[5] = { (19.-55.*c5)/9., (1-64.*c5)/9., (-64.+640.*c5)/45., 1./5.-2.*c5, c5 };
  ComplexField tmp(U.Grid());
  q = Zero();
  for (int i = 0; i < 5; i++) {
    TopologicalChargeDensityMxN(tmp, U, exts[i][0], exts[i][1]);
    q = q + c[i] * tmp;
  }
}

std::string timeTag(RealD t){
  std::ostringstream ss;
  ss << std::fixed << std::setprecision(2) << t;
  return ss.str();
}

int main(int argc, char **argv){
  Grid_init(&argc, &argv);

  if (argc < 7) {
    std::cout << GridLogError << "Usage: " << argv[0]
              << " <config> <densDir> <cfgDir> <eps> <tmax> <t1,t2,...> [Grid options]" << std::endl;
    Grid_finalize();
    return 1;
  }
  std::string cfgFile = argv[1];
  std::string densDir = argv[2];
  std::string cfgDir  = argv[3];
  RealD eps  = std::stod(argv[4]);
  RealD tmax = std::stod(argv[5]);
  std::vector<int> saveSteps;   // flow times as step counts, t = step*eps
  {
    std::stringstream ss(argv[6]);
    std::string tok;
    while (std::getline(ss, tok, ',')) saveSteps.push_back((int)std::lround(std::stod(tok) / eps));
  }
  const RealD LOG_EVERY = 0.1;
  int logSteps = std::max(1, (int)std::lround(LOG_EVERY / eps));
  int Nstep = (int)std::lround(tmax / eps);

  GridCartesian Grid(GridDefaultLatt(), GridDefaultSimd(Nd, vComplex::Nsimd()), GridDefaultMpi());

  GaugeField Umu(&Grid), Uflow(&Grid);
  FieldMetaData header;
  NerscIO::readConfiguration(Umu, header, cfgFile);

  std::cout << std::setprecision(12);
  std::cout << GridLogMessage << "Config " << cfgFile << " plaquette " << WL::avgPlaquette(Umu) << std::endl;
  std::cout << GridLogMessage << "Flow eps " << eps << " tmax " << tmax << " (" << Nstep << " steps), saving at steps";
  for (int s : saveSteps) std::cout << " " << s;
  std::cout << std::endl;

  WilsonFlow<Gimpl> WF(eps, Nstep, 1);
  WilsonGaugeAction<Gimpl> WGA(3.0);
  WF.setGaugeAction(&WGA);

  WF.addMeasurement(1, [&](int step, RealD t, const GaugeField &U){
    bool doLog  = (step % logSteps == 0);
    bool doSave = std::find(saveSteps.begin(), saveSteps.end(), step) != saveSteps.end();
    if (!doLog && !doSave) return;

    RealD plaq = WL::avgPlaquette(U);
    RealD Qclv = WL::TopologicalCharge(U);
    RealD Q5Li = WL::TopologicalCharge5Li(U);
    std::cout << GridLogMessage << "FLOW t " << t << " plaq " << plaq << " Qclover " << Qclv << " Q5Li " << Q5Li << std::endl;
    if (!doSave) return;

    std::string tag = timeTag(step * eps);
    ComplexField q5(U.Grid()), q1(U.Grid());
    TopologicalChargeDensity5Li(q5, U);
    TopologicalChargeDensityMxN(q1, U, 1, 1);
    // Checks: density sums against Grid's totals; L1 norms measure how indefinite the density is.
    RealD s5 = TensorRemove(sum(q5)).real(), s1 = TensorRemove(sum(q1)).real();
    RealD a5 = TensorRemove(sum(abs(q5))).real(), a1 = TensorRemove(sum(abs(q1))).real();
    std::cout << GridLogMessage << "SAVE t " << tag
              << " sum q5Li " << s5 << " (Q5Li " << Q5Li << ") sum|q5Li| " << a5
              << " sum q1x1 " << s1 << " (TopologicalChargeMxN(1,1) " << WL::TopologicalChargeMxN(U, 1, 1) << ") sum|q1x1| " << a1
              << std::endl;
    writeFile(q5, densDir + "/q5Li_t" + tag + ".scidac");
    writeFile(q1, densDir + "/q1x1_t" + tag + ".scidac");
    GaugeField Ucopy = U;
    std::string ufile = cfgDir + "/U_flow_t" + tag;
    std::cout << GridLogMessage << "Writing: " << ufile << std::endl;
    NerscIO::writeConfiguration(Ucopy, ufile);
  });

  WF.smear(Uflow, Umu);

  std::cout << GridLogMessage << "Done. Final plaquette " << WL::avgPlaquette(Uflow) << std::endl;
  Grid_finalize();
  return 0;
}
