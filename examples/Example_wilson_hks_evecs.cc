/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./examples/Example_wilson_hks_evecs.cc

    Copyright (C) 2026

Author: Patrick Oare <poare@bnl.gov>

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

/**
 * Harmonic Krylov-Schur for the eigenvalues of the 4d Wilson operator D_W(m) nearest a list of shifts, writing the
 * eigenvectors and their chiralities. Used to find the real modes of D_W in the window (0, M5) on gradient-flowed
 * configurations (hub: projects/krein/notes/krein-topology/04-index-densities.md section 4.4, step 2).
 *
 * Usage:
 *   Example_wilson_hks_evecs <config> <outDir> <mass> <Nm> <Nk> <Nstop> <maxIter> <s1,s2,...> [Grid options]
 *
 *   config   NERSC gauge configuration.
 *   outDir   For each shift s, writes outDir/shift_<s>/evals.txt and outDir/shift_<s>/evec<i> (SciDAC, i < Nk).
 *   mass     Wilson bare mass m of D_W(m).
 *   s1,...   Real shifts; the harmonic Ritz values nearest each shift are kept (EvalNormSmall about the shift).
 *
 * evals.txt has one line per eigenvector: i (re,im) ritzEstimate chi, with chi = <v|g5|v>/<v|v>, the Krein
 * signature of a real mode. Each is also logged as "MODE shift i re im ritz chi".
 * Boundary conditions are antiperiodic in time, as in the production domain-wall action.
 */

#include <Grid/Grid.h>
#include <Grid/parallelIO/IldgIOtypes.h>
#include <Grid/parallelIO/IldgIO.h>

#include <sys/stat.h>

using namespace std;
using namespace Grid;

template <class T> void writeFile(T& in, std::string const fname){
  #ifdef HAVE_LIME
    std::cout << Grid::GridLogMessage << "Writes to: " << fname << std::endl;
    Grid::emptyUserRecord record;
    Grid::ScidacWriter WR(in.Grid()->IsBoss());
    WR.open(fname);
    WR.writeScidacFieldRecord(in,record,0); // Lexico
    WR.close();
  #endif
}

std::vector<RealD> parseList(const std::string &s) {
  std::vector<RealD> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) out.push_back(std::stod(item));
  return out;
}

std::string shiftTag(RealD s) {
  std::stringstream ss;
  ss << std::fixed << std::setprecision(2) << s;
  return ss.str();
}

int main (int argc, char ** argv)
{
  Grid_init(&argc,&argv);

  if (argc < 9) {
    std::cout << GridLogError << "Usage: " << argv[0]
              << " <config> <outDir> <mass> <Nm> <Nk> <Nstop> <maxIter> <s1,s2,...> [Grid options]" << std::endl;
    Grid_finalize();
    return 1;
  }
  std::string file   = argv[1];
  std::string outDir = argv[2];
  RealD mass         = std::stod(argv[3]);
  int Nm             = std::stoi(argv[4]);
  int Nk             = std::stoi(argv[5]);
  int Nstop          = std::stoi(argv[6]);
  int maxIter        = std::stoi(argv[7]);
  std::vector<RealD> shifts = parseList(argv[8]);

  GridCartesian         * UGrid   = SpaceTimeGrid::makeFourDimGrid(GridDefaultLatt(), GridDefaultSimd(Nd,vComplex::Nsimd()), GridDefaultMpi());
  GridRedBlackCartesian * UrbGrid = SpaceTimeGrid::makeFourDimRedBlackGrid(UGrid);

  std::vector<int> seeds4({1,2,3,4});
  GridParallelRNG RNG4(UGrid);
  RNG4.SeedFixedIntegers(seeds4);

  LatticeGaugeField Umu(UGrid);
  FieldMetaData header;
  NerscIO::readConfiguration(Umu, header, file);
  std::cout << GridLogMessage << "Loaded " << file << ", plaquette " << header.plaquette << std::endl;

  std::vector<Complex> boundary = {1,1,1,-1};
  WilsonFermionD::ImplParams Params(boundary);
  WilsonFermionD Dw(Umu, *UGrid, *UrbGrid, mass, Params);
  NonHermitianLinearOperator<WilsonFermionD, LatticeFermionD> DwLinOp(Dw);

  Gamma g5(Gamma::Algebra::Gamma5);
  LatticeFermionD src(UGrid);
  LatticeFermionD tmp(UGrid);

  std::cout << GridLogMessage << "Harmonic Krylov-Schur on D_W(m = " << mass << "), Nm = " << Nm << ", Nk = " << Nk
            << ", Nstop = " << Nstop << ", maxIter = " << maxIter << ", " << shifts.size() << " shift(s)" << std::endl;

  for (RealD s : shifts) {
    std::string dir = outDir + "/shift_" + shiftTag(s);
    if (UGrid->IsBoss()) mkdir(dir.c_str(), 0755);

    random(RNG4, src);
    ComplexD shift(s, 0.0);
    KrylovSchur<LatticeFermionD> KS(DwLinOp, UGrid, 1e-8, EvalNormSmall);
    KS.doEvalCheck = true;
    std::cout << GridLogMessage << "Running harmonic Krylov-Schur with shift " << shift << std::endl;
    KS(src, maxIter, Nm, Nk, Nstop, &shift, true);

    Eigen::VectorXcd evals = KS.getEvals();
    std::vector<RealD> ritz = KS.getRitzEstimates();
    std::vector<LatticeFermionD> evecs = KS.getEvecs();
    int nOut = std::min<int>(Nk, evecs.size());

    std::ofstream fEval;
    if (UGrid->IsBoss()) fEval.open(dir + "/evals.txt");
    for (int i = 0; i < nOut; i++) {
      tmp = g5 * evecs[i];
      RealD chi = real(innerProduct(evecs[i], tmp)) / norm2(evecs[i]);
      ComplexD lam = evals(i);
      std::cout << GridLogMessage << std::setprecision(10) << "MODE " << s << " " << i << " " << real(lam) << " " << imag(lam)
                << " " << ritz[i] << " " << chi << std::endl;
      if (UGrid->IsBoss()) fEval << std::setprecision(12) << i << " (" << real(lam) << "," << imag(lam) << ") " << ritz[i] << " " << chi << "\n";
      writeFile(evecs[i], dir + "/evec" + std::to_string(i));
    }
    if (UGrid->IsBoss()) fEval.close();
  }

  std::cout << GridLogMessage << "Done" << std::endl;
  Grid_finalize();
  return 0;
}
