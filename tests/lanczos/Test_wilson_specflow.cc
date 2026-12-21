/*************************************************************************************

Grid physics library, www.github.com/paboyle/Grid

Source file: ./tests/Test_dwf_lanczos.cc

Copyright (C) 2015

Author: Chulwoo Jung <chulwoo@bnl.gov>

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

See the full license in the file "LICENSE" in the top level distribution
directory
*************************************************************************************/
/*  END LEGAL */
#include <Grid/Grid.h>
#include <Grid/parallelIO/IldgIOtypes.h>
#include <Grid/parallelIO/IldgIO.h>

using namespace std;
using namespace Grid;
 ;

typedef WilsonFermionD FermionOp;
typedef typename WilsonFermionD::FermionField FermionField;


RealD AllZero(RealD x) { return 0.; }

template <class T> void writeFile(T& in, std::string const fname){
#ifdef HAVE_LIME
  Grid::emptyUserRecord record;
  Grid::ScidacWriter WR(in.Grid()->IsBoss());
  WR.open(fname);
  WR.writeScidacFieldRecord(in,record,0); // Lexico
  WR.close();
#endif
}

namespace Grid {

struct LanczosParameters: Serializable {
  GRID_SERIALIZABLE_CLASS_MEMBERS(LanczosParameters,
		  		RealD, mass ,
	  			RealD, ChebyLow,
	  			RealD, ChebyHigh,
	  			Integer, ChebyOrder,
	  			RealD, MassStep,
	  			RealD, MassEnd,
	  			Integer, Nstop,
	  			Integer, SaveDensity)
// SaveDensity: > 0 writes, for the first SaveDensity eigenvectors at every mass, the site density |v(x)|^2
// and the chirality density v(x)^dag g5 v(x) (spin and colour summed, GRID_D_Complex SciDAC) to
// ./dens_<mass>_<i> and ./chi_<mass>_<i>, and logs each one's participation ratio
// (sum n)^2/(V sum n^2), V the number of sites ("LOC mass i h chi pr"); 0 or missing: off.
// MassStep, MassEnd, Nstop: the scan is mass, mass + MassStep, ... down to MassEnd (inclusive), with the
// Nstop lowest |h| printed at each mass. The XML reader leaves a missing field at 0, so MassStep >= 0,
// MassEnd >= mass and Nstop <= 0 mean "not given" and fall back to the original -0.1, -4.9 and 10.
//                                  Integer, StartTrajectory,
//                                  Integer, Trajectories, /* @brief Number of sweeps in this run */
//                                  bool, MetropolisTest,
//                                  Integer, NoMetropolisUntil,
//                                  std::string, StartingType,
//                                  Integer, SW,
//				  RealD, Kappa,
//                                  IntegratorParameters, MD)

  LanczosParameters() {
    ////////////////////////////// Default values
      mass = 0;
      MassStep = -0.1;
      MassEnd  = -4.9;
      Nstop    = 10;
      SaveDensity = 0;
//    MetropolisTest    = true;
//    NoMetropolisUntil = 10;
//    StartTrajectory   = 0;
//    SW                = 2;
//    Trajectories      = 10;
//    StartingType      = "HotStart";
    /////////////////////////////////
  }

  template <class ReaderClass >
  LanczosParameters(Reader<ReaderClass> & TheReader){
    initialize(TheReader);
  }

  template < class ReaderClass > 
  void initialize(Reader<ReaderClass> &TheReader){
//    std::cout << GridLogMessage << "Reading HMC\n";
    read(TheReader, "HMC", *this);
  }


  void print_parameters() const {
//    std::cout << GridLogMessage << "[HMC parameters] Trajectories            : " << Trajectories << "\n";
//    std::cout << GridLogMessage << "[HMC parameters] Start trajectory        : " << StartTrajectory << "\n";
//    std::cout << GridLogMessage << "[HMC parameters] Metropolis test (on/off): " << std::boolalpha << MetropolisTest << "\n";
//    std::cout << GridLogMessage << "[HMC parameters] Thermalization trajs    : " << NoMetropolisUntil << "\n";
//    std::cout << GridLogMessage << "[HMC parameters] Starting type           : " << StartingType << "\n";
//    MD.print_parameters();
  }
  
};

}

int main(int argc, char** argv) {
  Grid_init(&argc, &argv);

  GridCartesian* UGrid = SpaceTimeGrid::makeFourDimGrid(
      GridDefaultLatt(), GridDefaultSimd(Nd, vComplex::Nsimd()),
      GridDefaultMpi());
  GridRedBlackCartesian* UrbGrid =
      SpaceTimeGrid::makeFourDimRedBlackGrid(UGrid);
  GridCartesian* FGrid = UGrid;
  GridRedBlackCartesian* FrbGrid = UrbGrid;
//  printf("UGrid=%p UrbGrid=%p FGrid=%p FrbGrid=%p\n", UGrid, UrbGrid, FGrid, FrbGrid);

  std::vector<int> seeds4({1, 2, 3, 4});
  std::vector<int> seeds5({5, 6, 7, 8});
  GridParallelRNG RNG5(FGrid);
  RNG5.SeedFixedIntegers(seeds5);
  GridParallelRNG RNG4(UGrid);
  RNG4.SeedFixedIntegers(seeds4);
  GridParallelRNG RNG5rb(FrbGrid);
  RNG5.SeedFixedIntegers(seeds5);

  LatticeGaugeField Umu(UGrid);
//  SU<Nc>::HotConfiguration(RNG4, Umu);

  FieldMetaData header;
  std::string file("./config");

  int precision32 = 0;
  int tworow      = 0;
//  NerscIO::writeConfiguration(Umu,file,tworow,precision32);
  NerscIO::readConfiguration(Umu,header,file);

/*
  std::vector<LatticeColourMatrix> U(4, UGrid);
  for (int mu = 0; mu < Nd; mu++) {
    U[mu] = PeekIndex<LorentzIndex>(Umu, mu);
  }
*/

  int Nstop = 10;
  int Nk = 20;
  int Np = 80;
  int Nm = Nk + Np;
  int MaxIt = 10000;
  RealD resid = 1.0e-5;

  RealD mass = -1.0;

  LanczosParameters LanParams;
#if 1
  {
    XmlReader  HMCrd("LanParams.xml");
    read(HMCrd,"LanczosParameters",LanParams);
  }
#else
  {
    LanParams.mass = mass;
  }
#endif
  std::cout << GridLogMessage<< LanParams <<std::endl;
  { 
    XmlWriter HMCwr("LanParams.xml.out");
    write(HMCwr,"LanczosParameters",LanParams);
  }

  mass=LanParams.mass;
  RealD MassStart = LanParams.mass;
  RealD MassStep  = ( LanParams.MassStep < 0.0 )       ? LanParams.MassStep : -0.1;
  RealD MassEnd   = ( LanParams.MassEnd  < MassStart ) ? LanParams.MassEnd  : -4.9;
  if ( LanParams.Nstop > 0 ) Nstop = LanParams.Nstop;
  GRID_ASSERT( Nstop <= Nk );
  // mass_k = MassStart + k MassStep, computed from k so the printed masses do not drift; MassEnd inclusive
  int NMass = 1 + (int)std::floor( (MassEnd - MassStart)/MassStep + 0.5 );
  std::cout << GridLogMessage << "Spectral flow: mass " << MassStart << " to " << MassEnd << " in steps of "
            << MassStep << " (" << NMass << " masses), Nstop " << Nstop << std::endl;

for (int k = 0; k < NMass; k++) {
  mass = MassStart + k*MassStep;
  FermionOp WilsonOperator(Umu,*FGrid,*FrbGrid,mass);
  MdagMLinearOperator<FermionOp,FermionField> HermOp(WilsonOperator); /// <-----
  //SchurDiagTwoOperator<FermionOp,FermionField> HermOp(WilsonOperator);
  Gamma5HermitianLinearOperator <FermionOp,LatticeFermion> HermOp2(WilsonOperator); /// <-----

  std::vector<double> Coeffs{0, 1.};
  Polynomial<FermionField> PolyX(Coeffs);
//  Chebyshev<FermionField> Cheby(0.5, 60., 31);
//                                  RealD, ChebyLow,
//                                RealD, ChebyHigh,
//                                Integer, ChebyOrder)

  Chebyshev<FermionField> Cheby(LanParams.ChebyLow,LanParams.ChebyHigh,LanParams.ChebyOrder);

  FunctionHermOp<FermionField> OpCheby(Cheby,HermOp);
     PlainHermOp<FermionField> Op     (HermOp);
     PlainHermOp<FermionField> Op2     (HermOp2);

  ImplicitlyRestartedLanczos<FermionField> IRL(OpCheby, Op2, Nstop, Nk, Nm, resid, MaxIt);

  std::vector<RealD> eval(Nm);
  FermionField src(FGrid);
  gaussian(RNG5, src);
  std::vector<FermionField> evec(Nm, FGrid);
  for (int i = 0; i < 1; i++) {
    std::cout << i << " / " << Nm << " grid pointer " << evec[i].Grid()
              << std::endl;
  };

  int Nconv;
  IRL.calc(eval, evec, src, Nconv);

  std::cout << mass <<" : " << eval << std::endl;

  Gamma g5(Gamma::Algebra::Gamma5) ;
  ComplexD dot;
  FermionField tmp(FGrid);
  for (int i = 0; i < Nstop ; i++) {
    tmp = g5*evec[i];
    dot = innerProduct(tmp,evec[i]);
    std::cout << mass << " : " << eval[i]  << " " << real(dot) << " " << imag(dot)  << std::endl ;
  }
  // Site and chirality densities of the first SaveDensity eigenvectors (LOC lines, dens_/chi_ files)
  for (int i = 0; i < std::min((int)LanParams.SaveDensity, Nconv) ; i++) {
    LatticeComplexD n(UGrid), q(UGrid);
    n = localInnerProduct(evec[i],evec[i]);
    tmp = g5*evec[i];
    q = localInnerProduct(evec[i],tmp);
    const RealD s1 = real(TensorRemove(sum(n)));
    const RealD s2 = real(TensorRemove(sum(n*n)));
    const RealD pr = s1*s1/(UGrid->gSites()*s2);
    std::cout << GridLogMessage << "LOC " << mass << " " << i << " " << eval[i] << " "
              << real(TensorRemove(sum(q)))/s1 << " " << pr << std::endl;
    std::stringstream tag;
    tag << std::fixed << std::setprecision(2) << mass << "_" << i;
    writeFile(n,"dens_"+tag.str());
    writeFile(q,"chi_"+tag.str());
  }
  src  = evec[0]+evec[1]+evec[2];
}

  Grid_finalize();
}
