/*  Written 2026-12-27.  Plan: hub, projects/krein/notes/krein-exploration/cluster/local-flow/README.md
 *
 *  Local spectral flow of H_W(M) = gamma_5 (D_W(0) - M).  For the unit sources e_a at a few sites it prints
 *        G_ab = < e_a | H_W(M)^{-1} | e_b >,      a = (site, spin, color).
 *  The local curves of a region are 1/eigenvalue of the block of G on that region (local_flow_read.py).
 *  H^{-1} e_b = D^{-1} gamma_5 e_b, one red-black CG solve per source.
 *
 *  Usage: Example_hw_local_flow <config> <M1,M2,...> <site;site;...> [Grid options],  site = x.y.z.t (Grid order)
 *  Boundary conditions: Grid's default, periodic in all directions, as in Test_wilson_specflow.
 */
#include <Grid/Grid.h>
using namespace std;
using namespace Grid;

static std::vector<std::string> split(const std::string &s, char c) {
  std::vector<std::string> v; std::stringstream ss(s); std::string t;
  while (std::getline(ss,t,c)) if (!t.empty()) v.push_back(t);
  return v;
}

int main(int argc, char **argv) {
  Grid_init(&argc,&argv);
  assert(argc > 3);
  std::string file = argv[1];
  std::vector<std::string> masses = split(argv[2],','), sites = split(argv[3],';');

  GridCartesian         *UGrid   = SpaceTimeGrid::makeFourDimGrid(GridDefaultLatt(),GridDefaultSimd(Nd,vComplexD::Nsimd()),GridDefaultMpi());
  GridRedBlackCartesian *UrbGrid = SpaceTimeGrid::makeFourDimRedBlackGrid(UGrid);
  LatticeGaugeFieldD Umu(UGrid); FieldMetaData header;
  NerscIO::readConfiguration(Umu,header,file);

  std::vector<Coordinate> x;
  for (auto &s : sites) {
    std::vector<std::string> c = split(s,'.');
    assert(c.size() == Nd);
    Coordinate p(Nd); for (int mu = 0; mu < Nd; mu++) p[mu] = std::stoi(c[mu]);
    x.push_back(p);
  }
  Gamma g5(Gamma::Algebra::Gamma5);
  ConjugateGradient<LatticeFermionD> CG(1.0e-8,20000);
  SchurRedBlackDiagMooeeSolve<LatticeFermionD> Solve(CG);

  LatticeFermionD src(UGrid), rhs(UGrid), sol(UGrid);
  for (auto &ms : masses) {
    RealD M = std::stod(ms);
    WilsonFermionD Dw(Umu,*UGrid,*UrbGrid,-M);
    for (int b = 0; b < (int)x.size(); b++)
    for (int s = 0; s < Ns; s++)
    for (int c = 0; c < Nc; c++) {
      SpinColourVectorD e = Zero(); e()(s)(c) = ComplexD(1.0,0.0);
      src = Zero(); pokeSite(e,src,x[b]);
      rhs = g5*src;
      sol = Zero(); Solve(Dw,rhs,sol);
      for (int a = 0; a < (int)x.size(); a++) {
        SpinColourVectorD r; peekSite(r,sol,x[a]);
        for (int sa = 0; sa < Ns; sa++)
        for (int ca = 0; ca < Nc; ca++) {
          ComplexD z = r()(sa)(ca);
          std::cout << GridLogMessage << "LOCG " << std::setprecision(14) << M << " " << a*Ns*Nc+sa*Nc+ca << " " << b*Ns*Nc+s*Nc+c
                    << " " << real(z) << " " << imag(z) << std::endl;
        }
      }
    }
  }
  Grid_finalize();
}
