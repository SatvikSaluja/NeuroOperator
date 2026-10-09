#pragma once
// Fixed-geometry single-rank cable baseline for the archived HNN Jones mesh.
// Equations and table grids follow the vendored HNN mechanisms (see METHODS).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {
constexpr double temp = 37.0;
const double adj = std::pow(2.3, (temp - 23. - 30.7) / 10.);
struct Rate {
  double inf, tau;
};
inline Rate gate(double a, double b, double factor = 1.) {
  return {a / (a + b), 1. / (factor * (a + b))};
}
inline double trap(double x, double d) {
  return std::abs(x / d) < 1.e-6 ? d * (1. - x / (2 * d))
                                 : x / (std::exp(x / d) - 1.);
}
template <int N, int K, int A, int B> struct Table {
  using Row = std::array<Rate, K>;
  std::array<Row, N + 1> data;
  template <class F> Table(F f) {
    for (int i = 0; i <= N; i++)
      data[i] = f(A + i * ((B - A) / double(N)));
  }
  inline Row operator()(double v) const {
    double x = std::clamp((v - A) * (double(N) / (B - A)), 0., double(N));
    int i = std::min(int(x), N - 1);
    double r = x - i;
    Row out;
    for (int j = 0; j < K; j++) {
      auto a = data[i][j], b = data[i + 1][j];
      out[j] = {a.inf + r * (b.inf - a.inf), a.tau + r * (b.tau - a.tau)};
    }
    return out;
  }
};
const Table<200, 3, -100, 100> hh([](double v) {
  return std::array<Rate, 3>{
      gate(.1 * trap(-v - 40., 10.), 4. * std::exp(-(v + 65.) / 18.)),
      gate(.07 * std::exp(-(v + 65.) / 20.),
           1. / (std::exp(-(v + 35.) / 10.) + 1.)),
      gate(.01 * trap(-v - 55., 10.), .125 * std::exp(-(v + 65.) / 80.))};
});
const Table<199, 3, -120, 100> slow([](double v) {
  return std::array<Rate, 3>{
      gate(.001 * trap(-v - 30., 9.), .001 * trap(v + 30., 9.), adj),
      gate(.055 * trap(-27. - v, 3.8), .94 * std::exp((-75. - v) / 17.), adj),
      gate(.000457 * std::exp((-13. - v) / 50.),
           .0065 / (std::exp((-v - 15.) / 28.) + 1.), adj)};
});
const Table<641, 3, -120, 40> dend([](double v) {
  return std::array<Rate, 3>{
      Rate{1. / (1. + std::exp((v + 75.) / 5.5)),
           1. / (std::exp(-14.6 - .086 * v) + std::exp(-1.87 + .07 * v))},
      Rate{1. / (1. + std::exp((-v - 56.) / 6.2)),
           .204 + .333 / (std::exp((v + 15.8) / 18.2) +
                          std::exp((-v - 131.) / 16.7))},
      Rate{1. / (1. + std::exp((v + 80.) / 4.)),
           v < -81. ? .333 * std::exp((v + 466.) / 66.6)
                    : 9.32 + .333 * std::exp((-v - 21.) / 10.5)}};
});
inline void evolve(double &a, Rate f, double dt) {
  a += (1. - std::exp(-dt / f.tau)) * (f.inf - a);
}
struct Contact {
  int target, r;
  double weight, delay;
};
struct Impulse {
  int target, r;
  double rise, decay;
};
struct Syn {
  double rise = 0, decay = 0;
};
struct Node {
  int gid, parent;
  double axial, z, v0, area, cm, na, k, leak, el, m, h, n, km, nm, ca, mc, hc,
      ar, ma, cat, mt, ht, kca, nc, taur, cai, eca;
};
} // namespace
#include "flow.h"
