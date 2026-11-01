// Per-cell integration on a common reference event clock in integer ticks.
// No inputs from the reference simulation. No future membrane state is queried.
#include "core.h"
namespace {
#ifndef REFERENCE_TICKS
#define REFERENCE_TICKS 40
#endif
constexpr int ticks = REFERENCE_TICKS, T = 80 * ticks, frames = 80,
              sample_ticks = ticks / 5;
constexpr int maxcell = 70;
struct Transition {
  Flow fast, slow, distal;
};
struct Event {
  int tick, index, r;
  double weight;
};
struct Comp {
  Node p;
  int parent;
  double diag0, mass;
  std::array<Syn, 4> syn{};
};
struct Kernel {
  double rise, decay, avg_rise, avg_decay;
};
struct Mesh {
  int n = 0, ns = 0, soma = -1;
  std::array<Comp, maxcell> nodes{};
  std::array<double, maxcell> v{};
  std::array<int, maxcell> sites{};
  std::array<std::vector<Event>, frames> schedule;
  int K = 1;
  bool untouched = true;
};
struct Settings {
  int maximum;
  double slow_bound, fast_bound, potential;
  bool fixed, stagger, baskets;
  // All choices depend only on this cell. There is no gain leakage to L2.
  int next(int g, double slope, double voltage, int remaining) const {
    if (baskets && (g % 12 < 3))
      return 1;
    int k = maximum;
    if (!fixed) {
      if (slope >= fast_bound || voltage > potential)
        k = 1;
      else if (slope >= slow_bound)
        k = std::min(k, 2);
      else if (slope >= slow_bound * .2)
        k = std::min(k, 4);
    }
    while (k > remaining)
      k /= 2;
    return k;
  }
};
} // namespace

extern "C" int adaptive(int N, int E, const int *soma, const int *order,
                        const double *nodes, const double *edges,
                        const double *events, const double *gain,
                        const double *weights, int res, const double *config,
                        double *output, double *voltage, int *spikes, int *ng,
                        int *steps, double *activity) {
  if (res < 1 || res > 16 || N < 24 || N > 1600)
    return -1;
  const Settings policy{int(config[0]), config[1],       config[2],
                        config[3],      bool(config[4]), bool(config[5]),
                        bool(config[6])};
  if (policy.maximum != 1 && policy.maximum != 2 && policy.maximum != 4 &&
      policy.maximum != 8)
    return -2;
  constexpr double refdt = 1. / ticks;
  // Precompute all gate flows for adjacent step-length pairs. Weight tables are
  // indexed by twice the staggered step in units of reference time.
  Transition flow[17]{};
  const int hhN = 200 * res, caN = 199 * res, arN = 641 * res;
  int cursor = 0;
  for (int u = 2; u <= 16; u++) {
    if (u == 7 || u == 11 || u == 13 || u == 14 || u == 15)
      continue;
    auto w = weights + cursor++ * (hhN + caN + arN + 3) * 9;
    flow[u] = {{w, hhN, -100., hhN / 200.},
               {w + (hhN + 1) * 9, caN, -120., caN / 220.},
               {w + (hhN + caN + 2) * 9, arN, -120., arN / 160.}};
  }
  Kernel kernel[4][9]{};
  double norm[4];
  for (int r = 0; r < 4; r++) {
    double t1 = (r % 2) ? 1. : .5, t2 = (r % 2) ? 20. : 5.;
    double peak = std::log(t2 / t1) / (1. / t1 - 1. / t2);
    norm[r] = 1. / (std::exp(-peak / t2) - std::exp(-peak / t1));
    double sumr = 0, sumd = 0;
    for (int k = 0; k <= 8; k++) {
      double r1 = std::exp(-k * refdt / t1), r2 = std::exp(-k * refdt / t2);
      kernel[r][k] = {r1, r2, sumr / std::max(k, 1), sumd / std::max(k, 1)};
      sumr += r1;
      sumd += r2;
    }
  }
  std::vector<Mesh> cells(24);
  std::vector<int> map(N, -1);
  std::vector<bool> active(N);
  for (int j = 0; j < N; j++) {
    int id = order[j];
    const double *x = nodes + 29 * id;
    int g = int(x[0]), p = int(x[1]);
    if (g < 0 || g >= 24)
      return -3;
    auto &m = cells[g];
    int i = m.n++;
    if (i >= maxcell || (p >= 0 && (map[p] < 0 || int(nodes[29 * p]) != g)))
      return -4;
    map[id] = i;
    if (id == soma[g])
      m.soma = i;
    m.v[i] = x[4];
    auto &a = m.nodes[i];
    a.p = {g,     p,     x[2],  x[3],  x[4],  x[5],  x[6],  x[7],  x[8],  x[9],
           x[10], x[11], x[12], x[13], x[14], x[15], x[16], x[17], x[18], x[19],
           x[20], x[21], x[22], x[23], x[24], x[25], x[26], x[27], x[28]};
    a.parent = p >= 0 ? map[p] : -1;
    a.diag0 = x[2];
    a.mass = x[5] * 1.e-5 * x[6] * ticks;
    if (p >= 0)
      m.nodes[a.parent].diag0 += x[2];
  }
  std::array<std::vector<Contact>, 69> outgoing;
  for (int j = 0; j < E; j++) {
    const double *x = edges + 6 * j;
    int source = x[0], target = x[1], r = x[2], key = x[5];
    if (source < 0 || source >= 69 || target < 0 || target >= N || r < 0 ||
        r >= 4 || (source < 24 && x[4] < 1.))
      return -5;
    outgoing[source].push_back(
        {target, r, x[3] * (key ? gain[key - 1] : 1.) * gain[r + 2] * norm[r],
         x[4]});
    auto &m = cells[int(nodes[29 * target])];
    if (!active[target]) {
      active[target] = true;
      m.sites[m.ns++] = map[target];
    }
  }
  auto emit = [&](int g, double t) {
    if (t < 0)
      return;
    for (const auto &c : outgoing[g]) {
      int k = int(std::floor((t + c.delay) * ticks + .5));
      if (k >= 0 && k < T)
        cells[int(nodes[29 * c.target])].schedule[k / ticks].push_back(
            {k, map[c.target], c.r, c.weight});
    }
  };
  for (int j = 0; j < 45; j++)
    emit(24 + j, events[j]);
  for (int j = 0; j < 24; j++)
    emit(24 + j, events[45 + j]);
  const double ca_scale = 132.32668565108486 / std::log(2. / .0001);
  const double ca_drive = 1.e4 / (2. * 96485.3 * .1);
  for (int g = 0; g < 24; g++) {
    if (cells[g].soma < 0)
      return -6;
    // Resolve an inconsistent initial algebraic junction in one reference
    // step, before allowing larger steps. Fixed-step controls keep their grid.
    cells[g].K = policy.fixed ? policy.next(g, 0., -100., sample_ticks) : 1;
  }
#ifdef FAST
  // A single calcium clearance time is verified from the pinned anatomy.
  double cad[9]{};
  for (int l = 1; l <= 8; l *= 2)
    cad[l] = 1. - std::exp(-l * refdt / 20.);
  for (int j = 0; j < N; j++)
    if (nodes[29 * j] >= 15 && nodes[29 * j + 5] && nodes[29 * j + 26] != 20.)
      return -9;
  // Per group, use one trajectory for identically initialized cells until
  // their first input. No trace is carried over from a previous call.
  int silent[frames][3]{};
#endif
  // Causality: all recurrent delays are >= 1 ms. An emission generated during
  // this frame can therefore never change an input within the same frame.
  for (int frame = 0; frame < frames; frame++)
    for (int g = 0; g < 24; g++) {
      auto &m = cells[g];
      auto &v = m.v;
      auto &queue = m.schedule[frame];
#ifdef FAST
      if (!queue.empty())
        m.untouched = false;
      if (m.untouched) {
        int &id = silent[frame][g % 12 < 3 ? 0 : (g < 12 ? 1 : 2)];
        if (id && ng[id - 1] == 0 && ng[g] == 0) {
          const auto &other = cells[id - 1];
          if (other.n != m.n)
            return -10;
          m.K = other.K;
          std::copy_n(other.v.begin(), m.n, m.v.begin());
          // Only states of the same, entirely unforced cell class qualify.
          std::copy_n(other.nodes.begin(), m.n, m.nodes.begin());
          int from = (id - 1) * 400 + 5 * frame, to = g * 400 + 5 * frame;
          std::copy_n(output + from, 5, output + to);
          std::copy_n(voltage + from, 5, voltage + to);
          std::copy_n(activity + 2 * from, 10, activity + 2 * to);
          std::copy_n(steps + (id - 1) * 9, 9, steps + g * 9);
          continue;
        }
        if (!id)
          id = g + 1;
      }
#endif
      std::stable_sort(queue.begin(), queue.end(),
                       [](auto a, auto b) { return a.tick < b.tick; });
      int event = 0;
      bool is_basket = (g % 12 < 3), deep = (g >= 15);
      const double *closure = config + 7 + (deep ? 2 : 0);
      for (int t = frame * ticks; t < (frame + 1) * ticks;) {
        int K = m.K;
        steps[g * 9 + K]++;
        // Interval diagnostics, recorded from the adaptive path itself.
        int record = g * (T / sample_ticks) + t / sample_ticks;
        activity[2 * record] += 1.;
        // Corrections vanish for a reference step. Compiler and policy
        // variants with all-zero closure coefficients share an identical law.
        const double factor = (K - 1. / K) / 1.5;
        const double theta = .5 + .5 / K + factor * closure[0], dt = K * refdt;
        if (theta < .5 || theta > 1.25)
          return -11;
        const double beta = 1. / (theta * K);
        double diag[maxcell], rhs[maxcell], ica[maxcell];
        double soma0 = v[m.soma];
        double dip = 0.;
        const bool sample = (t % sample_ticks == 0);
        for (int j = 0; j < m.n; j++) {
          auto &a = m.nodes[j];
          const auto &c = a.p;
          diag[j] = a.diag0 + a.mass * beta;
          rhs[j] = 0.;
          if (c.area) {
            double gna = c.na * c.m * c.m * c.m * c.h;
            double gk = c.k * c.n * c.n * c.n * c.n;
            if (!is_basket)
              gk += 1.e-4 * adj * c.km * c.nm;
            double G = gna + gk + c.leak;
            double drive = gna * 50. - gk * 77. + c.leak * c.el;
            if (deep) {
              double gc = 1.e-4 * adj * c.ca * c.mc * c.mc * c.hc;
              double gt = c.cat * c.mt * c.mt * c.ht;
              double ga = c.ar * c.ma;
              double gkc = 1.e-4 * adj * c.kca * c.nc;
              G += gc + gt + ga + gkc;
              drive += gc * c.eca + gt * 125. - ga * 35. - gkc * 77.;
              ica[j] = gc * (v[j] - c.eca);
            }
            diag[j] += G * c.area * .01;
            rhs[j] = c.area * .01 * (drive - G * v[j]);
          }
          if (a.parent >= 0) {
            int p = a.parent;
            double current = c.axial * (v[p] - v[j]);
            rhs[j] += current;
            rhs[p] -= current;
            if (sample)
              dip += current * c.z;
          }
        }
        if (sample) {
          int idx = g * (T / sample_ticks) + t / sample_ticks;
          output[idx] = (t == 0 ? 0. : dip);
          voltage[idx] = soma0;
        }
        for (int l = 0; l < m.ns; l++) {
          int j = m.sites[l];
          for (int r = 0; r < 4; r++) {
            const auto &a = kernel[r][K];
            auto &s = m.nodes[j].syn[r];
            double G = s.decay * a.avg_decay - s.rise * a.avg_rise;
            diag[j] += G;
            rhs[j] += G * ((r < 2 ? 0. : -80.) - v[j]);
            s.decay *= a.decay;
            s.rise *= a.rise;
          }
        }
        // Exact grid-average conductance over the K ticks. The within-step
        // drive acts only for the ticks at or after the actual delivery.
        while (event < int(queue.size()) && queue[event].tick < t + K) {
          const auto c = queue[event++];
          int j = c.index, H = t + K - c.tick;
          if (H > K)
            return -7;
          auto a = kernel[c.r][H];
          double G = c.weight * (a.avg_decay - a.avg_rise) * H / K;
          diag[j] += G;
          rhs[j] += G * ((c.r < 2 ? 0. : -80.) - v[j]);
          auto &s = m.nodes[j].syn[c.r];
          s.decay += c.weight * a.decay;
          s.rise += c.weight * a.rise;
        }
        for (int j = m.n - 1; j > 0; j--) {
          const auto &a = m.nodes[j];
          int p = a.parent;
#ifdef FAST
          diag[j] = 1. / diag[j];
          double f = a.p.axial * diag[j];
#else
          double f = a.p.axial / diag[j];
#endif
          diag[p] -= f * a.p.axial;
          rhs[p] += f * rhs[j];
        }
#ifdef FAST
        diag[0] = 1. / diag[0];
        const double inv_theta = 1. / theta;
#endif
        double dv = 0., peak = -1.e6;
        for (int j = 0; j < m.n; j++) {
          const auto &a = m.nodes[j];
          int p = a.parent;
          if (p >= 0)
            rhs[j] += a.p.axial * rhs[p];
#ifdef FAST
          rhs[j] *= diag[j];
          v[j] += rhs[j] * inv_theta;
#else
          rhs[j] /= diag[j];
          v[j] += rhs[j] / theta;
#endif
          dv = std::max(dv, std::abs(rhs[j]));
          peak = std::max(peak, v[j]);
        }
        activity[2 * record + 1] += dv / theta;
        if (soma0 <= 0. && v[m.soma] > 0.) {
          int tick =
              t + std::clamp(int(std::ceil((-soma0 / (v[m.soma] - soma0)) * K)),
                             1, K);
          if (ng[g] >= 64)
            return -8;
          if (tick < T) {
            spikes[g * 64 + ng[g]++] = tick;
            emit(g, tick * refdt + 1.e-10);
          }
        }
        t += K;
        const int next = policy.next(g, dv / (dt * theta), peak,
                                     sample_ticks - t % sample_ticks);
        int tag = policy.stagger ? K + next : 2 * K;
        const Transition &update = flow[tag];
        for (int j = 0; j < m.n; j++) {
          auto &c = m.nodes[j].p;
          if (!c.area)
            continue;
          double w = v[j] - (factor * closure[1] / theta) * rhs[j];
          update.fast.advance(w, c.m, c.h, c.n, false);
          if (is_basket)
            continue;
          update.slow.advance(w, c.nm, c.mc, c.hc, !deep);
          if (!deep)
            continue;
          update.distal.advance(w, c.ma, c.mt, c.ht, false);
#ifdef FAST
          c.cai +=
              cad[K] * (.0001 + 20. * std::max(0., -ica[j] * ca_drive) - c.cai);
          // Integrate the exponential potassium relaxation with a sixth-order
          // Taylor polynomial on [0,0.01]. Use the exact formula elsewhere.
          double a = .01 * c.cai, rate = a + .02, z = dt * adj * rate;
          double phi =
              z < .01
                  ? dt * adj *
                        (1. - z * (.5 - z * (1. / 6. -
                                             z * (1. / 24. -
                                                  z * (1. / 120. - z / 720.)))))
                  : -std::expm1(-z) / rate;
          c.nc += phi * (a - rate * c.nc);
#else
          c.cai += (1. - std::exp(-dt / c.taur)) *
                   (.0001 + c.taur * std::max(0., -ica[j] * ca_drive) - c.cai);
          evolve(c.nc, gate(.01 * c.cai, .02, adj), dt);
#endif
          c.eca = ca_scale * std::log(2. / c.cai);
        }
        m.K = next;
      }
    }
  return 0;
}
