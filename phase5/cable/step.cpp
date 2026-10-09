#include "core.h"
// t=0 and all steps to 80 ms exclusive. Inputs contain only anatomy, gains,
// external timestamps and fixed numerical settings. One row per spatial node.
extern "C" int simulate(int N, int n, int E, const int *counts, const int *soma,
                        const int *order, const double *nodes,
                        const double *edges, const double *events,
                        const double *gain, double *output, double *voltage,
                        int *spikes, int *ng, int resolution, int delivery,
                        int calcium, const double *weights) {
  if (n < 10 || n > 80 || N < 24 || N > 1600)
    return -1;
  if (delivery && (40 % n || n >= 40))
    return -6;
  if (resolution < 0 || resolution > 64)
    return -4;
  const int hhN = 200 * resolution, caN = 199 * resolution,
            arN = 641 * resolution;
  const Flow fast = {weights, hhN, -100., hhN / 200.};
  const Flow delayed = {weights + (hhN + 1) * 9, caN, -120., caN / 220.};
  const Flow wh = {weights + (hhN + caN + 2) * 9, arN, -120., arN / 160.};
  const double dt = 1. / n;
  // The matrix below solves for theta times delta-V. Default theta=1.
  const double theta = gain[6], gate_mix = gain[7], syn_phase = gain[8];
  if (theta < .5 || theta > 1.25)
    return -5;
  const int T = n * 80;
  const int real = counts[0], basket = counts[1], upper = counts[2];
  std::vector<Node> a(N);
  std::vector<double> v(N), rhs(N), diag(N), base(N), ica(N);
  std::vector<int> sites;
  std::vector<std::array<Syn, 4>> syn(N);
  std::vector<bool> active(N);
  std::vector<std::vector<Impulse>> queue(T + 1);
  struct Partial {
    int target;
    double g, e;
  };
  std::vector<std::vector<Partial>> partial(T + 1);
  std::array<std::vector<Contact>, 69> outgoing;
  double up[4], down[4], norm[4], ru[4], rd[4];
  for (int r = 0; r < 4; r++) {
    double t1 = (r % 2) ? 1. : .5, t2 = (r % 2) ? 20. : 5.;
    double peak = std::log(t2 / t1) / (1. / t1 - 1. / t2);
    norm[r] = 1. / (std::exp(-peak / t2) - std::exp(-peak / t1));
    up[r] = std::exp(-dt / t1);
    down[r] = std::exp(-dt / t2);
    ru[r] = std::exp(-dt * syn_phase / t1);
    rd[r] = std::exp(-dt * syn_phase / t2);
    if (delivery >= 2) {
      // Average analytically propagated Exp2Syn state at the K reference nodes.
      ru[r] = rd[r] = 0.;
      for (int l = 0; l < 40 / n; l++) {
        ru[r] += std::exp(-l * .025 / t1) / (40 / n);
        rd[r] += std::exp(-l * .025 / t2) / (40 / n);
      }
    }
  }
  for (int j = 0; j < N; j++) {
    const double *x = nodes + 29 * j;
    a[j] = {int(x[0]), int(x[1]), x[2],  x[3],  x[4],  x[5],  x[6],  x[7],
            x[8],      x[9],      x[10], x[11], x[12], x[13], x[14], x[15],
            x[16],     x[17],     x[18], x[19], x[20], x[21], x[22], x[23],
            x[24],     x[25],     x[26], x[27], x[28]};
    v[j] = x[4];
    base[j] += x[2] + x[5] * 1.e-5 * x[6] * n / theta;
    if (a[j].parent >= 0)
      base[a[j].parent] += x[2];
  }
  for (int j = 0; j < E; j++) {
    const double *x = edges + 6 * j;
    int source = x[0], target = x[1], r = x[2], key = x[5];
    if (source < 0 || source >= 69 || target < 0 || target >= real || r < 0 ||
        r >= 4)
      return -2;
    outgoing[source].push_back(
        {target, r, x[3] * (key ? gain[key - 1] : 1.) * gain[r + 2] * norm[r],
         x[4]});
    if (!active[target]) {
      active[target] = true;
      sites.push_back(target);
    }
  }
  auto emit = [&](int gid, double t) {
    if (t < 0)
      return;
    for (auto &c : outgoing[gid]) {
      if (delivery == 0 || (delivery == 1 && gid < 24)) {
        int ix = int(std::floor((t + c.delay) * n + .5));
        if (ix >= 0 && ix < T)
          queue[ix].push_back({c.target, c.r, c.weight, c.weight});
        continue;
      }
      // Only a source timestamp and a contact delay are used. The original
      // 0.025 ms delivery grid is known even when the solver takes larger
      // steps.
      const int K = 40 / n;
      int fine = int(std::floor((t + c.delay) * 40. + .5));
      int ix = (fine + K - 1) / K;
      if (ix < 0 || ix > T)
        continue;
      int age = ix * K - fine;
      double t1 = (c.r % 2) ? 1. : .5, t2 = (c.r % 2) ? 20. : 5.;
      double rise = c.weight * std::exp(-age * .025 / t1),
             decay = c.weight * std::exp(-age * .025 / t2);
      queue[ix].push_back({c.target, c.r, rise, decay});
      if (age > 1 && ix > 0) {
        double g = 0.;
        for (int m = 1; m < age; m++)
          g += c.weight *
               (std::exp(-m * .025 / t2) - std::exp(-m * .025 / t1)) / K;
        partial[ix - 1].push_back({c.target, g, c.r < 2 ? 0. : -80.});
      }
    }
  };
  for (int j = 0; j < 45; j++)
    emit(24 + j, events[j]);
  for (int j = 0; j < 24; j++)
    emit(24 + j, events[45 + j]);
  const double ca_scale = 132.32668565108486 / std::log(2. / .0001);
  const double ca_drive = 1.e4 / (2. * 96485.3 * .1);
  for (int k = 0; k < T; k++) {
    // Dipole projection from signed axial currents. Emit spikes only on
    // upcrossing.
    for (int g = 0; g < 24; g++)
      voltage[g * T + k] = v[soma[g]];
    for (int j = 0; j < N; j++) {
      auto &c = a[j];
      if (k > 0 && c.parent >= 0 && c.z != 0.)
        output[c.gid * T + k] += (v[c.parent] - v[j]) * c.axial * c.z;
    }
    for (auto &ev : queue[k]) {
      auto &q = syn[ev.target][ev.r];
      q.rise += ev.rise;
      q.decay += ev.decay;
    }
    std::copy(base.begin(), base.end(), diag.begin());
    std::fill(rhs.begin(), rhs.end(), 0.);
    for (int j = 0; j < real; j++) {
      auto &c = a[j];
      double gna = c.na * c.m * c.m * c.m * c.h;
      double gk = c.k * c.n * c.n * c.n * c.n;
      if (j >= basket)
        gk += 1.e-4 * adj * c.km * c.nm;
      double G = gna + gk + c.leak;
      double drive = gna * 50. - gk * 77. + c.leak * c.el;
      if (j >= upper) {
        double gc = 1.e-4 * adj * c.ca * c.mc * c.mc * c.hc;
        double gt = c.cat * c.mt * c.mt * c.ht;
        double ga = c.ar * c.ma;
        double gkc = 1.e-4 * adj * c.kca * c.nc;
        G += gc + gt + ga + gkc;
        drive += gc * c.eca + gt * 125. - ga * 35. - gkc * 77.;
        ica[j] = gc * (v[j] - c.eca);
      }
      double area = c.area * .01;
      diag[j] += G * area;
      rhs[j] = area * (drive - G * v[j]);
    }
    for (const auto &event : partial[k]) {
      const int j = event.target;
      diag[j] += event.g;
      rhs[j] += event.g * (event.e - v[j]);
    }
    for (int j : sites) {
      for (int r = 0; r < 4; r++) {
        auto &s = syn[j][r];
        double g = s.decay * rd[r] - s.rise * ru[r];
        diag[j] += g;
        rhs[j] += g * ((r < 2 ? 0. : -80.) - v[j]);
        s.decay *= down[r];
        s.rise *= up[r];
      }
    }
    for (int j = 0; j < N; j++) {
      int p = a[j].parent;
      if (p >= 0) {
        double i = a[j].axial * (v[p] - v[j]);
        rhs[j] += i;
        rhs[p] -= i;
      }
    }
    // Tree elimination and back substitution for the implicit voltage
    // increment.
    for (int r = N - 1; r >= 0; r--) {
      int j = order[r], p = a[j].parent;
      if (p >= 0) {
        double f = a[j].axial / diag[j];
        diag[p] -= f * a[j].axial;
        rhs[p] += f * rhs[j];
      }
    }
    for (int r = 0; r < N; r++) {
      int j = order[r], p = a[j].parent;
      if (p >= 0)
        rhs[j] += a[j].axial * rhs[p];
      rhs[j] /= diag[j];
      v[j] += rhs[j] / theta;
    }
    for (int g = 0; g < 24; g++) {
      if (k + 1 < T && voltage[g * T + k] <= 0. && v[soma[g]] > 0.) {
        if (ng[g] >= 64)
          return -3;
        spikes[g * 64 + ng[g]++] = k + 1;
        double timestamp = (k + 1) * dt;
        if (delivery >= 3) {
          double before = voltage[g * T + k], after = v[soma[g]];
          double fraction = -before / (after - before);
          const int K = 40 / n;
          timestamp =
              (k * K + std::clamp(int(std::ceil(fraction * K)), 1, K)) * .025;
        }
        emit(g, timestamp + 1.e-10);
      }
    }
    for (int j = 0; j < real; j++) {
      Node &c = a[j];
      double w = v[j] - (gate_mix / theta) * rhs[j];
      if (resolution) {
        fast.advance(w, c.m, c.h, c.n, false);
        if (j < basket)
          continue;
        delayed.advance(w, c.nm, c.mc, c.hc, j < upper);
        if (j < upper)
          continue;
        wh.advance(w, c.ma, c.mt, c.ht, false);
      } else {
        auto f = hh(w);
        evolve(c.m, f[0], dt);
        evolve(c.h, f[1], dt);
        evolve(c.n, f[2], dt);
        if (j < basket)
          continue;
        auto z = slow(w);
        evolve(c.nm, z[0], dt);
        if (j < upper)
          continue;
        evolve(c.mc, z[1], dt);
        evolve(c.hc, z[2], dt);
        auto u = dend(w);
        evolve(c.ma, u[0], dt);
        evolve(c.mt, u[1], dt);
        evolve(c.ht, u[2], dt);
      }
      double old_ca = c.cai;
      c.cai += (1. - std::exp(-dt / c.taur)) *
               (.0001 + c.taur * std::max(0., -ica[j] * ca_drive) - c.cai);
      evolve(c.nc, gate(.01 * ((calcium & 1) ? old_ca : c.cai), .02, adj), dt);
      c.eca = ca_scale * std::log(2. / ((calcium & 2) ? old_ca : c.cai));
    }
  }
  return 0;
}
