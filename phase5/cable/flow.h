// Local suboperator. The activation equilibrium is unchanged. The learned
// relaxation factor is evaluated in a compact, two-knot basis plus a bubble.
template <class T> void copy_table(const T &table, double *buffer) {
  for (const auto &knots : table.data) {
    for (const auto &r : knots) {
      *buffer++ = r.inf;
      *buffer++ = r.tau;
    }
  }
}
extern "C" void channel_data(double *buffer) {
  copy_table(hh, buffer);
  copy_table(slow, buffer + 201 * 6);
  copy_table(dend, buffer + (201 + 200) * 6);
}
struct Flow {
  const double *data;
  int size;
  double offset, scale;
  inline void advance(double v, double &a, double &b, double &c,
                      bool first_only) const {
    double x = std::clamp((v - offset) * scale, 0., double(size));
    int i = std::min(int(x), size - 1);
    double f = x - i;
    const double *u = data + 9 * i;
    double q = f * (1. - f);
    auto update = [&](int j, double &y) {
      double eq = u[j] + f * (u[j + 9] - u[j]);
      double wt = u[j + 3] + f * (u[j + 12] - u[j + 3]) + q * u[j + 6];
      y += wt * (eq - y);
    };
    update(0, a);
    if (!first_only) {
      update(1, b);
      update(2, c);
    }
  }
};
