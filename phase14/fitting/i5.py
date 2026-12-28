"""Run from Dell replay root with the simulator environment."""
import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from physical import C, Cell, Path, guard, steps, np

cell = None

def run(task):
    global cell
    j, pilot = task
    guard()
    path = C / f'train{j}.npz'
    if not pilot and path.exists():
        return 0.
    if cell is None:
        cell = Cell()
    rng = np.random.default_rng(140000+j)
    p = rng.random(30)
    x = steps(rng.uniform(.02, 1.4, 4))
    y = cell.solve(p, x)
    if not np.isfinite(y).all():
        raise ValueError(j)
    if pilot:
        with np.load(Path('reference') / path.name) as ref:
            np.testing.assert_array_equal(x, ref['x'])
            np.testing.assert_array_equal(p, ref['p'])
            np.testing.assert_allclose(y, ref['y'], atol=1e-5, rtol=0)
            return float(abs(y-ref['y']).max())
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, p=p, x=x, y=y)
    tmp.replace(path)
    return 0.

def batch(n, pilot):
    start = time.monotonic()
    with ProcessPoolExecutor(n) as pool:
        error = max(pool.map(run, [(j,pilot) for j in range(8 if pilot else 1024)]))
    elapsed = time.monotonic()-start
    print(json.dumps(dict(workers=n, pilot=pilot, seconds=elapsed,
          peak_child_kib_to_date=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
          pilot_max_mv=error if pilot else None)), flush=True)
    return elapsed

if __name__ == '__main__':
    guard()
    ratio = batch(1, True)/batch(2, True)
    free = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
    n = 2 if ratio > 1.1 and free > 1280*1024 else 1
    print('speedup', ratio, 'selected', n, flush=True)
    batch(n, False)
