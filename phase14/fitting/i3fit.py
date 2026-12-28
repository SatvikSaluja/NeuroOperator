import os
from contextlib import nullcontext
from distribute import initialize, pool, fit, tasks, guard, D, name

if __name__ == '__main__':
    initialize()
    adam = os.environ['HOST_ROLE'] == 'adam'
    jobs = [j for j in tasks('i3') if (j[-1]=='grad') == adam]
    jobs.sort(key=lambda j: not (D/name(j)).with_suffix('.pkl').exists())
    with (nullcontext() if adam else pool()) as workers:
        for job in jobs:
            guard()
            if (D/name(job)).exists():
                continue
            print('dispatch',job,flush=True)
            if adam:
                with pool() as first:
                    fit(first,*job)
            else:
                fit(workers,*job)
