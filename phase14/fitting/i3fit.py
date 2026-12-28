from distribute import initialize, pool, fit, tasks, guard

if __name__ == '__main__':
    initialize()
    with pool() as workers:
        for job in tasks('i3'):
            guard()
            print('dispatch',job,flush=True)
            fit(workers,*job)
