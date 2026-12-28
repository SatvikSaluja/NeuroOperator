"""Static paired-cell allocation. Run with HOST_ROLE, SLOT and SLOTS."""
import fcntl
from run import *

def tasks(role):
    if role == 'i3':
        for t in ['10','30']:
            for i in range(16,32):
                for a in np.random.default_rng(i).permutation(arms):
                    yield 8,t,i,str(a)
        return
    if role == 'dell':
        for i in range(12,32):
            for t in ['10','30']:
                for a in np.random.default_rng(i).permutation(arms):
                    yield 1,t,i,str(a)
        return
    offload=(C/'i3-enabled').exists()
    panel=[z['cell'] for z in json.load(open(P/'sweeps.json')) if z['eligible']]
    for t in ['real','20','10','30']:
        for i in (panel if t=='real' else range(32)):
            if offload and role!='single' and t in ('10','30') and i>=16: continue
            for a in np.random.default_rng(i).permutation(arms):
                if role=='single':
                    if t in ('10','30') and i>=12: continue
                    yield 1,t,i,str(a)
                elif role=='parallel' and a!='grad':
                    yield 8,t,i,str(a)
                elif role=='adam' and a=='grad':
                    yield 8,t,i,str(a)

def name(job):
    return '-'.join(map(str,job))+'.npz'

def audit():
    groups=[list(tasks(role)) for role in ('dell','single','parallel','adam')]
    if (C/'i3-enabled').exists():
        groups.append(list(tasks('i3')))
        assert list(map(len,groups))==[240,456,420,84,192]
    else:
        assert list(map(len,groups))==[240,456,580,116]
    files={name(x) for group in groups for x in group}
    assert len(files)==1392
    print('completed',sum((D/f).exists() for f in files),'of',len(files))
    return files

def pool():
    return ProcessPoolExecutor(7,mp_context=mp.get_context('spawn'),initializer=initialize)

def execute():
    role=os.environ['HOST_ROLE']
    slot=int(os.environ['SLOT'])
    slots=int(os.environ['SLOTS'])
    cpus=sorted(os.sched_getaffinity(0))
    if role in ('parallel','adam'):
        os.sched_setaffinity(0,cpus[8*slot:8*slot+8])
    else:
        os.sched_setaffinity(0,{cpus[(slot*(2 if role=="dell" else 1)+ (0 if role=='dell' else 8))%len(cpus)]})
    initialize()
    with (pool() if role=='parallel' else nullcontext()) as po:
        jobs=list(tasks(role))
        if role in ('single','dell'):
            jobs=jobs[slot::slots]
        jobs.sort(key=lambda j: not (D/name(j)).with_suffix(".pkl").exists())
        for job in jobs:
            if (D/name(job)).exists(): continue
            # Faster eight-core groups can take the next free fit.
            lock=(D/(name(job)+'.lock')).open('a')
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            if (D/name(job)).exists():
                lock.close()
                continue
            print('start',job,flush=True)
            if role=='adam':
                with pool() as first:
                    fit(first,*job)
            else:
                fit(po,*job)
            lock.close()

if __name__=='__main__':
    if 'HOST_ROLE' in os.environ: execute()
    else:
        files=audit()
        if os.getenv('REQUIRE_ALL') and any(not (D/f).exists() for f in files):sys.exit(1)
