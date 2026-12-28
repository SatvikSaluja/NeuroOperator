"""Read-only sidecar. Run from the same project root as the owning service."""
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import numpy as np

host = sys.argv[1]
unit = dict(lenovo='fit14', i5='fit14-dell', i3='fit14-i3')[host]+'.service'
root = Path('phase14/cache/fit')
out = root/'monitor'/host
out.mkdir(parents=True, exist_ok=True)
ticks = os.sysconf('SC_CLK_TCK')
keys = ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']
deadline = dt.datetime(2027,1,19,tzinfo=dt.timezone.utc).timestamp()

def log(stream, **fields):
    with (out/(stream+'.jsonl')).open('a') as file:
        print(json.dumps(fields,separators=(',',':')),file=file)

def sensors(pattern):
    values={}
    for f in Path('/sys').glob(pattern):
        try:
            values[str(f)] = int(f.read_text())
        except (OSError,ValueError):
            pass
    return values or None

def processes():
    rows={}
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if p.stat().st_uid != os.getuid(): continue
            group = (p/'cgroup').read_text().strip().split('/')[-1]
            if group not in (unit,'neuro14-search.service'): continue
            s = (p/'stat').read_text().rsplit(')',1)[1].split()
            if not (p/'comm').read_text().startswith('python'): continue
            pid=int(p.name)
            env=dict(x.split('=',1) for x in (p/'environ').read_bytes().decode(errors='replace').split(chr(0)) if '=' in x)
            job=None
            for f in (p/'fd').iterdir():
                try: target=Path(os.readlink(f))
                except OSError: continue
                if target.name.endswith('.npz.lock') and target.parent.name=='jobs':
                    job=target.name[:-9]
            rows[pid]=[int(s[1]),int(s[36]),sorted(os.sched_getaffinity(pid)),int(s[17]),
                       int(s[11])+int(s[12]),job,group,[env.get(k) for k in keys],int(s[19])]
        except (OSError,ValueError,IndexError):
            continue
    return rows

def journals(since):
    cmd=['journalctl','--user','-u',unit,'--no-pager','-o','json','--since',since]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True) as p:
        for line in p.stdout:
            row=json.loads(line)
            msg=row.get('MESSAGE','')
            if isinstance(msg,str) and re.fullmatch(r"(start|dispatch) \([18], '(10|20|30|real)', [0-9]+, '[a-z]+'\)",msg):
                record=out/('start-'+row['__REALTIME_TIMESTAMP']+'-'+row.get('_PID','0'))
                if not record.exists(): record.write_text(msg+'\n')

def results():
    for f in (root/'jobs').glob('*.npz'):
        if host=='lenovo' and f.stat().st_nlink>1: continue
        dest=out/(f.stem+'.json')
        if dest.exists():continue
        with np.load(f,allow_pickle=False) as z:
            data={k:z[k].item() for k in z.files if k.endswith(('_calls','_cpu','_wall','_n'))}
        tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(host=host,job=f.stem,mtime=f.stat().st_mtime,counters=data)))
        tmp.replace(dest)

if __name__=='__main__':
    log('meta',host=host,ticks=ticks,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        columns=['ppid','last_vcpu','affinity','threads','cpu_ticks','job','service',keys,'start_ticks'])
    last=0
    while time.time()<deadline:
        now=time.time()
        rows=processes()
        log('samples',utc=now,host=host,workers=rows,active_fits=sum(bool(r[5]) for r in rows.values()),
            guest_mhz=re.findall(r'cpu MHz\s+: ([0-9.]+)',Path('/proc/cpuinfo').read_text()),
            khz=sensors('devices/system/cpu/cpu*/cpufreq/scaling_cur_freq'),
            milli_c=sensors('class/thermal/thermal_zone*/temp'))
        if now-last>=60 or not rows:
            journals('@'+str(max(0,int(last)-2)) if last else '2026-12-01')
            results()
            last=now
        if not rows and subprocess.call(['systemctl','--user','is-active','--quiet',unit]):break
        time.sleep(max(0,now+10-time.time()))
