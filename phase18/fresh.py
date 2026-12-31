from preprocessing_validation import *
def inspect(r):
 i=r['cell'];path=C/'fresh'/f'{i}.nwb';key=path.with_suffix('.json')
 if not key.exists():return dict(**r,eligible=False,error='download missing',order=[])
 assert all(r[k]==v for k,v in json.loads(key.read_text()).items() if k in r)
 info=json.loads(key.read_text())
 with h5py.File(path) as f:
    seq=[]
    info['version']=field(f,'nwb_version')
    for k,u in f['stimulus/presentation'].items():
        if field(u,'aibs_stimulus_name')!='Long Square':continue
        try:_,_,a,*_=window(u,f['acquisition/timeseries/'+k],'Long Square',False)
        except ValueError:continue
        if 20<=a<=1400:seq.append(k)
 info.update(order=sorted(seq,key=lambda k:hashlib.sha256(f'{i}:{k}'.encode()).digest()),eligible=len(seq)>=7)
 return info
rows=[];manifest=[];qc=[]
for r in json.load(open(P/'panel.json')):
 guard()
 dest=C/f"info{r['cell']}.json"
 if dest.exists():s=json.loads(dest.read_text())
 else:
    s=inspect(r)
    if 'error' not in s:
        raw('fresh',s)
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(s));tmp.replace(dest)
 manifest.append(s)
 if 'error' in s:continue
 records=raw('fresh',s);rows+=records
 q=dict(cell=r['cell'],donor=r['donor'],n=len(records),included=sum(x['eligible'] for x in records),flagged=sum(bool(x['flags']) for x in records))
 for k in ['rest','variance','amplitude_pA','response','native_count','missing']:
    v=[x[k] for x in records if k in x];q[k]=np.mean(v) if v else np.nan
 qc.append(q)
for k in ['cell','donor']:
 ids={r[k] for r in manifest};assert len(ids)==100 and not ids&{r[k] for _,r in panel()}
for name,g in [('sweep_quality',rows),('excluded_recordings',[x for x in rows if x['excluded']]),('qc',qc)]:write(P/f'fresh_{name}.csv',g)
f=P/'fresh_sources.json'
if f.exists():assert json.loads(f.read_text())==manifest
else:f.write_text(json.dumps(manifest,indent=2))
print('eligible',sum(s['eligible'] for s in manifest),'missing',sum('error' in s for s in manifest))
