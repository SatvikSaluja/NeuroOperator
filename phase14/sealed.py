import sys,os,datetime,json,csv,hashlib,subprocess,fcntl
score_requested=sys.argv[1:]==["--score"]
sys.argv=sys.argv[:1]
sys.path[:0]=['phase11','phase12','phase9']
import human as h
from cell import Net
import stats12 as st
from stats12 import Path,np
sys.path.append(os.environ['SIM_SITE'])
import h5py
from windows9 import window
P=Path('phase14'); C=P/'cache'
st.P=P
lock=(C/'seal.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
subprocess.run(['sha256sum','--quiet','-c','phase14/locked.sha256'],check=True)
records=json.load(open('phase10/DANDI_DONORS.json'))['records']
test=[r for r in records if r['split']=='test']
assert len(test)==len({r['donor'] for r in test})==29
assert not {r['donor'] for r in test}&{r['donor'] for r in records if r['split']!='test'}
h.torch.set_grad_enabled(False)
models=[]
for d in range(5):
 for s in [11,29,67]:
    key=f'human-proxy-16-{d}-{s}'
    scale=float(next(csv.DictReader(open(h.C/(key+'.csv'))))['scale'])
    for arm,folder in [('pretrained',h.C),('scratch',Path('phase12/cache'))]:
        m=h.load('adapt',s,True) if arm=='pretrained' else Net('gru',24)
        j,w,_=h.torch.load(folder/(key+'.pt'),weights_only=False)
        assert j==300
        m.load_state_dict(w);m.eval()
        x,_,y,b=h.stack(list(h.val.values()),scale)
        v=h.forward(m,'adapt',(x,None,None,None))[0].numpy()*30-65+b
        np.testing.assert_allclose(v,np.load(folder/(key+'.npz'))['v'],atol=.00001)
        models.append((arm,d,s,scale,m))
print('Validation predictions verified for 30 locks',flush=True)
if not score_requested:sys.exit()
if (P/'human.csv').exists():raise SystemExit('already scored')
def log(r,action):
 with (P/'access.jsonl').open('a') as f:
    print(json.dumps(dict(asset=r['asset_id'],action=action,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())),file=f,flush=True)
    os.fsync(f.fileno())
def atomic(f,z):
 g=f.with_suffix('.part');g.write_text(json.dumps(z));g.replace(f)
def score(r):
 a=r['asset_id'];f=C/(a+'.nwb');out=C/(a+'.json')
 if out.exists():return json.loads(out.read_text())
 meta={k:r[k] for k in ['donor','asset_id','version','dandiset']}
 if not f.exists():
    log(r,'download')
    rc=subprocess.run(['curl','-fsSL','--retry','2','--max-time','120','--max-filesize','300000000',r['url'],'-o',str(f)+'.tmp']).returncode
    if rc or os.stat(str(f)+'.tmp').st_size!=r['size']:
        return dict(**meta,error=f'download {rc} or size',used=0)
    Path(str(f)+'.tmp').replace(f)
 log(r,'hash')
 meta['sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
 parsed=C/(a+'.npz')
 if not parsed.exists():
    log(r,'open')
    rows=[];errors=[]
    with h5py.File(f) as z:
        sub=z['general/subject/subject_id'][()]
        if isinstance(sub,bytes):sub=sub.decode()
        assert sub.replace('_','-')==r['donor'].removeprefix('sub-')
        acq={int(v.attrs['sweep_number']):v for v in z['acquisition'].values()}
        assert len(acq)==len(z['acquisition'])
        for k,u in z['stimulus/presentation'].items():
            try:
                j=int(u.attrs['sweep_number'])
                x,y,*_=window(u,acq[j],'Long Square',True)
                rows.append((x,y))
            except Exception as e:errors.append([k,str(e)[:160]])
    with parsed.with_suffix('.tmp').open('wb') as g:np.savez(g,rows=rows,errors=json.dumps(errors))
    parsed.with_suffix('.tmp').replace(parsed)
 z=np.load(parsed);rows=z['rows']
 meta.update(used=len(rows),errors=json.loads(str(z['errors'])),scores=[])
 if len(rows):
    X,Y=rows[:,0],rows[:,1]
    def add(arm,d,s,v):
        stat=st.stats(v,Y,np.zeros(len(Y)))[0]
        count=lambda u:((u[:,1:]>=0)&(u[:,:-1]<0)).sum(1)
        meta['scores'].append([arm,d,s,*stat,float(abs(count(v)-count(Y)).mean())])
    for arm,d,s,scale,m in models:
        x,_,_,b=h.stack([(X,Y)],scale)
        add(arm,d,s,h.forward(m,'adapt',(x,None,None,None))[0].numpy()*30-65+b)
    add('rest',0,0,np.broadcast_to(Y[:,:16].mean(1,keepdims=True),Y.shape))
    add('flat',0,0,np.full_like(Y,-65))
 atomic(out,meta)
 return meta
allrows=[score(r) for r in test]
atomic(P/'human_donors.json',allrows)
ok=[r for r in allrows if r['used']]
if len(ok)<6:raise SystemExit('infeasible')
models={}
for a in ['pretrained','scratch','rest','flat']:
 z=np.array([[s[3:] for s in r['scores'] if s[0]==a] for r in ok])
 models[a]=list(z[:,:,:5].transpose(1,0,2))
 np.save(C/(a+'-count.npy'),z[:,:,5].mean(1))
st.summarize('human',models,[('pretrained',a) for a in ['scratch','rest','flat']])
rows=[]
for a,z in models.items():
 v=st.estimates(z)
 c=np.load(C/(a+'-count.npy'))
 ix=np.random.default_rng(51).integers(len(c),size=(5000,len(c)))
 for k,w in zip(st.keys+['count_mae'],[*v.T,np.r_[c.mean(),c[ix].mean(1)]]):
    lo,hi=np.nanquantile(w[1:],[.025,.975])
    rows.append(dict(arm=a,metric=k,value=w[0],low=lo,high=hi,donors=len(ok),sweeps=sum(r['used'] for r in ok)))
st.save('human_ci.csv',rows)
