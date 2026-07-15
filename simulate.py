"""Small Jones circuit. One file per simulation for restartability."""
import json, time, os, resource
from pathlib import Path
import numpy as np
import hnn_core as h

def simulate(a,b,mu,dist,seed,double=0):
    start=time.perf_counter()
    n=h.jones_2009_model(mesh_shape=(3,3))
    rows=[]
    for c in n.connectivity:
        key=(c['src_type'],c['target_type'],c['receptor'])
        if key==('L5_basket','L5_pyramidal','gabaa'):
            c['nc_dict']['A_weight']*=b
        rows.append((*key,c['nc_dict']['A_weight'],c['nc_dict']['A_delay']))
    assert sum(r[:3]==('L5_basket','L5_pyramidal','gabaa') for r in rows)==1
    cells=['L2_basket','L2_pyramidal','L5_pyramidal','L5_basket']
    def weights(v):
        return dict(zip(cells,v))
    for i in range(1+int(double)):
        n.add_evoked_drive('prox'+str(i),mu=mu+i*8,sigma=2.47,numspikes=1,
            location='proximal',weights_ampa=weights(a*np.array([.08831,.01525,.00865,.19934])),
            synaptic_delays=weights([.1,.1,1.,1.]),event_seed=int(seed)+i*1000)
    n.add_evoked_drive('dist',mu=dist,sigma=3.85,numspikes=1,location='distal',
        weights_ampa=weights([.006562,.000007,.1423]),
        weights_nmda=weights([.019482,.004317,.080074]),event_seed=int(seed)+500)
    d=h.simulate_dipole(n,tstop=80.,dt=.025,n_trials=1,verbose=False)[0]
    y=np.stack([d.data[k] for k in ('L2','L5')])
    assert np.isfinite(y).all() and np.allclose(d.data['agg'],y.sum(0),atol=1e-12,rtol=1e-10)
    return dict(y=y[:,::10],seconds=time.perf_counter()-start,
                spikes=n.cell_response.spike_times[0],rows=json.dumps(rows),
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    for i,(a,b) in enumerate([(1,1),(.6,1),(1,.6),(1,1)]):
        r=simulate(a,b,26,52,42)
        np.savez(f'data/pilot{i}',**r)
        if i==0: ref=r['y']
        print(r['seconds'],r['rss'],len(r['spikes']),r['y'].ptp() if hasattr(ref,'ptp') else np.ptp(ref),np.linalg.norm(ref-r['y'])/np.linalg.norm(ref))
