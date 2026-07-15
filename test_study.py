import unittest
from inverse import *

class Study(unittest.TestCase):
    def test_split(self):
        d=load()
        self.assertTrue(np.array_equal(d['id'][0][:,:4],d['seed'][0][:,:4]))
        self.assertFalse(np.array_equal(d['id'][1],d['seed'][1]))
        keys=set()
        for k in ['train','val','cal','id','double','timing','extra']:
            for row in d[k][0]:
                self.assertNotIn(tuple(row[:4]),keys)
                keys.add(tuple(row[:4]))
        self.assertEqual(len(keys),488)
        # HNN adds a local gid. Reserve 128 offsets for each drive.
        offsets=set()
        for manifest in ["manifest","repeats"]:
            for k,i,a,b,p,t,s,r in json.loads(Path("data/"+manifest+".json").read_text()):
                if k.startswith(("grid","fixed")): continue
                for drive in ([0,500,1000] if r else [0,500]):
                    ids=set(range(s+drive,s+drive+128))
                    self.assertFalse(ids & offsets)
                    offsets.update(ids)

    def test_files(self):
        count=0
        for manifest in ['manifest','off','fixed','repeats','replay']:
            for k,i,*param in json.loads(Path('data/'+manifest+'.json').read_text()):
                with np.load(f'data/{k}_{i}.npz') as f:
                    np.testing.assert_allclose(f['params'],param,rtol=0,atol=0)
                    self.assertEqual(f['y'].shape,(2,321))
                    self.assertTrue(np.isfinite(f['y']).all())
                    self.assertAlmostEqual(json.loads(str(f['rows']))[6][3],.025*param[1])
                    count+=1
        self.assertEqual(count,1440)
        np.testing.assert_array_equal(np.load('data/pilot0.npz')['y'],np.load('data/pilot3.npz')['y'])

    def test_posterior(self):
        p=posterior(np.eye(3),np.eye(3),1e-5)
        np.testing.assert_allclose(p,np.eye(3))
        q=posterior(np.eye(3),np.zeros((4,3)),1e-4)
        np.testing.assert_allclose(q,.25)
        self.assertEqual(threshold([1,2,3,4],.8),4)
        self.assertTrue(np.isinf(threshold([1,2,3,4],.9)))

    def test_checkpoint(self):
        p=np.load('data/id_0.npz')['params']
        x=features([p])
        np.testing.assert_allclose(sensors(x),sensors(features([p],160)))
        model,s,_=restore('fno',11)
        with torch.no_grad():
            np.testing.assert_allclose((model(x)*s)[0],np.load(O/'pred.npz')['fno_id'][0,0],atol=1e-8)
            self.assertEqual(model(features([p],160)).shape,(1,2,160))

    def test_gradient(self):
        model=Model('fno')
        x=features([[1.,1.,26.,52.,42.,0.]]).requires_grad_()
        model(x).square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad[:,3:].abs().sum(),0)

if __name__=='__main__':
    unittest.main()
