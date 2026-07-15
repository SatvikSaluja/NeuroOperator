from generate import *

if __name__=='__main__':
    rows=[('off'+str(j),i,.65+.7*a,.65+.7*b,26.,d,99999,0)
          for j,d in enumerate([52.,32.])
          for i,(a,b) in enumerate(qmc.LatinHypercube(2,seed=305).random(32))]
    Path('data/off.json').write_text(json.dumps(rows,indent=1))
    with mp.get_context('spawn').Pool(3) as pool:
        print(sum(pool.map(run,rows)))
