from generate import *

if __name__=='__main__':
    rows=[]
    for k,i,a,b,p,d,s,r in design():
        if k=='id':
            for j in range(6):
                rows.append(('rep'+str(j),i,a,b,p,d,90000000+j*1000000+4096*i,r))
        if k=='cal':
            rows.append(('fixedcal',i,a,b,p,d,99999,r))
    Path('data/repeats.json').write_text(json.dumps(rows,indent=1))
    with mp.get_context('spawn').Pool(6) as pool:
        print(sum(pool.map(run,rows)))
