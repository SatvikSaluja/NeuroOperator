from train import *
@torch.inference_mode()
def bench():
    p=load()['id'][0]
    for name in ['fno','half','mlp','fixedfno']:
        ensemble=[restore(name,s) for s in seeds]
        for n in (1,32):
            elapsed=[]
            for _ in range(105):
                t=time.perf_counter()
                x=features(p[:n])
                q=sum(m(x)*scale for m,scale,_ in ensemble).mean(1)*2/3
                y=q.numpy()
                elapsed.append(time.perf_counter()-t)
            print(name,n,'us per case',np.median(elapsed[5:])*1e6/n,'training s',sum(info['train_s'] for _,_,info in ensemble))
if __name__=='__main__':
    bench()
