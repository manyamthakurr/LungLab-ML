"""Offline training. Only train and validation arrays are accessed here."""
import numpy as np, json, pathlib, hashlib
ROOT=pathlib.Path(__file__).resolve().parent
DATA=ROOT/'nodulemnist3d.npz'
SRC=ROOT/'index.html'
def features(x,full):
    if not full:x=x[:,14]
    grid=np.indices(x.shape[1:])-13.5
    radius=np.sqrt((grid**2).sum(axis=0))
    sectors=sum((g>0).astype(int)*2**j for j,g in enumerate(grid))
    values=[]
    for i in range(7):
        mask=(radius>=2*i)&((radius<2*i+2) if i<6 else True)
        a=x[:,mask].astype(float)
        parts=np.stack([a[:,sectors[mask]==j].mean(1) for j in range(8 if full else 4)],1)
        values.extend([a.mean(1),a.std(1),*( (a>=t).mean(1) for t in (80,120,170,210)),parts.min(1),parts.max(1),parts.std(1)])
    return np.array(values).T
def score(m,F):
    z=(F-m['mu'])/m['sd']@m['w'][:-1]+m['w'][-1]
    return 1/(1+np.exp(-z))
def train(full):
    data=np.load(DATA,allow_pickle=False)
    f=features(data['train_images'],full)
    v=features(data['val_images'],full)
    y=data['train_labels'].ravel().astype(float)
    target=data['val_labels'].ravel()
    best=(-1,)
    for dim in (6,9):
        cols=np.arange(63)%9<dim
        mu,sd=f.mean(0),f.std(0).clip(1e-6)
        X=np.c_[((f-mu)/sd)[:,cols],np.ones(len(y))]
        for lam in (1,10,50,200):
            R=np.diag([lam]*(X.shape[1]-1)+[0])
            w=np.zeros(X.shape[1])
            for it in range(50):
                p=1/(1+np.exp(-X@w))
                d=np.linalg.solve((X.T*(p*(1-p)))@X+R,X.T@(p-y)+R@w)
                w-=d
                if np.max(abs(d))<1e-9:break
            coef=np.zeros(64);coef[np.r_[cols,True]]=w
            m={'mu':mu.tolist(),'sd':sd.tolist(),'w':coef.tolist(),'lam':lam,'dim':dim}
            s=score(m,v)
            for t in range(10,61,2):
                hits=s>=t/100
                recall=hits[target==1].mean()
                spec=1-hits[target==0].mean()
                quality=((recall+spec)/2,min(recall,spec),lam,-dim,-abs(t-25))
                if quality>best:
                    best=quality;chosen={**m,'cut':t/100,'val':float(best[0])}
    print('3D' if full else '2D', {k:v for k,v in chosen.items() if k not in ('mu','sd','w')})
    return chosen
if __name__=='__main__':
    assert hashlib.sha256(DATA.read_bytes()).hexdigest()=='5dc6f82bdb2b91f300263522aab82f7c034d0b264692f6d5f4c70179ad27f76b'
    pathlib.Path('frozen.json').write_text(json.dumps(dict(stack=train(True),plane=train(False))))
