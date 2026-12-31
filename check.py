from fit import *
import base64,csv
def audit():
    data=np.load(DATA,allow_pickle=False)
    x,y=data['test_images'],data['test_labels'].ravel()
    doc=SRC.read_text(encoding='utf8')
    assert base64.b64decode(doc.split("raw='")[1].split("'")[0])==x.tobytes()
    assert json.loads(doc.split(',Y=')[1].split(',raw=')[0])==y.tolist()
    hashes=[set(hashlib.sha256(v.tobytes()).digest() for v in data[group+'_images']) for group in ('train','val','test')]
    print('Unique volumes:',list(map(len,hashes)),'pairwise duplicates:',[len(hashes[i]&hashes[j]) for i in range(3) for j in range(i)])
    models=json.loads(pathlib.Path('frozen.json').read_text())
    existing=json.loads(doc.split('),M=')[1].split(',Y=')[0])
    models.update({k:existing[k] for k in ('original','single','volume')})
    def legacy(x):
        r=np.minimum(5,np.sqrt(((np.indices((28,28))-13.5)**2).sum(0))//2)
        f=[]
        for i in range(6):
            a=x[...,r==i].astype(float)
            f.extend([a.mean(-1),a.std(-1),(a>=120).mean(-1),(a>=170).mean(-1)])
        return np.stack(f,-1)
    out={'case':list(range(1,311)),'label':y}
    ac=legacy(x[:,4:25:2])
    for k,m in models.items():
        if k in ('stack','plane'): v=features(x,k=='stack')
        elif k=='volume': v=np.c_[ac.mean(1),ac.std(1)]
        else: v=legacy(x[:,14])
        s=score(m,v)
        pred=s>=m['cut']
        tn,fp,fn,tp=np.bincount(y*2+pred,minlength=4)
        print(k,m['cut'],tn,fp,fn,tp,'acc prec rec bal',*((100*b).round(2) for b in [(tn+tp)/310,tp/(tp+fp),tp/(tp+fn),(tp/(tp+fn)+tn/(tn+fp))/2]))
        out[k]=s
    with open('predictions.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(out.keys());w.writerows(zip(*out.values()))
if __name__=='__main__':audit()
