"""One-seed sensitivity check, replan 51 controls every 0.1s and score realized 51/100-step returns."""
from fit import *
import runpy
Replay=runpy.run_path(str(CACHE/'bench-replan.py'))['Replay']
idx=J[va];seed=seeds[0]
def train(labels):
    return ExtraTreesRegressor(n_estimators=88,max_features=.8,min_samples_leaf=3,n_jobs=3,random_state=seed).fit(F[tr],centred(labels)[tr])
early=train(E[:,::9])
full=train(G)
late=train(G+L)
def near(x):
    near=early.predict(x).argmax(1)
    act=np.where((np.arange(27)//9)[None,:]==near[:,None],full.predict(x),-np.inf).argmax(1)
    return library[act]
actors={'Near_then_full':near,'Full':lambda x:library[full.predict(x).argmax(1)],
        'Late2x':lambda x:library[late.predict(x).argmax(1)],
        'Direct_near':raw_policy(F,library[early_best],tr,va,seed,True),
        'Direct_full':raw_policy(F,library[best],tr,va,seed,True)}
p=np.load(DERIVED/'predictions.npz')
# Verify all 51 initial actions per start across both procedures.
for k,v in actors.items():
    expected=p['pedal_'+k][0] if 'pedal_'+k in p else library[p['arm_'+k][0]]
    assert np.max(abs(v(F[va])-expected))<2e-6
with Replay(policies=len(actors)) as env:
    assert np.array_equal(C[va],env.clipIndex)
    assert np.array_equal(env.x[0],X[va])
    rewards=[]
    for i in range(100):
        proposals=np.stack([fn(features(x,env.clipIndex)) for x,fn in zip(env.x,actors.values())])
        assert proposals.shape==(5,len(idx),51)
        rewards.append(env.step(proposals[:,:,:1])[:,:,0])
        if (i+1)%25==0:print('tick',i+1,flush=True)
r=np.stack(rewards,axis=-1)
g=np.cumsum(r*.99**(np.arange(100)/2),axis=2)
rows=[]
for subset,m in get_masks(idx).items():
    for j,k in enumerate(actors):
        base=3 if k.startswith('Direct') else 0
        diff=g[j,m]-g[base,m]
        for i in range(100):
            rows.append(dict(subset=subset,seed=seed,n=m.sum(),method=k,tick=i+1,return_to_tick=g[j,m,i].mean(),
                        reward=r[j,m,i].mean(),gain=diff[:,i].mean(),clip_gain=clipav(diff[:,i],C[va][m]).mean()))
t=pd.DataFrame(rows)
t.to_csv(HERE/'rolling.csv',index=False)
print(t[(t.subset.isin(['all','conflict']))&(t.tick.isin([51,100]))].round(4).to_string(index=False))
