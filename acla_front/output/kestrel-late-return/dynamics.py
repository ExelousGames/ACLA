"""Train small 51-output networks by backpropagating an approximate motion loss.
All reported rewards are from the project's unchanged TypeScript reward, never the training surrogate.
"""
from fit import *
import runpy
Replay=runpy.run_path(str(CACHE/'bench-replan.py'))['Replay']
assert set(ref['profile'][C])=={0}
tensor=lambda x:torch.tensor(x,dtype=torch.float32)
n=ref['knot_count'][0]
xp=tensor(ref['knot_phase'][0,:n]);yp=tensor(ref['knot_target'][0,:n])
length=float(ref['length'][C[0]])
def ref_speed(dist):
    x=torch.remainder(dist/length,1.)
    j=torch.searchsorted(xp,x).clamp(1,len(xp)-1)
    return yp[j-1]+(yp[j]-yp[j-1])*(x-xp[j-1])/(xp[j]-xp[j-1])
b,c,g=acc
def dv(u):return .36*(c+torch.relu(u)*(g-c)-torch.relu(-u)*(c-b))
# The common lead is unscored. Afterward a plan acts for 51 ticks.
xs=tensor(X[tr]);speed=xs[:,3:4]*360
v0=(speed+.36*(c+xs[:,54:55]*(g-c)+xs[:,55:56]*(b-c))).clamp(min=0)
s0=tensor(phase[tr,None])*length+(speed+v0)/72
origin_u=torch.where(xs[:,55:56]>0,-xs[:,55:56],xs[:,54:55])
def loss(u,i,w):
    # Cumulative velocity with a floor at zero. Integrate traveled distance by trapezoidal rule.
    raw=torch.cat([v0[i],v0[i]+dv(u).cumsum(1)],1)
    v=raw-torch.cummin(raw,dim=1).values.clamp(max=0)
    ds=(v[:,1:]+v[:,:-1])/72.
    s=s0[i]+torch.cat([torch.zeros_like(s0[i]),ds.cumsum(1)],1)
    error=v-ref_speed(s)
    # Smooth the absolute gap. Penalize rapid control changes continuously in the training approximation.
    gap=torch.sqrt(error.square()+1.)
    du=u-torch.cat([origin_u[i],u[:,:-1]],1)
    progress=25.*ds/length*ds/(ds+.001*length)
    cost=.0025*(gap[:,1:]+gap[:,:-1])+.006*du.square()-progress
    return (w*cost).sum(1).mean()
# F also contains current controls and fixed reference preview. Normalization uses training rows only.
mu=F[tr].mean(0);std=np.maximum(F[tr].std(0),1e-6)
def neurons(f):return tensor(np.clip((f-mu)/std,-8,8))
xtrain=neurons(F[tr])
def train(seed,factor):
    torch.manual_seed(seed)
    nn=torch.nn
    net=nn.Sequential(nn.Linear(F.shape[1],96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,51),nn.Tanh())
    weights=tensor(factor/np.mean(factor))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.003)
    for epoch in range(36):
        if epoch==27:optimizer.param_groups[0]['lr']=.0008
        for i in torch.randperm(len(xtrain)).split(256):
            objective=loss(net(xtrain[i]),i,weights)
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            optimizer.step()
    return net.eval()
factors={'early':.93**np.arange(51),'full':gamma,'late2x':gamma*(1+(np.arange(51)>=31).astype(float))}
def main():
    idx=J[va];rows=[];steps=[];nets=[]
    for seed in seeds:
        for k,w in factors.items():
            net=train(seed,w)
            nets.append((seed,k,net))
            print('trained',seed,k,flush=True)
    @torch.no_grad()
    def proposals(x):
        return np.stack([net(neurons(features(state.astype(float),C[va]))).numpy() for (_,_,net),state in zip(nets,x)])
    plans=proposals(np.broadcast_to(X[va],(len(nets),len(idx),366)))
    fixed=rollout(idx,[],plans.transpose(1,0,2)).transpose(1,0,2)
    with Replay(policies=len(nets)) as env:
        assert np.array_equal(C[va],env.clipIndex) and np.array_equal(X[va],env.x[0])
        r=[]
        for i in range(100):
            pred=proposals(env.x)
            if i==0:assert np.allclose(pred,plans)
            r.append(env.step(pred[:,:,:1])[:,:,0])
            if i%25==24:print('replay',i+1,flush=True)
        rolling=np.stack(r,axis=2)
    for mode,arr in [('fixed',fixed),('rolling',rolling)]:
        L=arr.shape[2]
        returns=(arr*.99**(np.arange(L)/2)).cumsum(2)
        for sub,mask in get_masks(idx).items():
            for j,(seed,key,_) in enumerate(nets):
                vals=returns[j,mask]
                early=returns[(j//3)*3,mask]
                for tick in [10,51]+([100] if mode=='rolling' else []):
                    z=vals[:,tick-1]
                    gain=z-early[:,tick-1]
                    rows.append(dict(mode=mode,subset=sub,n=mask.sum(),clips=len(np.unique(C[va][mask])),seed=seed,method=key,ticks=tick,
                        total=z.mean(),gain=gain.mean(),clip_gain=clipav(gain,C[va][mask]).mean(),
                        first10=vals[:,9].mean(),final20=(z-vals[:,tick-21]).mean() if tick>20 else np.nan))
                for t in range(L):
                    steps.append(dict(mode=mode,subset=sub,method=key,seed=seed,tick=t+1,raw=arr[j,mask,t].mean(),
                            total=vals[:,t].mean(),gain=(vals[:,t]-early[:,t]).mean()))
    table=pd.DataFrame(rows)
    table.to_csv(HERE/'dynamics.csv',index=False)
    pd.DataFrame(steps).to_csv(HERE/'dynamics-steps.csv',index=False)
    np.savez_compressed(DERIVED/'dynamics-paths.npz',pedals=plans,fixed=fixed,rolling=rolling)
    print(table[(table.subset.isin(['all','conflict']))&(table.ticks>=51)].groupby(['mode','subset','ticks','method'])[['total','gain','clip_gain','first10','final20']].mean().round(4).to_string())
if __name__=='__main__':main()
