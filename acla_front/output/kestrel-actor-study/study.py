"""Data, continuous 51-output policies and differentiable training environment."""
from pathlib import Path
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='2'
import json,hashlib
import numpy as np
import torch
from torch import nn
torch.set_num_threads(2)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
TMP=ROOT/'.tmp/kestrel-actor-study'
TMP.mkdir(exist_ok=True)
CACHE=ROOT/'.tmp/iql-delay-1217'
folder=Path('F:/self driving model training')
file=folder/'kestrel-self-driving-model-v0.4.4.0-IQL.json'
raw=file.read_bytes()
sha=hashlib.sha256(raw).hexdigest()
doc=json.loads(raw)
del raw
conf=doc['configuration']
assert doc['algorithm']=='iql' and np.allclose(conf['actions']['planTimesSeconds'],np.arange(51)/10)
assert conf['learning']['discount']==.99 and conf['learning']['discountIntervalSeconds']==.2
gamma=.99**(np.arange(51)*.5)
components=[json.loads(line) for line in (CACHE/'components.ndjson').read_text().splitlines()]
on={(c['clipIndex'],r[0]) for c in components for r in c['rows'] if r[5]}
obs=[]
for name in ['prepared','seq-roll']:
    with np.load(CACHE/(name+'.npz')) as a:
        manifest=json.loads(str(a['manifest']))
        assert sha==str(a['sha'])==manifest['sha256']
        assert manifest['generation']==(folder/'prepared-driving-samples/samples.current').read_text().strip()
        selected=a['partition']=='train' if name=='prepared' else a['scheduled']
        x=a['x']
        ok=selected & (x[:,3]*360>=10) & (x[:,57]>0) & (x[:,1]>0)
        ok &= np.array([(k,j) in on for k,j in zip(a['clipIndex'],a['row'])])
        obs.append({k:a[k][ok] for k in ['row','time','map','partition','x','h','clipIndex','source','telemetry']})
d={k:np.concatenate([a[k] for a in obs]) for k in obs[0]}
assert set(d['map'])=={'monza'}
X=d['x'].astype(float)
H=d['h']
C=d['clipIndex']
valid=d['partition']=='validation'
# Withhold two more recording IDs, ordered by their stable source hashes, *before* calibration.
additional=np.isin(d['source'],np.unique(d['source'][~valid])[:2])
fit=~(valid|additional)
test=~fit
idx=np.where(test)[0]
assert (fit.sum(),additional.sum(),valid.sum())==(5371,4907,3645)
for k in ('source','telemetry','clipIndex'):
    assert set(d[k][fit]).isdisjoint(d[k][test])
    assert set(d[k][additional]).isdisjoint(d[k][valid])
# Calibration medians from training clips only. Brake, coast and throttle in m/s².
used=set(C[fit])
a,b,acc=np.array([(r[14],q[14],(q[10]-r[10])/(q[1]-r[1])/3.6)
    for c in components if c['clipIndex'] in used for r,q in zip(c['rows'],c['rows'][1:])
    if r[5] and q[5] and q[10]>40 and q[17]>0 and abs(q[15])<.3]).T
cal=[float(np.median(acc[(a>=lo)&(a<=hi)&(b>=lo)&(b<=hi)])) for lo,hi in [(-1,-.7),(0,0),(.85,1)]]
brake,coast,gas=cal
del components,on,obs
# Cyclic lap phase is the only localization information. Never read car XYZ.
ref=np.load(CACHE/'choice-profiles.npz')
assert set(ref['profile'][C])=={0}
L=float(ref['length'][C[0]])
n=int(ref['knot_count'][0])
px=ref['knot_phase'][0,:n]*L
py=ref['knot_target'][0,:n]
s0=(np.arctan2(X[:,52],X[:,53])/(2*np.pi)%1.)*L
v0=X[:,3]*360
p0=np.where(X[:,55]>0,-X[:,55],X[:,54])
assert abs(np.interp(s0[s0>0],px,py)-X[s0>0,-1]*360).max()<.01
# Score after the common, unscored 100 ms lead.
v1=np.maximum(0,v0+.36*(coast+(gas-coast)*X[:,54]+(brake-coast)*X[:,55]))
s1=s0+(v1+v0)/72
def tensor(a):return torch.as_tensor(a,dtype=torch.float32)
knots=tensor(px)
targets=tensor(py)
def reference(dist):
    z=dist.remainder(L)
    j=torch.searchsorted(knots,z).clamp(1,n-1)
    return targets[j-1]+(targets[j]-targets[j-1])*(z-knots[j-1])/(knots[j]-knots[j-1])
def dv(u):
    return .36*(coast+(gas-coast)*u.relu()-(coast-brake)*(-u).relu())
def grid(v,s,u,blind=False):
    # Static reference queried every 250 ms at constant current speed. No future logged values.
    preview=reference(s+v*offset)
    gaps=(v-preview)/35
    if blind:gaps=gaps[:,:1].expand_as(gaps)
    return torch.cat([v/120-1,u,gaps],dim=1)
offset=torch.arange(21)/14.4
V,S,P,V1,S1=[tensor(x[:,None]) for x in (v0,s0,p0,v1,s1)]
Z=grid(V,S,P)
Z_blind=grid(V,S,P,True)
hidden=tensor(H)
weights=tensor(np.array(doc['model']['outputWeights'][:-1])[::8])
assert weights.shape==(51,129)
def net(kind):
    if kind=='head':
        model=nn.Sequential(nn.Linear(128,51),nn.Tanh())
        with torch.no_grad():
            model[0].weight.copy_(weights[:,:-1])
            model[0].bias.copy_(weights[:,-1])
        return model
    return nn.Sequential(nn.Linear(Z.shape[1],64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,51),nn.Tanh())
def features(kind):
    return {'head':hidden,'blind':Z_blind}.get(kind,Z)
def path(u,i):
    raw=torch.cat([V1[i],V1[i]+dv(u).cumsum(1)],1)
    v=raw-torch.cummin(raw,1).values.clamp(max=0)
    ds=(v[:,1:]+v[:,:-1])/72
    s=torch.cat([S1[i],S1[i]+ds.cumsum(1)],1)
    return v,s
def cost(u,i,w):
    v,s=path(u,i)
    ds=(v[:,1:]+v[:,:-1])/72
    # Smoothed absolute speed error, progress, continuous proxy for pedal changes.
    # All actual evaluation uses the project reward implementation.
    gap=((v-reference(s)).square()+.25).sqrt()
    du=u-torch.cat([P[i],u[:,:-1]],1)
    r=conf['reward']
    timing=.05*r['timingWeight']/r['speedTolerance']*(gap[:,1:]+gap[:,:-1])
    progress=.25*r['progressWeight']*ds/L*ds/(ds+.001*L)
    return ((timing-progress+.006*du.square())*w).sum(1).mean()
def rolling(model,plan,i,blind=False,scale=1.):
    """Apply commands, recompute new 51-output plans, preserve gradients through 51 transitions."""
    v=V[i]+scale*(V1[i]-V[i])
    s=S[i]+(v+V[i])/72
    u=plan[:,:1]
    cmds=[u]
    for t in range(50):
        after=(v+scale*dv(u)).clamp(min=0)
        s=s+(v+after)/72
        v=after
        u=model(grid(v,s,u,blind))[:,:1]
        cmds.append(u)
    return torch.cat(cmds,1)
seeds=[71,139,311]
methods=['head_early','head_full','early','full','double','blind','joint_early','joint_full']
if __name__=='__main__':
    print(sha,cal)
    print('split',fit.sum(),additional.sum(),valid.sum(),L)
    print('saved pedal range',net('head')(hidden).amin().item(),net('head')(hidden).amax().item())
