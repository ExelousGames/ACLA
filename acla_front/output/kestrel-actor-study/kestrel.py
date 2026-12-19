"""Additional controlled experiments with Kestrel's frozen CNN/GRU and original pedal head."""
from evaluate import *
from torch.nn import functional as F
import pandas as pd

prep=np.load(CACHE/'prepared.npz')
lookup={(c,r):j for j,(c,r) in enumerate(zip(prep['clipIndex'],prep['row']))}
complete=prep['measured'].all(1)
train_ids=np.where(fit)[0]
pos=np.array([lookup[c,r] for c,r in zip(C[fit],d['row'][fit])])
assert np.allclose(prep['h'][pos],H[fit])
use=complete[pos]
pos=pos[use]
train_ids=train_ids[use]
logged=tensor(prep['values'][pos,:,0])
observed=tensor(prep['reward'][pos])
assert torch.isfinite(observed).all()
# A bounded, rank-based return weight within each training recording.
rank=torch.zeros_like(observed)
for key in np.unique(d['source'][train_ids]):
    mask=d['source'][train_ids]==key
    rank[mask]=observed[mask].argsort().argsort().float()/max(1,int(mask.sum())-1)
multipliers=(4*(rank-.5)).exp()
multipliers/=multipliers.mean()
val=np.where(complete&(prep['partition']=='validation'))[0]
assert len(val)==1051
y=prep['values'][val,:,0]
x=prep['x'][val].astype(float)
u=tensor(np.where(x[:,55]>0,-x[:,55],x[:,54])[:,None])
phase=np.arctan2(x[:,52],x[:,53])/(2*np.pi)%1
vz=grid(tensor(x[:,3:4]*360),tensor(phase[:,None]*L),u)
vh=tensor(prep['h'][val])

class Residual(nn.Module):
    """Learn a correction to all 51 original pedal logits from the hidden state and speed preview."""
    def __init__(self):
        super().__init__()
        self.adapter=nn.Sequential(nn.Linear(128+Z.shape[1],64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,51))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
    def forward(self,h,z):
        return (F.linear(h,weights[:,:-1],weights[:,-1])+self.adapter(torch.cat([h,z],1))).tanh()

def learn(name,seed):
    torch.manual_seed(seed)
    if name in ['copy','weighted']:
        model=net('head')
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        for k in range(400):
            j=torch.randint(len(train_ids),(192,))
            per=(model(hidden[train_ids[j]])-logged[j]).square().mean(1)
            obj=(per*multipliers[j]).mean() if name=='weighted' else per.mean()
            opt.zero_grad(set_to_none=True)
            obj.backward()
            opt.step()
        return model.eval()
    model=Residual()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    draws=torch.where(torch.tensor(fit))[0][torch.randint(fit.sum(),(1200,192))]
    factor=.80**np.arange(51) if name=='residual_early' else gamma
    w=tensor(factor/factor.mean())
    for k,i in enumerate(draws):
        if k in (700,900,1110):opt.param_groups[0]['lr']*=.5
        loss=cost(model(hidden[i],Z[i]),i,w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
        opt.step()
    return model.eval()

if __name__=='__main__':
    print('Complete logged training rows',len(train_ids),flush=True)
    stats=[]
    for seed in seeds:
        actors={name:learn(name,seed) for name in ['copy','weighted','residual_early','residual_full']}
        policies={}
        for name,actor in actors.items():
            torch.save(actor.state_dict(),TMP/f'{name}-{seed}.pt')
            with torch.no_grad():
                policies['fixed_'+name]=(actor(hidden[idx],Z[idx]) if name.startswith('residual') else actor(hidden[idx])).numpy()
        # Shuffle within each source to assess dependence on the matching observation.
        perm=np.arange(len(idx))
        rng=np.random.default_rng(934)
        for key in np.unique(d['source'][idx]):
            pick=np.flatnonzero(d['source'][idx]==key)
            perm[pick]=rng.permutation(pick)
        policies['fixed_shuffled_residual']=policies['fixed_residual_full'][perm]
        with torch.no_grad():
            actors.update({name:initialize('head',name,seed) for name in ['saved','head_early','head_full']})
            for name in ['early','full','joint_early','joint_full','double','blind']:
                actors[name]=initialize('preview',name,seed)
            for name,actor in actors.items():
                if name.startswith('residual'):
                    out=actor(vh,vz)
                elif name in ('saved','head_full','head_early','copy','weighted'):
                    out=actor(vh)
                else:
                    actual=vz.clone()
                    if name=='blind':actual[:,3:]=vz[:,2:3]
                    out=actor(actual)
                delta=abs(out.numpy()-y)
                assert delta.shape==(1051,51)
                for t,mae in enumerate(delta.mean(0)):
                    stats.append(dict(seed=seed,method=name,step=t+1,mae=mae))
            results=score(policies,idx,1.)
            np.savez(TMP/f'extra-{seed}.npz',**results,ids=idx)
        pd.DataFrame(stats).to_csv(HERE/'agreement.csv',index=False)
    print(pd.DataFrame(stats).groupby('method').mae.mean().round(4))
