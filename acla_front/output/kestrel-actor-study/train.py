"""Paired seeds, identical batches and initialization within each comparison."""
from study import *
import time,sys
clock=time.perf_counter()
indices=torch.where(torch.tensor(fit))[0]
def learn(method,seed):
    torch.manual_seed(seed)
    kind='head' if method.startswith('head') else ('blind' if method=='blind' else 'preview')
    actor=net(kind)
    z=features(kind)
    joint=method.startswith('joint')
    # Match the total number of optimizer updates for fixed and joint training.
    # First 900 use only the issued 51-step plan. Final 300 can include replanning.
    factor=.80**np.arange(51) if method.endswith('early') else gamma
    if method=='moderate':factor=.93**np.arange(51)
    if method=='equal':factor=np.ones(51)
    if method=='double':factor=factor*(1.+(np.arange(51)>=31))
    w=tensor(factor/factor.mean())
    rate=.002 if kind=='head' else .003
    opt=torch.optim.AdamW(actor.parameters(),lr=rate)
    draws=indices[torch.randint(len(indices),(1200,192))]
    stats=[]
    for k,i in enumerate(draws):
        if k in (700,900,1110):
            opt.param_groups[0]['lr']*=.5
        u=actor(z[i])
        objective=cost(u,i,w)
        if joint and k>=900:
            actions=rolling(actor,u,i)
            objective=.5*(objective+cost(actions,i,w))
        opt.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(actor.parameters(),3.,error_if_nonfinite=True)
        opt.step()
        if k in (0,699,899,1199):stats.append(round(objective.item(),4))
    torch.save(actor.state_dict(),TMP/f'{method}-{seed}.pt')
    print(method,seed,'train diagnostics',stats,'elapsed',round(time.perf_counter()-clock,2),flush=True)
if __name__=='__main__':
    print('fit',len(indices),'calibration',cal,flush=True)
    for seed in seeds:
        for name in (sys.argv[1:] or methods):
            assert name in methods+['moderate','equal']
            learn(name,seed)
