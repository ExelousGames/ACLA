"""Diagnostic only. Swap generated continuations to isolate the effect of steps 11–51."""
from evaluate import *
import pandas as pd

rows=[]
for seed in seeds:
    cases={}
    unchanged={}
    for name,base,file in [('residual_full','residual_early',f'extra-{seed}'),
                            ('full','early',f'traces-{seed}-100')]:
        z=np.load(TMP/(file+'.npz'))
        f,e=z['fixed_'+name],z['fixed_'+base]
        for label,first,last in [('early_full',e,f),('full_early',f,e)]:
            # Same starting controls, observed first ten rewards must match exactly.
            cases[name+'/'+label]=np.concatenate([first[:,:10,0],last[:,10:,0]],axis=1)
            unchanged[name+'/'+label]=first
    variants=score(cases,idx,1.)
    for key,new in variants.items():
        old=unchanged[key]
        assert np.array_equal(old[:,:10],new[:,:10])
        name,swap=key.split('/')
        control='early' if swap.startswith('early') else 'full'
        first,second=(new,old) if control=='early' else (old,new)
        net=first[:,:,1]-second[:,:,1]
        pen=first[:,:,2]-second[:,:,2]
        for grp,sub in [('validation',valid[idx]),('other_two',additional[idx])]:
            late=net[sub,41:].sum(1)
            total=net[sub]@gamma
            rows.append(dict(actor=name,group=grp,seed=seed,common_prefix=control,n=sub.sum(),
                             first_10_delta=net[sub,:10].sum(1).mean(),last_10_delta=late.mean(),
                             last_10_penalty_delta=pen[sub,41:].sum(1).mean(),full_delta=total.mean(),
                             better_final_and_last=((late>.01)&(total>.01)).mean(),
                             worse_final_and_last=((late<-.01)&(total<-.01)).mean()))
df=pd.DataFrame(rows)
df.to_csv(HERE/'continuations.csv',index=False)
print(df.drop(columns='seed').groupby(['actor','group','common_prefix']).mean().round(5).to_string())
