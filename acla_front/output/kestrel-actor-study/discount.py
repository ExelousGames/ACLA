"""Two closer alternatives to the checkpoint's time discount."""
from train import learn
from evaluate import generate,score,seeds,idx,TMP,np
for seed in seeds:
    names=['moderate','equal']
    for key in names:learn(key,seed)
    plans=generate(names,seed,idx,1.)
    traces=score(plans,idx,1.)
    np.savez(TMP/f'discount-{seed}.npz',**traces,ids=idx)
