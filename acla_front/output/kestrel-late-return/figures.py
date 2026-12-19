"""Static scientific figures derived from saved tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from pathlib import Path
here=Path(__file__).resolve().parent
read=lambda f:pd.read_csv(here/f)
ink='#152D41'; gray='#516578';muted='#8292a1';light='#DCE5EB';bg='#FFFFFF'
teal='#007D70';navy='#23548B';orange='#BC5327';purple='#7855A8';sky='#4C80AF'
plt.rcParams.update({'font.family':'Segoe UI','font.size':11,'text.color':ink,'axes.labelcolor':gray,
 'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.right':False,'axes.spines.left':False,
 'xtick.color':gray,'ytick.color':gray,'axes.titlelocation':'left','xtick.major.size':0,'ytick.major.size':0,
 'axes.axisbelow':True,'lines.solid_capstyle':'round','figure.facecolor':bg,'axes.facecolor':bg,'axes.unicode_minus':True})
def fig(h=6.7):
    return plt.figure(figsize=(13.6,h),dpi=150)
def text(f,x,y,words,size=11,c=ink,bold=False,**kw):
    return f.text(x,y,words,ha='left',va='center',fontsize=size,color=c,fontweight='bold' if bold else 'normal',**kw)
def line(f,x,x2,y,y2=None,c=light):
    f.add_artist(Line2D([x,x2],[y,y if y2 is None else y2],color=c,linewidth=1,transform=f.transFigure))
def title(f,kicker,head,sub):
    h=f.get_figheight()
    text(f,.044,1-.34/h,'KESTREL    /    IQL  0.4.4.0                                      '+kicker,10,teal,True)
    text(f,.043,1-.76/h,head,23,ink,True)
    text(f,.044,1-1.14/h,sub,12,gray)
    line(f,.044,.961,1-1.42/h)
def prep(ax,xmax=51):
    ax.grid(axis='y',color=light,lw=.8)
    ax.axhline(0,color=muted,lw=1)
    ax.set_xlim(1,xmax)
    ax.set_xticks([1,10,20,30,40,51] if xmax==51 else [1,20,40,60,80,100])
    ax.tick_params(pad=7,labelsize=10)
def badge(ax,x,y,string,c,off):
    ax.scatter(x,y,s=43,edgecolors='white',color=c,linewidths=.9,zorder=10,clip_on=False)
    ax.annotate(string,(x,y),xytext=off,ha='center',va='center',textcoords='offset points',fontsize=12,fontweight='bold',color=c)
def save(f,name):
    f.savefig(here/(name+'.png'),dpi=155,facecolor=bg)
    plt.close(f)
steps=read('simulated-steps.csv')
rec=read('recorded/summary.csv')
def get(sub,method,v='cumulative'):
    t=steps[(steps.subset==sub)&(steps.method==method)].sort_values('step')
    return t[v].to_numpy()
x=np.arange(1,52)
def overview():
    f=fig(6.65)
    title(f,'01    /    RECORDED PLANS AND SIMULATED CHOICES','When does an early loss pay off?',
        'Both tests score the complete 51-step plan. Higher values are better in each chart.')
    text(f,.044,.728,'Recorded driving',16,ink,True)
    text(f,.044,.674,'How often did each scorer identify the better return?',11.5,gray)
    text(f,.044,.630,'5,709 pairs where the leader changed after step 10, across 35 clips.',10,gray)
    text(f,.535,.728,'Same-start pedal simulation',16,ink,True)
    text(f,.535,.674,'Cumulative reward gain from looking 51 steps ahead instead of 10',11,gray)
    text(f,.535,.630,'48 starts in 6 clips where every early winner lost by step 51.',10,gray)
    line(f,.508,.508,.745,.172)
    ax=f.add_axes([.20,.228,.267,.349])
    keys=['Full','Prefix','Late2x','Blocks','IQL','State']
    labels=['Full-plan return','10 controls + hold','Double final block','Three blocks','Saved IQL critic','Current state only']
    v=rec[rec.subset=='reversal'].set_index('method').loc[keys,'correct'].values*100
    y=np.arange(len(v))[::-1]
    colors=[teal,sky,sky,sky,orange,muted]
    ax.set_xlim(0,70);ax.set_ylim(-.55,5.55)
    ax.barh(y,v,.56,color=colors)
    for a,b,c,lab in zip(y,v,colors,labels):
        ax.text(-2.6,a,lab,ha='right',va='center',color=ink,fontsize=11.2)
        ax.text(b+1.45 if b>50 else 51.4,a,f'{b:.1f}%',ha='left',va='center',fontsize=11,c=c,fontweight='bold')
    ax.set_xticks([0,20,40,60],['0','20%','40%','60%'])
    ax.grid(axis='x',color=light,lw=.75)
    ax.set_yticks([])
    ax.tick_params(pad=7,labelsize=10)
    ax.axvline(50,lw=1,ls='--',color=ink,alpha=.72)
    ax.text(50,5.76,'50%',color=gray,fontsize=9,ha='center')
    ax=f.add_axes([.58,.228,.36,.349]);prep(ax)
    diff=get('conflict','Full')-get('conflict','Near_then_full')
    ax.set_ylim(-.38,.625);ax.set_yticks([-.25,0,.25,.5])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda a,_:f'{a:+.2f}'.replace('-','−') if a else '0'))
    for cond,col in [(diff>0,teal),(diff<=0,orange)]:
        ax.fill_between(x,0,diff,where=cond,interpolate=True,color=col,alpha=.12,lw=0)
    ax.plot(x,diff,color=teal,lw=2.7)
    ax.plot(x[:29],diff[:29],color=orange,lw=2.7)
    ax.axvline(29,ls='--',lw=1,color=muted)
    badge(ax,10,diff[9],'−0.238',orange,(0,-15))
    badge(ax,51,diff[-1],'+0.492',teal,(-12,15))
    ax.text(27.5,.44,'Ahead from\nstep 29',color=teal,fontweight='bold',ha='right',fontsize=11,va='center')
    text(f,.736,.143,'Plan step',10,gray)
    text(f,.209,.143,'Correct ranking',10,gray)
    line(f,.044,.961,.109)
    text(f,.044,.065,'Different starting times, all negative returns. Each clip counts equally.',10,gray)
    text(f,.535,.065,'Across all 3,645 simulated starts, the average gain was +0.006.',10,gray)
    save(f,'comparison')
def detailed():
    f=fig(9.4)
    title(f,'02    /    WHAT THE LEARNERS DID','How the payoff changed across 51 steps',
        'The two pedal tests below start from recorded Monza states. Steering and gear are fixed. Each selected plan runs to completion.')
    for col,(sub,name,desc) in enumerate([('positive_conflict','28 starts with a positive best return','Full-plan scoring raised the mean return from +1.73 to +2.48.'),
          ('negative_conflict','20 starts where all 27 returns were negative','Full-plan scoring reduced the mean loss from 4.25 to 4.12.')]):
        l=.044+.485*col
        text(f,l,.791,name,14,ink,True)
        text(f,l,.753,desc,11.5,gray)
        a=f.add_axes([l+.05,.51,.36,.213]);prep(a)
        early=get(sub,'Near_then_full');full=get(sub,'Full')
        gain=full-early
        a.plot(x,gain,color=teal,lw=2.7)
        a.fill_between(x,gain,0,color=teal,where=gain>0,alpha=.12,interpolate=True,lw=0)
        a.fill_between(x,gain,0,color=orange,where=gain<0,alpha=.12,interpolate=True,lw=0)
        a.set_ylim(*([-.52,1.02] if col==0 else [-.58,.30]))
        badge(a,10,gain[9],f'{gain[9]:+.3f}'.replace('-','−'),orange,(-16 if col else 0,-15))
        badge(a,51,gain[-1],f'{gain[-1]:+.3f}',teal,(-12,12))
        a.set_xlabel('Plan step',fontsize=10,labelpad=5)
        a.set_ylabel('Cumulative gain',fontsize=10,labelpad=5)
        a.text(.51,.90 if col==0 else .84,'Full plan vs. early choice',color=gray,fontsize=10,ha='center',transform=a.transAxes)
    line(f,.044,.961,.436)
    text(f,.044,.393,'A network predicted all 51 pedal commands',14,ink,True)
    text(f,.044,.357,'48 difficult starts  •  Mean cumulative discounted reward',11,gray)
    text(f,.529,.393,'Reverse to clear an obstacle',14,ink,True)
    text(f,.529,.357,'321 synthetic starts  •  Mean reward per step, before discount',11,gray)
    a=f.add_axes([.095,.117,.36,.199]);prep(a)
    for method,label,color in [('Direct_full','Full-plan teacher',teal),('Direct_near','Early teacher',orange)]:
        v=get('conflict',method)
        a.plot(x,v,color=color,lw=2.5,label=label)
        badge(a,51,v[-1],f'{v[-1]:+.2f}'.replace('-','−'),color,(22,0))
    a.set_ylim(-1.59,.43)
    a.legend(loc='upper center',ncol=2,frameon=False,fontsize=10,handlelength=1.5,columnspacing=1.4)
    a.set_xlabel('Plan step',fontsize=10,labelpad=5)
    a=f.add_axes([.58,.117,.36,.199]);prep(a)
    t=read('recovery/steps.csv')
    for key,label,col in [('all_5.1s','All 51 rewards',teal),('near_0.7s','First 7 rewards',orange)]:
        k=t[(t.group=='reverse_needed')&(t.method==key)]
        a.plot(x,k.reward,color=col,lw=2.5,label=label)
    a.set_ylim(-.67,.23)
    a.legend(loc='upper center',ncol=2,frameon=False,fontsize=10,handlelength=1.5,columnspacing=1.4)
    a.set_xlabel('Plan step',fontsize=10,labelpad=5)
    text(f,.044,.028,'Top panels compare full-plan scoring with optimizing the first 10 rewards and then choosing the best predicted continuation. These are simulations.',10,gray)
    save(f,'payoff')
def rolling():
    f=fig(6.75)
    title(f,'03    /    REPLANNING TEST','The benefit reversed when the car replanned every 100 ms',
        'Neural networks trained through a simple vehicle model. Each produces 51 pedal commands. Results use the original reward.')
    t=read('dynamics-steps.csv')
    t=t[(t.subset=='all')&(t.tick<=51)&(t.method=='full')].groupby(['mode','tick']).gain.mean().unstack(0)
    text(f,.044,.731,'Reward gain over training with more emphasis on early steps',15,ink,True)
    text(f,.044,.674,'3,645 simulated starts   /   Three training seeds   /   Each line compares networks using the same execution method.',11.5,gray)
    a=f.add_axes([.105,.215,.639,.397]);prep(a)
    a.set_ylim(-.031,.018)
    a.set_yticks([-.03,-.02,-.01,0,.01])
    a.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:+.2f}'.replace('-','−') if y else '0'))
    a.set_xlabel('Executed step',labelpad=9)
    a.set_ylabel('Cumulative discounted gain',labelpad=10)
    for k,col,label in [('fixed',teal,'Run all 51 commands'),('rolling',orange,'Replan every step')]:
        y=t[k].to_numpy()
        a.plot(x,y,color=col,lw=2.8)
        a.scatter(51,y[-1],s=46,color=col,edgecolor='white',zorder=5,clip_on=False)
        a.text(52.2,y[-1],label+'\n'+f'{y[-1]:+.4f}'.replace('-','−'),ha='left',va='center',color=col,fontweight='bold',fontsize=12)
    a.text(52.2,0,'Early emphasis',va='center',color=gray,fontsize=11)
    line(f,.044,.96,.102)
    text(f,.044,.055,'The full-plan network used Kestrel’s discount. The comparison used 0.93 per step. Both trained on all 51 steps. No live driving was tested.',10.5,gray)
    save(f,'replanning')
def examples():
    f=fig(8.0)
    title(f,'04    /    TWO SIMULATED EXAMPLES','Which commands produced the later gain?',
        'Each pair starts from the same recorded observation. All three training runs chose the same plans in these two examples.')
    table=read('difficult-starts.csv')
    for col,(clip,row,name,desc) in enumerate([(663,11765,'Higher reward','Brake earlier, then hold 35% throttle.'),
                              (680,15795,'Smaller penalty','Use less throttle for 1 s. All 41 later commands match.')]):
        left=.045+.484*col
        text(f,left,.752,name,16,ink,True)
        text(f,left,.704,desc,11.5,gray)
        text(f,left,.663,f'Monza   /   Clip {clip}   /   Telemetry row {row:,}',10,gray)
        a=f.add_axes([left+.054,.461,.334,.155])
        b=f.add_axes([left+.054,.160,.334,.243])
        for ax in (a,b):
            prep(ax)
            ax.axvline(10.5,ls='--',lw=1,color=muted)
        a.set_xticks([]);a.set_ylim(-.67,1.16)
        a.set_yticks([-.45,.35,1],['45% brake','35% gas','100% gas'])
        b.set_xlabel('Plan step',labelpad=6)
        b.set_ylabel('Discounted return',labelpad=5)
        b.set_ylim(*([-.48,2.96] if col==0 else [-5.85,.42]))
        for key,color,label in [('Full',teal,'Full-plan scoring'),('Near_then_full',orange,'Early choice')]:
            match=table[(table['clip']==clip)&(table.row==row)&(table.method==key)]
            assert len(match)==3
            series=lambda field:match[[field+'_'+str(i) for i in x]].to_numpy()
            u=series('pedal');r=series('reward')
            assert np.allclose(u,u[0]) and np.allclose(r,r[0])
            g=np.cumsum(r[0]*.99**(np.arange(51)/2))
            a.step(x,u[0],where='mid',color=color,lw=2.8 if key=='Full' else 2.0,ls='-' if key=='Full' else (0,(4,3)),label=label)
            b.plot(x,g,color=color,lw=2.7,ls='-' if key=='Full' else (0,(4,2)))
            off=(22,0) if not col else (24,6 if key=='Full' else -6)
            badge(b,51,g[-1],f'{g[-1]:+.2f}'.replace('-','−'),color,off)
        if col==0:
            f.legend(*a.get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.052),frameon=False,ncol=2,fontsize=12)
    line(f,.502,.502,.77,.13)
    save(f,'example-plans')
if __name__=='__main__':
    overview()
    detailed()
    rolling()
    examples()
