"""Scientific figures based only on the measured CSVs."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd,numpy as np
p=Path(__file__).resolve().parent
ink='#172B40'; dim='#455E71'; faint='#DAE3EB'
blue='#115CA8'; orange='#BF521C'; teal='#00766D'; plum='#7C4E99'
mpl.rcParams.update({'font.family':'Segoe UI','font.size':11,'text.color':ink,
    'axes.labelcolor':dim,'xtick.color':dim,'ytick.color':dim,'axes.titleweight':'bold',
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'axes.axisbelow':True,'xtick.major.size':0,
    'ytick.major.size':0,'axes.titlelocation':'left','axes.titlepad':11,'axes.titlesize':13,
    'legend.frameon':False,'lines.solid_capstyle':'round','savefig.dpi':155})
def title(fig,t,s):
    fig.text(.065,.95,t,va='top',fontsize=21,weight='bold')
    fig.text(.065,.88,s,va='top',fontsize=11.5,color=dim)
def axis(ax,zero=True,lim=(0,51),ticks=[1,10,20,30,40,51]):
    ax.set_xlim(*lim);ax.set_xticks(ticks)
    ax.tick_params(axis='both',pad=5,labelsize=10)
    ax.grid(axis='y',color=faint,linewidth=.8)
    if zero:ax.axhline(0,color='#879BAD',lw=1)
def save(fig,name):
    fig.savefig(p/name,facecolor='white')
    plt.close(fig)
def key(fig,items,y=.795):
    fig.legend([Line2D([0],[0],color=c,ls=ls,lw=2.7) for _,c,ls in items],
          [k for k,c,ls in items],loc='center left',bbox_to_anchor=(.058,y),
          ncol=len(items),handlelength=2.4,fontsize=11.5,columnspacing=2.2)
def signed(v,places=2):return f'{v:+.{places}f}'.replace('-','−')
r=pd.read_csv(p/'recovery'/'steps.csv').query("group=='all'").set_index('method')
def payoff():
    fig=plt.figure(figsize=(12,7.1))
    title(fig,'The learned plan gives up reward early and pulls ahead at step 24',
      'Synthetic obstacle test    /    1,024 paired starts    /    3 training seeds    /    51 commands executed without replanning')
    styles=[('Early emphasis',orange,'--'),('Kestrel discount',teal,'-'),('Double late weight',plum,':')]
    key(fig,styles,.8)
    ax=fig.add_axes([.078,.206,.485,.48])
    axis(ax)
    ax.set_title('Cumulative discounted reward')
    ax.set_xlabel('Executed step  ·  0.1 s each',labelpad=9)
    ax.set_ylim(-1.55,.86)
    ax.set_yticks([-1.5,-1,-.5,0,.5])
    for m,(_,c,ls) in zip(['early','full','late2x'],styles):
        a=r.loc[m]
        ax.plot(a.step,a.cumulative,color=c,ls=ls,lw=2.8)
        ax.scatter([51],[a.cumulative.iloc[-1]],s=32,c=c,zorder=5,clip_on=False)
    ax.annotate('Full return overtakes\nearly emphasis',xy=(24,r.loc['full'].cumulative.iloc[23]),
        xytext=(17,.28),ha='center',color=teal,weight='bold',fontsize=10.8,
        arrowprops=dict(arrowstyle='->',color=teal,lw=1.2,shrinkB=6,connectionstyle='arc3,rad=-.15'))
    ax.annotate('−1.38',xy=(51,-1.378),xytext=(-2,10),textcoords='offset points',ha='right',color=orange,weight='bold')
    ax.annotate('+0.61',xy=(51,.606),xytext=(-6,3),textcoords='offset points',ha='right',color=teal,weight='bold')
    ax.annotate('+0.56',xy=(51,.561),xytext=(0,-28),textcoords='offset points',ha='right',color=plum,weight='bold')
    ax=fig.add_axes([.634,.206,.324,.48])
    axis(ax,True,(-1.26,1.65),[])
    ax.grid(False);ax.axvline(0,color='#879BAD',lw=1);ax.set_yticks([])
    ax.set_ylim(-.55,3.75)
    ax.set_title('Net reward per one-second window')
    for y,lo,lab in [(2.25,1,'First 10 steps'),(.2,42,'Last 10 steps')]:
        ax.text(-1.26,y+1.02,lab,color=dim,fontsize=11.5,weight='bold')
        for (method,(_,color,ls)),offset in zip(zip(['early','full','late2x'],styles),[.55,.08,-.39]):
            sel=r.loc[method]; val=sel[(sel.step>=lo)&(sel.step<lo+10)].reward.sum()
            ax.barh(y+offset,val,height=.32,color=color)
            ax.text(val+(.065 if val>0 else -.065),y+offset,signed(val),va='center',ha='left' if val>0 else 'right',color=color,weight='bold')
    ax.set_xlim(-1.54,1.23)
    ax.set_xlabel('Undiscounted sum',labelpad=9);ax.set_xticks([-1,-.5,0,.5,1])
    ax.lines[0].set_visible(False)
    fig.text(.065,.065,'The actor generated pedal, steering and direction in one pass. All three were scored with the same Kestrel reward.',color=dim,fontsize=10.5)
    save(fig,'payoff.png')

raw=pd.read_csv(p/'steps.csv')
gains=pd.read_csv(p/'contrasts.csv')
def paired():
    fig=plt.figure(figsize=(12.4,7.2))
    title(fig,'Replanning changes which training method wins',
          'Simulated pedal control from recorded starts    /    change in 51-step discounted return    /    positive favors full-return training')
    styles=[('Validation drive  ·  3,645 starts',blue,'-'),('Two additional drives  ·  4,907 starts',plum,'--')]
    key(fig,styles)
    choices=[('fixed','full','early'),('rolling','full','early'),('rolling','joint_full','joint_early')]
    labs=['Execute the proposed plan','Replan every 100 ms','Train and test with replanning']
    for j,((mode,actor,ref),lab) in enumerate(zip(choices,labs)):
        ax=fig.add_axes([.077+.316*j,.26,.267,.39])
        axis(ax,lim=(0,54))
        ax.set_ylim(-.32,.365);ax.set_title(lab,fontsize=12.2)
        ax.set_yticks([-.3,-.2,-.1,0,.1,.2,.3])
        if j:ax.set_yticklabels([])
        if j==1:ax.set_xlabel('Executed step',labelpad=9)
        for z,(grp,(_,c,ls)) in enumerate(zip(['validation','other_two'],styles)):
            m=raw[(raw.group==grp)&(raw['mode']==mode)]
            v=m[m.method==actor].discounted.to_numpy()-m[m.method==ref].discounted.to_numpy()
            q=gains[(gains.scale==100)&(gains.group==grp)&(gains['mode']==mode)&(gains.actor==actor)&(gains.control==ref)].iloc[0]
            assert abs(v[-1]-q.total)<1e-6
            ax.plot(np.arange(1,52),v,color=c,lw=2.65,ls=ls)
            ax.scatter(51,v[-1],color=c,s=31,zorder=3)
            ax.text(.01,.93 if z==0 else .83,f'{signed(q.total,3)}    [{signed(q.total_lo,3)}, {signed(q.total_hi,3)}]',
                transform=ax.transAxes,color=c,fontsize=10.3,weight='bold')
    fig.text(.065,.106,'Each line compares Kestrel’s discount with strong early emphasis using the same network, inputs and training schedule.',fontsize=10.7,color=dim)
    fig.text(.065,.062,'Labels show the final difference and 95% paired clip bootstrap interval. The intervals describe these drives only.',fontsize=10.7,color=dim)
    save(fig,'replanning.png')

def actions():
    ex=pd.read_csv(p/'recovery'/'example.csv').query('seed == 151')
    fig=plt.figure(figsize=(12,7.3))
    title(fig,'A network learns to back up before steering past an obstacle',
        'First synthetic test start within 2 m    /    obstacle 1.49 m ahead    /    seed 151    /    both networks started at rest')
    key(fig,[('Early emphasis',orange,'--'),('Kestrel discount',teal,'-')])
    for j,(field,name,ticks) in enumerate([('direction','Requested direction',[-1,1]),('steer','Steering command',[-1,0,1]),
                                            ('pedal','Pedal command',[-1,0,1]),('cumulative','Cumulative discounted reward',[-7,-5,-3,-1,0])]):
        ax=fig.add_axes([.087+.474*(j%2),.52-.324*(j//2),.387,.195])
        axis(ax,zero=field!='direction')
        ax.set_yticks(ticks)
        ax.set_title(name)
        if j==0:ax.set_yticklabels(['Reverse','Forward']);ax.set_ylim(-1.3,1.3)
        elif j==1:ax.set_ylim(-1.2,1.2)
        elif j==2:ax.set_ylim(-1.18,1.18)
        if j>=2:ax.set_xlabel('Executed step',labelpad=5)
        for m,c,ls in [('full',teal,'-'),('early',orange,'--')]:
            a=ex[ex.method==m]
            ax.plot(a.step,a[field],lw=2.5,color=c,ls=ls,drawstyle='steps-post' if field=='direction' else 'default')
        if j==0:ax.text(9,-.62,'Reverse for five commands',color=teal,fontsize=11,weight='bold')
        if j==3:
            ax.axvline(23,color=dim,lw=1,ls=':')
            ax.text(24.5,-.65,'Obstacle cleared',fontsize=10.5,weight='bold',color=teal)
    fig.text(.065,.055,'The model supplied every command. This toy vehicle can apply opposite torque while moving and has no obstacle behind it.',color=dim,fontsize=10.6)
    save(fig,'maneuver.png')

def comparison():
    df=pd.read_csv(p/'summary.csv')
    df=df[(df.scale==100)&(df['mode']=='fixed')]
    labels=[('saved','Saved IQL pedals'),('copy','Imitation'),('weighted','Return-weighted imitation'),
        ('head_full','Refit pedal readout'),('blind','New actor, no preview'),
        ('residual_full','Kestrel with preview correction'),('early','Preview, strong early emphasis'),
        ('moderate','Preview, moderate early emphasis'),('full','Preview, Kestrel discount'),
        ('double','Preview, double late weight'),('equal','Preview, no discount')]
    fig=plt.figure(figsize=(12.6,7.6))
    title(fig,'How much reward did the generated pedal plans earn?',
        'Longitudinal simulation    /    higher is better    /    all 51 commands executed    /    same Kestrel scoring for every method')
    for j,(grp,title1,rng) in enumerate([('validation','Original validation drive',(-19.8,-14.02)),('other_two','Two additional drives',(-1.35,3.19))]):
        ax=fig.add_axes([.297+j*.355,.195,.289,.55])
        part=df[df.group==grp].set_index('method')
        baseline=part.loc['saved'].total
        ax.set_ylim(-.55,len(labels)-.45);ax.set_xlim(*rng)
        ax.set_title(title1,fontsize=13,pad=17)
        ax.set_yticks(range(len(labels)),[s for k,s in labels][::-1] if j==0 else [])
        ax.tick_params(axis='y',pad=14,labelsize=10.8,colors=ink)
        ax.tick_params(axis='x',pad=7,labelsize=10)
        ax.grid(axis='y',color=faint,lw=.6)
        ax.axvline(baseline,color=dim,ls='--',lw=1.1)
        ax.set_xlabel('Mean discounted return',labelpad=9)
        for i,(k,_) in enumerate(reversed(labels)):
            v=part.loc[k].total
            clr=teal if k in ['full','residual_full'] else (ink if k=='saved' else (orange if k in ['early','moderate'] else blue))
            ax.plot([baseline,v],[i,i],lw=2.2,color=clr,alpha=.53)
            ax.scatter(v,i,color=clr,s=50,zorder=3)
            ax.annotate(signed(v,2),xy=(v,i),xytext=(8,0),textcoords='offset points',va='center',ha='left',
                color=clr,weight='bold' if k in ['full','saved','residual_full'] else 'normal',fontsize=10.5,
                bbox=dict(facecolor='white',edgecolor='none',pad=.25))
    fig.text(.065,.064,'The dashed lines mark saved IQL. These tests hold steering and gear fixed. The preview uses the static reference speed profile.',color=dim,fontsize=10.6)
    save(fig,'comparison.png')
def timed():
    fig=plt.figure(figsize=(12.4,7.1))
    title(fig,'The learned pedal correction reduces penalties later in the plan',
          'Monza speed simulation    /    commands generated once from each recorded start    /    3 training seeds')
    styles=[('Saved IQL',blue,':'),('Correction, early emphasis',orange,'--'),('Correction, Kestrel discount',teal,'-')]
    key(fig,styles,.799)
    for j,(grp,field,lab,ylim) in enumerate([('validation','penalty','Penalty per step  ·  3,645 validation starts',(.295,.59)),
         ('other_two','net','Net reward per step  ·  4,907 other starts',(-.035,.081))]):
        ax=fig.add_axes([.078+.487*j,.285,.381,.385])
        axis(ax,False)
        ax.set_ylim(*ylim)
        ax.set_title(lab,fontsize=12.6)
        if j:ax.axhline(0,color='#879BAD',lw=.9)
        ax.set_xlabel('Executed step',labelpad=7)
        m=raw[(raw.group==grp)&(raw['mode']=='fixed')]
        for name,(_,colour,ls) in zip(['saved','residual_early','residual_full'],styles):
            a=m[m.method==name]
            ax.plot(a.step,a[field],color=colour,ls=ls,lw=2.5)
        a=m[m.method=='residual_full']
        for l in [0,41]:
            ax.axvspan(l+1,l+10,facecolor=teal,alpha=.065)
        f=lambda v: signed(v,3) if j else f'{v:.3f}'
        desc='Net reward' if j else 'Penalty'
        fig.text(.078+.487*j,.155,f'{desc}     {f(a[field].iloc[:10].sum())}   →   {f(a[field].iloc[-10:].sum())}',color=teal,weight='bold',fontsize=13)
    fig.text(.065,.072,'Shading marks the first and last 10 steps. Values below show the undiscounted sums for the Kestrel-discount correction.',fontsize=10.6,color=dim)
    save(fig,'timing.png')
if __name__=='__main__':
    payoff();paired();actions();comparison();timed()
