"""Render all 51 values from each rule. No smoothing or resampling of steps."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.lines import Line2D
here=Path(__file__).resolve().parent
d=pd.read_csv(here/'clip-618-weights.csv')
assert np.array_equal(d.step,np.arange(1,52))
ink='#112C42';muted='#455C70';line='#DAE3EB';red='#BD461C';teal='#007565'
blue='#1957AD';gold='#935313';purple='#7B4BA0';slate='#536578'
plt.rcParams.update({'font.family':'Segoe UI','font.size':11.5,'text.color':ink,'axes.labelcolor':muted,
    'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.bottom':False,
    'axes.spines.left':False,'axes.spines.right':False,'xtick.major.size':0,'ytick.major.size':0,
    'axes.axisbelow':True,'lines.solid_capstyle':'round','legend.frameon':False})
def save(fig,name):
    fig.savefig(here/name,dpi=160,facecolor='white')
    plt.close(fig)
def chart():
    fig=plt.figure(figsize=(12.3,9.6))
    fig.text(.061,.944,'Which weights preserve the individual step advantage?',fontsize=21.7,weight='bold')
    fig.text(.061,.906,'Monza  /  Recover off track  /  clip 618, row 1,211  /  60.510–65.696 s  /  plan advantage −6.962',fontsize=12.2,color=muted)
    def axis(base,height,heading):
        ax=fig.add_axes([.089,base,.856,height])
        ax.set_xlim(.45,51.55)
        ax.set_xticks([1,5,10,15,20,25,30,35,40,45,51])
        ax.tick_params(labelsize=10.5,pad=6)
        ax.grid(axis='y',color=line,lw=.9)
        ax.axvline(25.5,color='#8393A4',lw=1,ls=(0,(3,3)))
        fig.text(.061,base+height+.023,heading,fontsize=13.5,weight='bold')
        return ax
    def legend(y,keys):
        fig.legend([Line2D([0],[0],lw=width,ls=ls,color=c) for k,name,c,ls,width in keys],
                   [name for k,name,c,ls,width in keys],bbox_to_anchor=(.06,y),loc='center left',
                   fontsize=11.2,ncol=len(keys),columnspacing=1.8,handletextpad=.6,handlelength=2.45)
    ax=axis(.687,.131,'1    The critic gives positive advantages from step 26 onward')
    x=d.step
    s=d.step_advantage
    assert (s[:25]<0).all() and (s[25:]>0).all()
    ax.set_ylim(-3.05,3.05);ax.set_yticks([-2,0,2])
    ax.bar(x,s,color=np.where(s>0,teal,slate),width=.79)
    ax.axhline(0,lw=1,color=muted)
    ax.text(1,1.34,'Step 1     −2.68',color=slate,weight='bold')
    ax.text(51,-1.94,'Step 51     +2.59',color=teal,weight='bold',ha='right')
    normal=[('current','Current IQL',red,'-',2.8),('tenth','10% plan term',purple,'--',2.1),('step_only','Step only',blue,'-',2.1)]
    ax=axis(.402,.158,'2    Exponential weights   ·   logarithmic scale')
    ax.set_yscale('log');ax.set_ylim(.006,90)
    ax.set_yticks([.01,.1,1,10,50],['0.01','0.1','1','10','50']);ax.yaxis.set_minor_locator(NullLocator())
    ax.axhline(1,color=muted,ls=':',lw=1.4)
    for k,name,c,ls,width in normal:
        ax.plot(x,d[k],color=c,ls=ls,lw=width,marker='o',ms=3.2 if k!='current' else 2.5)
    ax.text(2,8,'Every current weight is 0.01',color=red,weight='bold',fontsize=11)
    legend(.35,normal)
    alt=[('protected','Protect step sign',teal,'-',3.0),('smooth_step','Bounded step only',blue,(0,(5,2)),2.0),
         ('separate','Separate factors',gold,'-',1.9),('budget','Fixed plan mean',purple,(0,(2,1.5)),1.8)]
    ax=axis(.135,.145,'3    Bounded weights   ·   linear scale')
    ax.set_ylim(.18,1.83);ax.set_yticks([.25,.5,1,1.5,1.75],['0.25','0.5','1','1.5','1.75'])
    ax.axhline(1,color=muted,ls=':',lw=1.4)
    for k,name,c,ls,width in alt[::-1]:
        ax.plot(x,d[k],color=c,ls=ls,lw=width,marker='o' if k=='protected' else None,ms=3.5)
    ax.text(1,1.39,'1 = normal imitation weight',color=muted,fontsize=10.9,weight='bold')
    legend(.081,alt)
    fig.text(.061,.024,'Each horizontal axis shows the 51 recorded plan steps. The vertical line marks the change from negative to positive advantage.',
             color=muted,fontsize=10.8)
    save(fig,'weights-51.png')

def counts():
    df=pd.read_csv(here/'weight-summary.csv')
    sel=df.query("split == 'validation' and group == 'improving'").set_index('method')
    allval=df.query("split == 'validation' and group == 'complete'").set_index('method')
    methods=['current','tenth','step','smooth_step','separate','budget','protected']
    labels=['Current IQL','10% plan term','Step only','Bounded step only','Separate factors','Fixed plan mean','Protect step sign']
    fig=plt.figure(figsize=(12.2,6.4))
    fig.text(.055,.923,'Avoiding a flat plan and preserving the step sign are different tests',fontsize=19.2,weight='bold')
    fig.text(.055,.86,'Current checkpoint   /   one Monza validation recording   /   lower is better on both measures',fontsize=12,color=muted)
    for panel,(a,b,heading,desc) in enumerate([(.255,.288,'All weights equal','486 plans with improving net reward'),
                         (.641,.29,'Weight opposite to step sign','53,601 controls in 1,051 complete plans')]):
        ax=fig.add_axes([a,.19,b,.51])
        fig.text(a,.773,heading,weight='bold',fontsize=13)
        fig.text(a,.724,desc,color=muted,fontsize=10.4)
        ax.set_ylim(-.5,6.5);ax.set_xticks([])
        ax.set_yticks(range(7),labels[::-1] if not panel else [])
        ax.tick_params(axis='y',labelsize=11.4,pad=18,colors=ink)
        ax.set_xlim(0,350 if panel==0 else 38)
        for j,k in enumerate(methods):
            y=6-j
            value=sel.loc[k,'flat'] if panel==0 else allval.loc[k,'wrong_side_fraction']*100
            color=red if k=='current' else (teal if k=='protected' else blue)
            label=str(int(value)) if panel==0 else f'{value:.1f}%'
            ax.barh(y,value,height=.44,color=color)
            ax.text(value+(6 if panel==0 else .8),y,label,va='center',color=color,weight='bold')
        ax.axvline(0,color=line,lw=1)
    fig.text(.055,.095,'A sign conflict means a positive advantage gets less than 1× imitation weight or a negative advantage gets more than 1×.',color=muted,fontsize=10.6)
    fig.text(.055,.05,'Step-only methods remove direct plan influence. Protecting the step sign keeps a bounded contribution from the whole plan.',color=muted,fontsize=10.6)
    save(fig,'validation.png')

if __name__=='__main__':
    chart()
    counts()
