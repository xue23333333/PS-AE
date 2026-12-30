"""PBMC RNA–ATAC alignment. Run python draw_fig3.py --panels.
All outputs use archived measurements. Points are never resampled or thinned.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle
from matplotlib.transforms import Bbox
from PIL import Image

P=Path(__file__).resolve().parent
root=P.parents[1]/'experiments'/'single_cell'/'data'
def read(name):return pd.read_csv(root/(name+'.csv'))
U=pd.read_csv(P/'panel_a.csv.gz')
M=read('metrics')
E=read('selected_runs').set_index('method')
S=read('ae_means')
R=read('runs')
D=read('paired_changes')
T=read('by_type').query("cohort=='Full'").reset_index(drop=True)
counts=read('recall_runs')
info=json.loads((P/'counts.json').read_text())
methods=['AE','TopoAE','Q0','Q0+Q1']
labels=['AE','TopoAE',r'$Q_0$',r'$Q_0+Q_1$']
types=T.cell_type.tolist()
names=['Monocytes','CD4 T','CD8 T','B cells','NK','Dendritic cells','HSPC']
tab10=mpl.colormaps['tab10'].colors
cellcolors=[tab10[i] for i in [1,0,2,4,3,5,7]]
col=tab10[:4]
ink='black'
ramp=mpl.colormaps['viridis']
cmap=mpl.colormaps['YlGnBu']
def values(cohort,key,metric):
    return S.loc[(S.cohort==cohort)&(S.method==key)].sort_values('ae').set_index('ae')[metric]
def check():
    assert len(R)==800 and len(S)==80 and len(D)==19 and len(U)==10412 and len(T)==7
    assert not R.duplicated(['cohort','method','ae','gan']).any()
    assert U.draw_order.nunique()==len(U)
    assert np.isfinite(U[['umap1','umap2']]).all().all()
    assert len(counts)==5600
    met=['ctm','sctm','ph','lisi']
    agg=R.groupby(['cohort','method','ae'])
    assert (agg.size()==10).all()
    np.testing.assert_allclose(agg[met].mean().sort_index(),S.set_index(['cohort','method','ae'])[met].sort_index(),rtol=0,atol=1e-9)
    for cohort,n in [('Full',10412),('Partial',7349)]:
        assert info[cohort]['atac']==n and info[cohort]['rna']==n
        for k in methods:
            means=S.loc[(S.cohort==cohort)&(S.method==k)]
            m=M.loc[(M.cohort==cohort)&(M.method==k)].iloc[0]
            assert len(means)==10
            for v in met:
                assert abs(means[v].mean()-m[v+'_mean'])<1.e-8
                assert abs(means[v].std(ddof=1)-m[v+'_sd'])<1.e-8
            if cohort!='Full':continue
            match=(U[k+'_example']==U.reference).sum()
            assert match==E.loc[k,'n_correct']
            for j,typ in enumerate(types):
                mask=U.reference==typ
                assert T.n_cells[j]==mask.sum()
                assert abs(U.loc[mask,k+'_correct_pct'].mean()-T[k+'_mean'][j])<1e-8
        changes=D.loc[D.cohort==cohort].set_index('ae')
        for key in met:
            both=values(cohort,'Q0+Q1',key)
            base=values(cohort,'Q0',key)
            seeds=both.index.intersection(base.index)
            paired=both.loc[seeds]-base.loc[seeds]
            assert len(paired)==len(changes)==(10 if cohort=='Full' else 9)
            np.testing.assert_allclose(paired,changes.loc[paired.index,key],rtol=0,atol=1.e-8)
    np.testing.assert_allclose(T.delta_pp,T['Q0+Q1_mean']-T.Q0_mean,atol=1e-8,rtol=0)
    full=D.query("cohort=='Full'")
    assert sum(full.ctm>0)==9 and sum(full.ph>0)==10
    assert info['Partial']['shared']==5249
    print('800 runs, 5600 class counts, 80 means, 19 pairs, 4 representative maps verified')
    print('Full paired change',full[['ctm','sctm','ph']].mean().to_dict())

mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'font.size':7.6,'axes.labelsize':7.9,'axes.titlesize':7.8,'axes.titleweight':'normal',
    'font.weight':'normal','text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,
    'axes.linewidth':.69,'xtick.labelsize':7.0,'ytick.labelsize':7.0,
    'xtick.color':ink,'ytick.color':ink,'xtick.major.size':2.65,'ytick.major.size':2.65,
    'xtick.major.width':.69,'ytick.major.width':.69,'xtick.major.pad':2,'ytick.major.pad':2,
    'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
    'svg.fonttype':'none','pdf.fonttype':42,'mathtext.fontset':'dejavusans','mathtext.default':'it',
    'svg.hashsalt':'psae-fig3-classic-v4','savefig.facecolor':'white','axes.grid':False})
width_mm=183
W=width_mm/25.4*72
H=585
fig=plt.figure(figsize=(width_mm/25.4,H/72),dpi=300,facecolor='white')
def axes(x,y,w,h):
    return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def text(x,y,s,fs=7.3,ha='center',bold=False,**kw):
    return fig.text(x/W,1-y/H,s,fontsize=fs,va='center',ha=ha,
                    fontweight='bold' if bold else 'normal',**kw)
def letter(x,y,s):text(x,y,s,11.25,ha='left',bold=True)

def bees(vals,pts,radius,sep):
    # Offsets are along the category direction only, in typographic points.
    placed=[]; offsets=np.zeros(len(vals))
    for i in np.argsort(vals):
        y=pts*vals[i]
        def gap(u):return min([np.hypot(x-u,t-y) for x,t in placed]+[1.e3])
        opt=sorted(np.linspace(-radius,radius,91),key=lambda v:(abs(v),v))
        u=next((v for v in opt if gap(v)>=sep),None)
        if u is None:u=max(opt,key=gap)
        placed.append((u,y))
        offsets[i]=u
    return offsets

def a():
    letter(3,8,'a')
    uv=U[['umap1','umap2']].to_numpy()
    order=U.draw_order.to_numpy().argsort()
    xl=(-1.5,19.6)
    yl=(-.6,13.65)
    w=78.7
    h=w*(yl[1]-yl[0])/(xl[1]-xl[0])
    left=[23.5,119.5,213.8,308.1,402.4]
    assert ((uv[:,0]>xl[0])&(uv[:,0]<xl[1])&(uv[:,1]>yl[0])&(uv[:,1]<yl[1])).all()
    def scatter(j,top,values,qualitative):
        ax=axes(left[j],top,w,h)
        if qualitative:
            colors=np.array([cellcolors[types.index(k)] for k in values])
        else:
            colors=ramp(np.asarray(values)/100.)
        ax.scatter(*uv[order].T,c=colors[order],s=.56,edgecolors='none',linewidths=0,rasterized=False)
        ax.set(xlim=xl,ylim=yl)
        ax.set_xticks([0,5,10,15])
        ax.set_yticks([0,5,10])
        ax.tick_params(labelsize=6.2,pad=1.5,length=2,width=.49)
        ax.spines[['top','right']].set_visible(True)
        for sp in ax.spines.values():sp.set_linewidth(.51)
        if j==0 or (not qualitative and j==1):
            ax.set_ylabel('UMAP 2',labelpad=1.55,fontsize=7.05)
        ax.set_xlabel('UMAP 1',labelpad=1.5,fontsize=7.05)
    for j,label in enumerate(['Reference']+labels):
        text(left[j]+w/2,8.9,label,8.55 if j>=3 else 8.05)
        scatter(j,17.6,U.reference if j==0 else U[methods[j-1]+'_example'],True)
        if j:scatter(j,100,U[methods[j-1]+'_correct_pct'],False)
    leg=axes(9,93,87,81)
    leg.axis('off')
    handles=[Line2D([],[],marker='o',markersize=4.25,markeredgecolor='none',
                    color=c,linestyle='none',label=n) for c,n in zip(cellcolors,names)]
    leg.legend(handles=handles,loc='center',ncol=1,labelspacing=.32,borderpad=0,
               fontsize=7.45,handlelength=.85,handletextpad=.45)
    ca=axes(487,100,5.7,h)
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0,100),cmap=ramp),
                    cax=ca,ticks=[0,25,50,75,100])
    cb.ax.tick_params(labelsize=6.4,length=1.8,pad=1.4,width=.5)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    cb.solids.set_linewidth(.45)
    cb.outline.set_linewidth(.45)
    cb.set_label('Correct predictions (%)',fontsize=7.05,labelpad=1.5)

def bars(ax,metric,centers,step,height,ymax):
    for i,x in enumerate(centers):
        y=values('Full',methods[i],metric).to_numpy()
        mu=y.mean()
        sd=np.std(y,ddof=1)
        assert len(y)==10 and 0<=min(mu-sd,min(y)) and max(mu+sd,max(y))<ymax
        width=step*.92
        ax.bar(x,mu,width=width,color=col[i],edgecolor='black',linewidth=.65,zorder=1,
               yerr=sd,error_kw=dict(ecolor='black',elinewidth=.7,capthick=.69,capsize=2.55,zorder=3))
        # Stagger the ten AE seeds only on the categorical axis.
        offsets=np.zeros(len(y))
        available=np.linspace(-.38*width,.38*width,101)
        # Reuse the same seed offsets across metrics, then separate any overlapping marks.
        offsets0=np.array([-.22,.31,-.12,.19,-.34,.11,.27,-.27,.365,-.18])*width
        used=[]
        for k in np.argsort(y):
            centers_away=available[np.argsort(np.abs(available-offsets0[k]))]
            p=y[k]*height/ymax
            def gap(u):return min([np.hypot(xx-u,yy-p) for xx,yy in used]+[1e3])
            off=next((v for v in centers_away if abs(v)>1.7 and gap(v)>=3.25),None)
            if off is None:off=max(centers_away,key=gap)
            used.append((off,p))
            offsets[k]=off
        ax.scatter(x+offsets,y,s=7.7,facecolors='black',edgecolors='white',lw=.19,zorder=5)

def b():
    letter(3,188,'b')
    ax=axes(30,207,193,101)
    for x,key in [(45,'ctm'),(148,'sctm')]:
        bars(ax,key,x+(np.arange(4)-1.5)*20.2,20.2,101,70)
    ax.set(xlim=(0,193),ylim=(0,70),ylabel='Matching accuracy (%)')
    ax.set_xticks([45,148],['Cell type','Cell subtype'],fontsize=7.65)
    ax.set_yticks([0,10,20,30,40,50,60,70])
    h=[mpl.patches.Patch(facecolor=c,edgecolor='k',lw=.62,label=l) for c,l in zip(col,labels)]
    ax.legend(handles=h,ncol=4,fontsize=8.45,handlelength=1.12,handletextpad=.43,
              columnspacing=1.,loc='lower center',bbox_to_anchor=(.5,1.08),borderaxespad=0,borderpad=0)

def c():
    letter(234,188,'c')
    ax=axes(311,203,129,112)
    vals=T[[m+'_mean' for m in methods]].to_numpy()
    assert vals.min()>=0 and vals.max()<=70
    mesh=ax.pcolormesh(np.arange(5),np.arange(8),vals,cmap=cmap,vmin=0,vmax=70,
                 shading='flat',lw=.45,edgecolors='white',antialiased=False)
    ax.set(xlim=(0,4),ylim=(7,0))
    ax.set_xticks(np.arange(4)+.5,labels,fontsize=8.5)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(7)+.5)
    ax.tick_params(axis='both',length=0,pad=3,labelleft=False)
    ax.spines[:].set_visible(False)
    text(298,195.4,'n',7.65,fontstyle='italic')
    text(458,195.4,'Δ (pp)',7.5)
    for j,r in T.iterrows():
        yy=203+(j+.5)*16
        text(281,yy,names[j],7.38,ha='right')
        text(306,yy,f'{r.n_cells:,}',7.1,ha='right')
        for i in range(4):
            z=vals[j,i]
            ax.text(i+.5,j+.5,f'{z:.1f}',ha='center',va='center',fontsize=7.55,
                    color='white' if z>=44 else 'black')
        text(468,yy,f'{r.delta_pp:+.1f}',7.45,ha='right')
    ca=axes(479,203,6.2,112)
    cb=fig.colorbar(mesh,cax=ca,ticks=[0,10,20,30,40,50,60,70])
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    cb.solids.set_linewidth(.45)
    cb.outline.set_linewidth(.48)
    cb.set_label('Recall (%)',fontsize=7.45,labelpad=2)

def d():
    letter(3,338,'d')
    ax=axes(30,350,161,90)
    centers=(np.arange(4)+.5)*161/4
    bars(ax,'ph',centers,33.5,90,120)
    ax.set(xlim=(0,161),ylim=(0,120),ylabel='PH error')
    ax.set_xticks(centers,labels,fontsize=8.45)
    ax.set_yticks([0,30,60,90,120])

def e():
    letter(206,338,'e')
    ax=axes(239,350,267,90)
    sub=D.query("cohort=='Full'")
    ax.spines[['top','right']].set_visible(True)
    ax.axvline(0,ls='--',color='0.42',lw=.68,zorder=0)
    ax.axhline(0,ls='--',color='0.42',lw=.68,zorder=0)
    ax.scatter(sub.ctm,sub.ph,color='tab:blue',s=25,edgecolors='black',linewidth=.31)
    ax.set(xlim=(-12,40),ylim=(-6,62))
    ax.set_xticks([-10,0,10,20,30,40])
    ax.set_yticks([0,20,40,60])
    ax.set_xlabel('Change in cell type matching (pp)',labelpad=2.2)
    ax.set_ylabel('Change in PH error',labelpad=2.2)
    ax.set_title(r'$Q_0+Q_1$ vs $Q_0$',fontsize=8.45,pad=4)

def slope(x,key,title,yl,yh,ticks):
    w=112;h=83
    ax=axes(x,481,w,h)
    vals=[values('Partial',m,key) for m in methods[2:]]
    shared=vals[0].index.intersection(vals[1].index).sort_values()
    assert len(shared)==9 and list(vals[0].index.difference(shared))==[8] and list(vals[1].index.difference(shared))==[10]
    px=[21,91];coords=[]
    for j,s in enumerate(vals):
        xx=bees(s.loc[shared].to_numpy(),h/(yh-yl),6,3.85)+px[j]
        coords.append(xx)
    ax.plot(coords,[s.loc[shared].to_numpy() for s in vals],lw=.71,color='0.54',zorder=1)
    for j,s in enumerate(vals):
        assert yl<s.min() and s.max()<yh
        ax.scatter(coords[j],s.loc[shared].to_numpy(),s=16,edgecolor='black',linewidth=.32,color=col[j+2],zorder=3)
        ax.scatter([px[j]+(2*j-1)*12],s.loc[s.index.difference(shared)].to_numpy(),
                   s=17.6,facecolor='white',edgecolor=col[j+2],linewidth=1.07,zorder=3)
        ax.plot([px[j]-9,px[j]+9],[s.mean()]*2,color=ink,lw=1.08,zorder=4)
    ax.set(xlim=(0,w),ylim=(yl,yh),ylabel=title)
    ax.set_xticks(px,labels[2:],fontsize=8.45)
    ax.set_yticks(ticks)

def f():
    letter(3,473,'f')
    # An area-proportional two-set Venn diagram. Solve for separation between centres.
    shared=info['Partial']['shared']
    n=info['Partial']['atac']
    assert n==info['Partial']['rna']
    def frac(d):
        return (2*np.arccos(d/2)-d/2*np.sqrt(4-d*d))/np.pi
    lo,hi=0.,2.
    for _ in range(65):
        mid=(lo+hi)/2
        if frac(mid)>shared/n:lo=mid
        else:hi=mid
    assert abs(frac(mid)-shared/n)<1e-9
    r=43.
    d=r*mid
    frame=axes(14,470,147,111)
    frame.set(xlim=(0,147),ylim=(0,111))
    frame.set_axis_off()
    center=73.5
    for j,(label,fill) in enumerate([('ATAC','tab:blue'),('RNA','tab:red')]):
        direction=2*j-1
        cx=center+direction*d/2
        frame.add_patch(Circle((cx,48),r,facecolor=(*to_rgb(fill),.34),ec=ink,lw=.57))
        frame.text(center+direction*28.0,98.2,label,fontsize=7.9,ha='center',va='center')
        frame.text(center+direction*r,48,str(n-shared),fontsize=7.05,ha='center',va='center')
    frame.text(center,48,str(shared),fontsize=7.6,ha='center',va='center')
    slope(204,'ctm','Cell type matching (%)',25,61,[30,40,50,60])
    slope(394,'ph','PH error',25,110,[30,50,70,90,110])

def render(panels):
    check()
    groups={}
    limits={'a':(0,0,W,178),'b':(0,179,230,328),'c':(231,179,W,328),
            'd':(0,329,199,465),'e':(201,329,W,466),'f':(0,465,W,H)}
    for letter_id,fn in zip('abcdef',[a,b,c,d,e,f]):
        before=set(fig.axes+fig.texts)
        fn()
        groups[letter_id]=[el for el in fig.axes+fig.texts if el not in before]
        for i,el in enumerate(groups[letter_id]):el.set_gid(f'panel_{letter_id}_{i}')
    fig.savefig(P/'Fig3.png',dpi=380)
    with Image.open(P/'Fig3.png') as src:
        src.thumbnail((1340,1740),Image.Resampling.LANCZOS)
        src.save(P/'preview.png')
    if args.preview:return
    fig.savefig(P/'Fig3.pdf',dpi=600,metadata={'Title':'RNA–ATAC label transfer and PH error in PBMCs'})
    fig.savefig(P/'Fig3.svg',dpi=600)
    fig.savefig(P/'Fig3.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    if panels:
        folder=P/'panels'; folder.mkdir(exist_ok=True)
        for key,(x1,y1,x2,y2) in limits.items():
            for k,items in groups.items():
                for artist in items: artist.set_visible(k==key)
            bounds=Bbox.from_extents(x1/72,(H-y2)/72,x2/72,(H-y1)/72)
            for ext in ('pdf','svg'):
                fig.savefig(folder/f'Fig3{key}.{ext}',bbox_inches=bounds,dpi=600)
    plt.close(fig)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panels',action='store_true')
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    render(args.panels)
