"""CDRP image generation and exact compound retrieval.
python -B draw_fig4.py --panels   # run offline from any working directory
python -B draw_fig4.py --preview  # quick check without the vector and TIFF exports
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.transforms import ScaledTranslation

from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
from PIL import Image
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments'/'cdrp'))
from verify import D,check,arms,grid,runs,stat,paired,delta

P=Path(__file__).resolve().parent
has_images=(D/'examples.npz').is_file()
ink='black'
# Matplotlib's standard first four tab10 colours, shared by all method comparisons.
col=mpl.colormaps['tab10'].colors[:4]
labels=['Base','TopoAE',r'$Q_0$',r'$Q_0+Q_1$']
feat=['Inception-v3','Shared VAE']
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'font.size':7.6,'axes.labelsize':7.9,'axes.titlesize':7.8,'axes.titleweight':'normal',
    'font.weight':'normal','text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,
    'axes.linewidth':.69,'xtick.labelsize':7.,'ytick.labelsize':7.,
    'xtick.color':ink,'ytick.color':ink,'xtick.major.size':2.65,'ytick.major.size':2.65,
    'xtick.major.width':.69,'ytick.major.width':.69,'xtick.major.pad':2,'ytick.major.pad':2,
    'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
    'svg.fonttype':'none','pdf.fonttype':42,'mathtext.fontset':'dejavusans','mathtext.default':'it',
    'svg.hashsalt':'psae-fig4-cdrp-classic','savefig.facecolor':'white','axes.grid':False,
    'image.composite_image':False})
width_mm=183
W=width_mm/25.4*72
H=547
fig=plt.figure(figsize=(W/72,H/72),dpi=300,facecolor='white')
def axes(x,y,w,h):
    return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def text(x,y,s,fs=7.4,ha='center',bold=False,**kw):
    return fig.text(x/W,1-y/H,s,fontsize=fs,va='center',ha=ha,
                    fontweight='bold' if bold else 'normal',**kw)
def letter(x,y,s):
    text(x,y,s,11.25,ha='left',bold=True)

def legend(ax,x,y,handles,names,size=7.6,spacing=1.15,hlen=1.5):
    return ax.legend(handles,names,loc='center',ncol=len(names),bbox_to_anchor=(x/W,1-y/H),
              bbox_transform=fig.transFigure,handlelength=hlen,fontsize=size,
              handletextpad=.47,columnspacing=spacing,labelspacing=.25,borderaxespad=0,borderpad=0)
def method_key(ax,x,y,compact=False):
    pats=[Patch(facecolor=c,edgecolor='k',linewidth=.62) for c in col]
    return legend(ax,x,y,pats,labels,8.45,.77 if compact else 1.5,1.1 if compact else 1.48)

def pseudocolor(x):
    # Identical to the previous plate and overview. This transform is for display only.
    bias=np.array([.035,.098,.054,.070,.065])
    matrix=np.array([[.19,.24,1.30],[.05,1.52,.26],[.50,.74,.51],[1.43,.10,.37],[.73,.25,.07]])
    return np.clip((x-bias)@matrix,0,1)

def a():
    letter(3,8,'a')
    with np.load(D/'examples.npz',allow_pickle=False) as z:
        real=z['real'].astype(np.float64)/255.
        fake=z['generated'].astype(np.float64)/2+.5
        names=z['names'].tolist()
    left=65
    gap=3.5
    gutter=.55
    width=(W-left-4.-4*gap)/5
    unit=(width-2*gutter)/3
    for i,lab in enumerate(['Measured']+labels):
        x0=left+(gap+width)*i
        text(x0+width/2,8.6,lab,8.6 if i>=3 else 8.05)
        for row,name in enumerate(names):
            y=16+(unit+1.1)*row
            if not i:text(left-4,y+unit*.5,name,7.25,ha='right')
            for j in range(3):
                ax=axes(x0+(unit+gutter)*j,y,unit,unit)
                u=real[row,j] if i==0 else fake[i-1,j,row]
                ax.imshow(pseudocolor(u),interpolation='none',aspect='auto',origin='upper')
                ax.set_axis_off()
    assert sum(len(ax.images) for ax in fig.axes)==60

def fixed_runs(method,measure,condition='real'):
    r=runs.loc[(runs.arm==method)&(runs.cfg==3)&(runs.condition==condition)].sort_values('seed')
    assert len(r)==3
    return r[measure].to_numpy()

def bar(ax,x,v,i,width,pt_width):
    mu=v.mean()
    sd=v.std(ddof=1)
    ax.bar(x,mu,width=width,color=col[i],edgecolor='k',lw=.65,
           yerr=sd,error_kw=dict(elinewidth=.7,capsize=min(2.2,.152*pt_width),capthick=.69,ecolor='k',zorder=3),zorder=1)
    # Shift the points sideways only, never the values.
    xx=x+width*np.array([-.302,0,.302])
    ax.scatter(xx,v,s=min(2.6,pt_width*.225)**2,facecolor='black',edgecolor='white',lw=.17,zorder=4)
    lo,hi=ax.get_ylim()
    assert 0<=min(v.min(),mu-sd) and max(v.max(),mu+sd)<hi

def b():
    letter(3,149,'b')
    for j,(measure,name,upper,ticks) in enumerate([('fid','FID',20,[0,5,10,15,20]),
                              ('kid','KID (×1,000)',10,[0,2,4,6,8,10])]):
        ax=axes(29+93*j,158,63,82)
        ax.set(xlim=(-.65,3.65),ylim=(0,upper),ylabel=name)
        ax.set_yticks(ticks)
        ax.set_xticks([])
        for i,k in enumerate(arms):
            bar(ax,i,fixed_runs(k,measure),i,.86,12.6)
        if not j:detached.append(method_key(ax,98,253,True))

def c():
    letter(198,149,'c')
    for j,(m,name,hi,ticks) in enumerate([('1','Top-1 (%)',5,[0,1,2,3,4,5]),
                                       ('5','Top-5 (%)',16,[0,5,10,15])]):
        ax=axes(223+156*j,158,125,82)
        ax.set(xlim=(-.5,1.5),ylim=(0,hi),ylabel=name)
        ax.set_yticks(ticks)
        ax.set_xticks([0,1],feat,fontsize=7.55)
        for h,prefix in enumerate(['inc','lat']):
            for i,k in enumerate(arms):
                bar(ax,h+(i-1.5)*.205,fixed_runs(k,prefix+m),i,.195,12.1)
        if not j:
            joint.append(method_key(ax,264,265))
            ax.add_artist(joint[-1])
            detached.append(method_key(ax,357,265))

def d():
    letter(3,282,'d')
    ax=axes(29,299,226,82)
    ax.set(xlim=(-.48,2.48),ylim=(0,16),ylabel='Inception-v3 Top-5 (%)')
    ax.set_xticks([0,1,2],['Correct','Permuted','Zero'],fontsize=7.65)
    ax.set_yticks([0,5,10,15])
    for j,cond in enumerate(['real','shuffle','null']):
        for i,k in enumerate(arms):
            bar(ax,j+(i-1.5)*.202,fixed_runs(k,'inc5',cond),i,.19,14.5)
    ax.axhline(5*100/96,color='k',ls='--',lw=.75,zorder=2)
    detached.append(method_key(ax,140,284))

def e():
    letter(270,282,'e')
    ax=axes(354,299,153,82)
    ax.set(xlim=(-3,3),ylim=(2.5,-.5),xlabel='Top-5 difference (percentage points)')
    ax.set_xticks(np.arange(-3,4))
    ax.axvline(0,color='0.4',ls='--',lw=.7)
    ax.set_yticks([0,1,2],[r'$Q_0+Q_1$'+' vs '+name for name in labels[:3]],fontsize=8.45)
    ax.tick_params(axis='y',length=0,pad=5)
    ax.spines['left'].set_visible(False)
    handle=[]
    for i,k in enumerate(arms[:3]):
        for j,measure in enumerate(['inc5','lat5']):
            row=paired.loc[(paired.baseline==k)&(paired.metric==measure)].iloc[0]
            mu,lo,hi=row.delta_pp,row.drug_lo,row.drug_hi
            assert -3 < lo < mu < hi < 3
            h=ax.errorbar(mu,i+(j-.5)*.34,xerr=[[mu-lo],[hi-mu]],fmt=['s','o'][j],ms=4,
                          color='black',mfc=['black','white'][j],mew=.75,capsize=2,elinewidth=.74,zorder=3)
            if i==0:handle.append(h[0])
    legend(ax,420,284,handle,feat,7.7,1.35,1)

def cfg_axis(ax):
    ax.set(xlim=(.55,12.45),xlabel='CFG scale')
    ax.set_xticks([1,3,5,7,9,12])
    ax.axvline(3,color='0.48',lw=.66,ls='--',zorder=.8)
    for name in ['top','right']:
        ax.spines[name].set_visible(True)
        ax.spines[name].set_linewidth(.6)

def f():
    letter(3,418,'f')
    for h,pair in enumerate([(0,1),(2,3)]):
        left=29+146*h
        ax=axes(left,437,133,84)
        cfg_axis(ax)
        ax.set_ylim(8,16.5)
        ax.set_yticks([8,10,12,14,16])
        if h:ax.tick_params(labelleft=False)
        else:ax.set_ylabel('Inception-v3 Top-5 (%)')
        handles=[]
        for j,i in enumerate(pair):
            row=stat.xs((arms[i],'real'),level=('arm','condition')).sort_index()
            assert np.array_equal(row.index,grid)
            mu=row.inc5.to_numpy()
            sd=row.inc5_sd.to_numpy()
            assert (mu-sd>8).all() and (mu+sd<16.5).all()
            # Dodge error bars in points only. All observations remain on the shared CFG grid.
            shift=ScaledTranslation((-1.12 if j==0 else 1.12)/72,0,fig.dpi_scale_trans)
            ax.errorbar(grid,mu,yerr=sd,fmt='none',ecolor=col[i],capsize=.82,capthick=.51,
                        elinewidth=.53,transform=ax.transData+shift,zorder=1)
            line,=ax.plot(grid,mu,marker=['o','s'][j],ms=2.5,mew=.48,
                          color=col[i],lw=.88,transform=ax.transData+shift,zorder=2)
            handles.append(line)
        legend(ax,left+66.5,422,handles,[labels[i] for i in pair],8.5,1.24,1.78)

def g():
    letter(320,418,'g')
    ax=axes(354,437,153,84)
    cfg_axis(ax)
    ax.set(ylim=(-2.5,4.7),ylabel=r'$Q_0+Q_1$ vs $Q_0$'+'\nΔ Top-5 (pp)')
    ax.yaxis.label.set_fontsize(8.45)
    ax.set_yticks([-2,0,2,4])
    ax.axhline(0,color='0.5',lw=.63)
    handles=[]
    seed_colors=['teal','chocolate','tab:purple']
    for i in range(3):
        v=delta['seed_'+str(i)]
        assert (v>-2.5).all() and (v<4.7).all()
        h,=ax.plot(grid,v,color=seed_colors[i],ls=['-','--','-.'][i],lw=.78,
                   marker=['o','^','s'][i],ms=2.85,mew=.62,mfc='white' if i==1 else seed_colors[i])
        handles.append(h)
    legend(ax,429,422,handles,['Seed 0','Seed 1','Seed 2'],7.65,1.12,1.58)


joint=[]
detached=[]
def render(args):
    check()
    groups={}
    limits={'a':(0,0,W,138),'b':(0,140,195,265),'c':(195,140,W,275),
            'd':(0,273,265,403),'e':(267,273,W,410),'f':(0,409,317,H),'g':(313,409,W,H)}
    if not has_images:
        print('Rendering panels b-g. External cell crops for panel a were not supplied.')
        limits.pop('a')
    for label,fn in zip('abcdefg',[a,b,c,d,e,f,g]):
        if label=='a' and not has_images:continue
        before=set(fig.axes+fig.texts)
        fn()
        groups[label]=[el for el in fig.axes+fig.texts if el not in before]
        for i,el in enumerate(groups[label]):
            el.set_gid(f'panel_{label}_{i}')
    for item in detached:item.set_visible(False)
    crop={} if has_images else {'bbox_inches':Bbox.from_extents(0,0,W/72,(H-139)/72)}
    fig.savefig(P/'Fig4.png',dpi=380,**crop)
    with Image.open(P/'Fig4.png') as src:
        src.thumbnail((1340,1740),Image.Resampling.LANCZOS)
        src.save(P/'preview.png')
    if args.preview:return
    fig.savefig(P/'Fig4.pdf',**crop,dpi=600,metadata={'Title':'Compound retrieval from expression-conditioned cell images'})
    fig.savefig(P/'Fig4.svg',**crop,dpi=600)
    fig.savefig(P/'Fig4.tiff',**crop,dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    if args.panels:
        for item in joint:item.set_visible(False)
        for item in detached:item.set_visible(True)
        folder=P/'panels'
        folder.mkdir(exist_ok=True)
        for key,(x1,y1,x2,y2) in limits.items():
            for k,items in groups.items():
                for artist in items:artist.set_visible(k==key)
            bounds=Bbox.from_extents(x1/72,(H-y2)/72,x2/72,(H-y1)/72)
            for ext in ('pdf','svg'):
                fig.savefig(folder/f'Fig4{key}.{ext}',bbox_inches=bounds,dpi=600)
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--panels',action='store_true')
    render(parser.parse_args())
