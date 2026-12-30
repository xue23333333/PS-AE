"""PS-AE Fig. 2. Paired geometry, signed heat kernels, a deformation and two stability examples.
Usage: python draw_fig2.py --panels
No fitted model or fabricated measurements. The archived numerical examples are in data/.
"""
import argparse
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.linalg import expm, solve
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.sparse.csgraph import minimum_spanning_tree
from PIL import Image
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
from matplotlib.transforms import Bbox
from matplotlib.ticker import NullLocator

OUT=Path(__file__).resolve().parent
def load(name):
    return np.loadtxt(OUT/'data'/(name+'.csv'),delimiter=',',skiprows=1)


# Matplotlib tab10 line colours and a shared zero-centred, signed colour scale.
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'font.size':7.6,'axes.labelsize':7.9,'axes.titlesize':8.4,'axes.titleweight':'normal',
    'font.weight':'normal','text.color':'black','axes.labelcolor':'black','axes.edgecolor':'black',
    'axes.linewidth':.69,'xtick.labelsize':7.,'ytick.labelsize':7.,
    'xtick.color':'black','ytick.color':'black','xtick.major.size':2.65,'ytick.major.size':2.65,
    'xtick.major.width':.69,'ytick.major.width':.69,'xtick.major.pad':2,'ytick.major.pad':2,
    'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42,'mathtext.fontset':'dejavusans',
    'mathtext.default':'it','svg.hashsalt':'psae-fig2-classic-v6','savefig.facecolor':'white',
    'axes.grid':False,'axes.axisbelow':True,'axes.unicode_minus':True})
width_mm=183
W=width_mm/25.4*72
H=455
fig=plt.figure(figsize=(W/72,H/72),dpi=300,facecolor='white')
def axes(x,y,w,h):
    return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def text(x,y,s,fs=7.7,ha='center',bold=False,**kw):
    return fig.text(x/W,1-y/H,s,fontsize=fs,va='center',ha=ha,
                    fontweight='bold' if bold else 'normal',**kw)
def letter(l,x,y):
    text(x,y,l,11.25,ha='left',bold=True)
blue='tab:blue'
orange='tab:orange'
corners=[load(n) for n in ('square','rhombus','shifted_B')]
kernels=[load(n) for n in ('edge_X','edge_Z','edge_B')]
cases=load('panel_b')
loss=cases[:,-1].reshape(3,5).mean(axis=1)
sweep=load('angle')
sampling=load('vertex_sampling')
red=load('edge_reduction')
edges=[(0,1),(0,3),(1,2),(2,3)]
names=['AB','AD','BC','CD']

# Each heat map sits below its geometry. Both deformations start at the square.
centres=[92.,250.5,409.]
def normalized(arr):
    raw=cdist(arr,arr)
    return raw/np.sqrt((raw**2).sum()/132+1.e-8)

def verify():
    assert all(a.shape==(12,3) for a in corners)
    assert np.allclose(corners[0][1],[.5,-.5,0])
    assert np.allclose(corners[2][1],[.25,-.25,-.1])
    assert np.allclose(corners[2][[0,2,3]],corners[0][[0,2,3]])
    assert np.array_equal(cases[:,0],np.repeat(np.arange(3),5))
    tau=np.quantile(minimum_spanning_tree(normalized(corners[0])).data,[.1,.3,.5,.7,.9])
    assert np.allclose(tau,cases[:5,3],atol=1.e-12,rtol=0)
    eps=tau[0]
    assert np.allclose(cases[:,3],eps,rtol=0,atol=1.e-12)
    err=[]
    for k,(arr,h) in enumerate(zip(corners,kernels)):
        d=normalized(arr)
        actual=[(i,j) for i,j in combinations(range(4),2) if d[i,j]<=eps+1e-12]
        assert actual==sorted(edges+([(1,3)] if k==1 else []))
        assert np.allclose(cases[5*k:5*k+5,-2],int(k!=1))
        assert np.allclose(cases[5*k,5:7],[np.linalg.norm(arr[0]-arr[1]),np.linalg.norm(arr[1]-arr[2])])
        weights=np.maximum(1e-6,expit((eps-d)/.05))
        adj=np.zeros((4,4))
        C=np.zeros_like(adj)
        for i,j in edges: adj[i,j]=adj[j,i]=weights[i,j]
        deg=adj.sum(axis=0)
        for j,(a,b) in enumerate(edges):
            C[a,j]=-np.sqrt(weights[a,b]/deg[a])
            C[b,j]=np.sqrt(weights[a,b]/deg[b])
        err.append(np.max(abs(h-expm(-C.T@C))))
        rel=np.linalg.norm(h-kernels[0],'fro')**2/(np.linalg.norm(kernels[0],'fro')**2+1e-8)
        assert np.allclose(cases[5*k:5*k+5,-1],rel,atol=1.e-12,rtol=0)
        assert h.shape==(4,4) and h.min()>-.25 and h.max()<.55
    assert max(err)<1e-12 and loss[0]==loss[1]==0 and loss[2]>0
    print('Maximum heat matrix error',max(err))
    assert sweep.shape==(181,5) and np.allclose(sweep[:,1],2*np.sin(np.deg2rad(sweep[:,0])/2))
    assert np.array_equal(sweep[:,4],sweep[:,0]>60) and np.all(sweep[:,3]==0)
    # Independent Q0 check over all 181 angles. Include all eight non-landmarks.
    vh=[]
    for a in sweep[:,0]:
        u=np.array([1.,0.,0.]); v=np.array([np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a)),0.])
        pts=np.vstack((np.array([-u-v,u-v,u+v,v-u])*.5,corners[0][4:]))
        weights=np.maximum(1e-6,expit((eps-normalized(pts))/.05))
        np.fill_diagonal(weights,0.)
        L=np.diag(weights.sum(axis=1))-weights
        S=L[:4,:4]-L[:4,4:]@solve(L[4:,4:],L[4:,:4],assume_a='pos')
        vh.append(expm(-S))
    v0=vh[-1]
    vloss=((np.stack(vh)-v0)**2).sum(axis=(1,2))/((v0**2).sum()+1e-8)
    print('Maximum vertex loss error',max(abs(sweep[:,2]-vloss)))
    assert max(abs(sweep[:,2]-vloss))<1e-11
    draws=load('vertex_draws')
    assert draws.shape==(2500,4) and sampling.shape==(5,5)
    diffs=[]
    for row in sampling:
        group=draws[draws[:,0]==row[0],2:]
        assert group.shape==(500,2)
        diffs.extend(abs(row[1:]-np.r_[group.mean(0),group.std(0,ddof=1)/np.sqrt(500)]))
    assert max(diffs)<1e-11 and (sampling[:,1:3]>sampling[:,3:5]).all()
    print('Maximum sampling summary error',max(diffs))
    assert red.shape==(2001,4) and np.array_equal(red[:,1],red[:,0]==0)
    assert np.allclose(red[:,2:],[.01,.1]/(red[:,0,None]+[.01,.1]),rtol=0,atol=1e-12)
    assert (red[:,0]<=.2).sum()==401


def coord(k):
    vals=corners[k][1]
    return '('+', '.join(f'{x:.2f}'.replace('-','−') if abs(x)>1e-9 else '0.00' for x in vals)+')'

def panel_a():
    letter('a',3,8)
    titles=['Square','Rhombus','Displaced B']
    for k,cx in enumerate(centres):
        w,h=136,93
        ax=axes(cx-w/2,18,w,h)
        ylimit=1.08*h/w
        ax.set(xlim=(-1.08,1.08),ylim=(-ylimit,ylimit),aspect='equal')
        ax.set_xticks([-1,-.5,0,.5,1],['−1','−0.5','0','0.5','1'])
        ax.set_yticks([-.5,0,.5],['−0.5','0','0.5'])
        ax.tick_params(length=2.2,width=.57,labelsize=6.6,pad=1.8)
        ax.set_title(titles[k]+r' ($\beta_1=%d$)'%int(cases[k*5,-2]),pad=4.5,fontsize=8.65)
        xy=corners[k][:4,:2]
        a,b,c,d=xy
        if k==1:
            ax.fill(*xy.T,facecolor='tab:blue',alpha=.21,edgecolor='none',zorder=0)
            ax.plot(*np.vstack((b,d)).T,color='tab:orange',lw=1.18,ls='--',zorder=2)
            ax.add_patch(Arc(a,.46,.46,theta1=0,theta2=45,edgecolor='k',lw=.58))
            ax.text(*(a+[.46,.166]),'45°',ha='center',va='center',fontsize=7.5)
        if k==0:
            ax.plot(*(a+np.array([[0,.123],[.123,.123],[.123,0]])).T,color='black',lw=.58)
            ax.text(*(a+[.315,.2]),'90°',ha='center',va='center',fontsize=7.5)
        if k==2:
            old=corners[0][1,:2]
            ax.plot(*np.vstack((a,old,c)).T,ls='--',color='.5',lw=.73,zorder=1)
            ax.plot(*old,'o',mfc='white',mec='0.32',mew=.75,ms=4.3,zorder=3)
            ax.annotate('B',old,xytext=(5,-5),textcoords='offset points',va='center',ha='center')
            ax.annotate('',xy=b,xytext=old,arrowprops=dict(arrowstyle='-|>',lw=.72,color='black',
                 shrinkA=3.15,shrinkB=3.35,mutation_scale=6.6))
        ax.plot(*xy[[0,1,2,3,0]].T,color='black',lw=1.,zorder=2)
        for j,(pos,off) in enumerate(zip(xy,[(-6,-5),(6,-5),(6,5),(-6,5)])):
            moved=k==2 and j==1
            ax.plot(*pos,marker='o',mec='black',mew=.55,ms=5.2,mfc=orange if moved else blue,zorder=4)
            ax.annotate('B′' if moved else 'ABCD'[j],pos,xytext=(-6,6) if moved else off,
                        textcoords='offset points',ha='center',va='center',fontsize=7.65)
        lab='BD ≈ %.3f'%np.linalg.norm(corners[k][1]-corners[k][3]) if k==1 else ('B′ = ' if k==2 else 'B = ')+coord(k)
        ax.set_xlabel(lab,fontsize=7.7,labelpad=2.6)

def panel_b():
    letter('b',3,148)
    norm=mpl.colors.Normalize(-.55,.55)
    cm=mpl.colormaps['RdBu_r']
    top=156
    w=115
    for k,cx in enumerate(centres):
        ax=axes(cx-w*.5,top,w,w)
        mat=kernels[k]
        mesh=ax.pcolormesh(np.arange(5),np.arange(5),mat,shading='flat',edgecolors='white',
                           linewidth=.5,cmap=cm,norm=norm,antialiased=False)
        ax.set(xlim=(0,4),ylim=(4,0))
        ax.set_xticks(np.arange(4)+.5,names,fontsize=7.45)
        ax.set_yticks(np.arange(4)+.5,names,fontsize=7.45)
        ax.xaxis.tick_top()
        ax.tick_params(length=0,pad=3)
        ax.spines[:].set_visible(False)
        for i,j in np.ndindex(mat.shape):
            val=mat[i,j]
            ax.text(j+.5,i+.5,('%.3f'%val).replace('-','−'),ha='center',va='center',fontsize=7.65,
                color='white' if abs(val)>.33 else 'black')
        ax.set_xlabel(r'$\mathcal{L}_1$ = '+('0' if loss[k]==0 else '%.5f'%loss[k]),fontsize=8.8,labelpad=4)
    ca=axes(477,top,6,w)
    cb=fig.colorbar(mesh,cax=ca,ticks=[-.50,-.25,0,.25,.50])
    cb.ax.set_yticklabels(['−0.50','−0.25','0','0.25','0.50'])
    cb.outline.set_linewidth(.5)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    cb.solids.set_linewidth(.45)

def top_key(ax):
    ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.047),columnspacing=1.,
              fontsize=8.5,handlelength=1.7,handletextpad=.4,borderpad=0,borderaxespad=0)

def panel_c():
    letter('c',3,301)
    count=axes(34,320,127,25)
    count.set(xlim=(90,45),ylim=(-.38,1.38))
    count.set_yticks([0,1])
    count.set_ylabel(r'$\beta_1$',fontsize=8.55,rotation=0,labelpad=6,va='center')
    count.set_xticks([])
    # BD enters at equality. The resulting complex already has beta_1 = 0 at 60 degrees.
    sel=sweep[:,4]==1
    boundary=sweep[~sel,0].max()
    assert boundary==60 and sweep[sel,0].min()==60.25
    count.axvline(boundary,color='0.48',lw=.75,ls=':')
    count.plot(np.r_[boundary,sweep[sel,0]],np.r_[1,sweep[sel,4]],color='tab:green',lw=1.12)
    count.plot(sweep[~sel,0],sweep[~sel,4],color='tab:green',lw=1.12)
    count.plot(boundary,1,'o',ms=3.85,mfc='white',mec='tab:green',mew=.83)
    count.plot(boundary,0,'o',ms=3.85,mfc='tab:green',mec='tab:green',mew=.83)
    ax=axes(34,349,127,79)
    ax.plot(sweep[:,0],sweep[:,2],color=blue,lw=1.2,label=r'Vertex $\mathcal{L}_0$')
    ax.plot(sweep[:,0],sweep[:,3],color=orange,lw=1.2,ls='--',label=r'Edge $\mathcal{L}_1$')
    ax.axvline(60,color='0.42',ls=':',lw=.85,zorder=0)
    ax.set(xlim=(90,45),ylim=(-.0016,.0326),ylabel='Relative heat loss',xlabel='Angle at A (°)')
    ax.set_xticks([90,75,60,45])
    ax.set_yticks([0,.01,.02,.03],['0','0.01','0.02','0.03'])
    ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.43),columnspacing=1.,
              fontsize=8.5,handlelength=1.7,handletextpad=.4,borderpad=0,borderaxespad=0)

def panel_d():
    letter('d',172,301)
    ax=axes(208,320,124,108)
    ax.set_xscale('log',base=2)
    ax.set_yscale('log',base=10)
    ax.set(xlim=(13.8,297),ylim=(.01,2.),ylabel='Frobenius distance')
    ax.set_xlabel(r'Sample size, $m$',fontsize=8.5,labelpad=2.7)
    ax.set_xticks(sampling[:,0],[str(int(x)) for x in sampling[:,0]])
    ax.set_yticks([.01,.03,.1,.3,1,2],['0.01','0.03','0.1','0.3','1','2'])
    ax.yaxis.set_minor_locator(NullLocator())
    # The sample time stays 1/m. CSV columns 2 and 1 are the reference times 1/m and 1/512.
    for j,c,mk,lab in [(2,blue,'s',r'$t_R=1/m$'),(1,orange,'o',r'$t_R=1/512$')]:
        ax.errorbar(sampling[:,0],sampling[:,j],yerr=sampling[:,j+2],color=c,marker=mk,lw=1.08,
                    ms=4.1,markeredgewidth=.55,elinewidth=.62,capsize=1.1,label=lab)
    top_key(ax)

def panel_e():
    letter('e',344,301)
    ax=axes(379,320,129,108)
    raw=red[red[:,0]<=.2]
    ax.set_title(r'$M=vv^\mathsf{T},\ v=(1,\sqrt{\epsilon})^\mathsf{T}$',fontsize=8.65,pad=6.25)
    ax.set(xlim=(-.007,.203),ylim=(-.063,1.065),ylabel='Schur complement')
    ax.set_xlabel(r'Interior entry, $\epsilon$',fontsize=8.45,labelpad=2.7)
    ax.set_xticks([0,.05,.10,.15,.20],['0','0.05','0.10','0.15','0.20'])
    ax.set_yticks([0,.25,.5,.75,1],['0','0.25','0.50','0.75','1'])
    # The isolated value at epsilon = 0 is drawn separately from the positive branch.
    ax.plot([0,.2],[0,0],ls='--',color='k',lw=1.04,label='Exact')
    for j,c,t in [(2,blue,'0.01'),(3,orange,'0.1')]:
        ax.plot(raw[:,0],raw[:,j],color=c,lw=1.15,label=r'$\lambda='+t+'$')
    ax.plot(0,1,marker='o',ms=4.6,mfc='k',mec='k',mew=.5,zorder=5)
    ax.plot(0,0,marker='o',ms=4.6,mfc='white',mec='k',mew=.86,zorder=5)
    ax.legend(loc='upper right',fontsize=7.65,handlelength=1.8,handletextpad=.5,labelspacing=.35,borderaxespad=.32)

def render(args):
    verify()
    groups={}
    limits={'a':(0,0,W,138),'b':(0,139,W,292),'c':(0,293,170,H),
            'd':(170,293,342,H),'e':(342,293,W,H)}
    for tag,fn in zip('abcde',[panel_a,panel_b,panel_c,panel_d,panel_e]):
        before=set(fig.axes+fig.texts)
        fn()
        groups[tag]=[item for item in fig.axes+fig.texts if item not in before]
        for j,art in enumerate(groups[tag]):
            art.set_gid('panel_%s_%04d'%(tag,j))
    fig.savefig(OUT/'Fig2.png',dpi=400)
    with Image.open(OUT/'Fig2.png') as src:
        src.thumbnail((1340,1600),Image.Resampling.LANCZOS)
        src.save(OUT/'preview.png')
    if args.preview:return
    fig.savefig(OUT/'Fig2.pdf',dpi=600,metadata={'Title':'Deformations, heat kernels and stability'})
    fig.savefig(OUT/'Fig2.svg',dpi=600)
    fig.savefig(OUT/'Fig2.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    if args.panels:
        folder=OUT/'panels'
        folder.mkdir(exist_ok=True)
        for tag,(x1,y1,x2,y2) in limits.items():
            for k,objects in groups.items():
                for art in objects:art.set_visible(k==tag)
            box=Bbox.from_extents(x1/72,(H-y2)/72,x2/72,(H-y1)/72)
            for ext in ('pdf','svg'):
                fig.savefig(folder/f'Fig2{tag}.{ext}',bbox_inches=box,dpi=600)
    plt.close(fig)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panels',action='store_true')
    parser.add_argument('--preview',action='store_true')
    render(parser.parse_args())
