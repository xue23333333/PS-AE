"""Figure 1. PS-AE training, shared coordinates, heat kernels and two applications.
Methods illustration. See source notes for schematic elements and actual inputs.
Demo data for conceptual geometry only: a, b–d and f noise.
Measured profiles and cell images are read from separate verified source arrays.
"""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Polygon,FancyBboxPatch,Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap,to_rgb
from PIL import Image
from scipy.linalg import expm
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree

P=Path(__file__).resolve().parent/'data'
OUT=P.parent
D=np.load(P/'kernels.npz')
PB=np.load(P/'pbmc.npz')
has_images=all((P/f).exists() for f in ('cdrp.npz', 'train_cell.npz'))
if has_images:
    CP=np.load(P/'cdrp.npz')

import xml.etree.ElementTree as ET
from contextlib import contextmanager
from matplotlib.transforms import Bbox

mpl.rcParams.update({
    'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'font.size':7.5,'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans',
    'pdf.compression':7,'savefig.facecolor':'white','svg.hashsalt':'PSAE-Fig1-traditional',
    'axes.linewidth':.55,'legend.frameon':False,'lines.solid_capstyle':'butt',
    'image.composite_image':False, 'lines.solid_joinstyle':'miter'
})
width_mm=183
W,H=width_mm*72/25.4,(590. if has_images else 428.)
C=W/2
fig=plt.figure(figsize=(width_mm/25.4,H/72),facecolor='white',dpi=300)
ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
ax.set_axis_off()
ink='#0b0b0b'
white='#ffffff'
blue='#1f77b4'
orange='#ff7f0e'
gray='#b6bbc0'
slate='#566570'
aqua='#db6761'
violet='#457bb7'
pcmap=mpl.colormaps['RdBu_r']
@contextmanager
def unit(name):
    """Tag native artists as a moveable component within a panel."""
    prev=set(ax.get_children())
    yield
    for a in ax.get_children():
        if a not in prev and not hasattr(a,'fig1_unit'):
            a.fig1_unit=name
def blend(a,b,f):
    return tuple(np.array(to_rgb(a))*(1-f)+np.array(to_rgb(b))*f)
def txt(x,y,s,fs=7.35,c=ink,b=False,ha='center',**kwargs):
    return ax.text(x,y,s,fontsize=fs,color=c,fontweight='bold' if b else 'normal',ha=ha,
                   va='center',zorder=12,**kwargs)
def line(pts,c=ink,w=.8,z=3,**kw):
    xp,yp=zip(*pts)
    ax.add_line(Line2D(xp,yp,color=c,linewidth=w,solid_joinstyle='miter',zorder=z,**kw))
def rect(x,y,w,h,fc='none',ec='none',lw=.6,r=0,z=2,**kw):
    args=dict(facecolor=fc,edgecolor=ec,linewidth=lw,zorder=z,**kw)
    if r: pat=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',**args)
    else: pat=Rectangle((x,y),w,h,**args)
    ax.add_patch(pat)
def poly(pts,fc,ec='none',lw=.6,z=3,**kw):
    ax.add_patch(Polygon(pts,closed=True,edgecolor=ec,facecolor=fc,linewidth=lw,joinstyle=kw.pop('joinstyle','miter'),zorder=z,**kw))
def dot(x,y,r,fc,ec='none',lw=.6,z=5):
    ax.add_patch(Circle((x,y),r,facecolor=fc,edgecolor=ec,linewidth=lw,zorder=z))
def head(a,b,c=ink,s=3.65,z=6):
    e=np.subtract(b,a).astype(float);e/=np.linalg.norm(e)
    n=np.array([-e[1],e[0]])
    poly([b,b-s*e+s*.4*n,b-s*e-s*.4*n],c,z=z)
def flow(pts,c=ink,w=.68,s=4.0,z=5,both=False,**kw):
    path=np.array(pts,dtype=float)
    seg=path[-1]-path[-2];seg/=np.linalg.norm(seg)
    head(path[-2],path[-1],c,s,z+1)
    path[-1]-=seg*(s*.80)
    if both:
        head(path[1],path[0],c,s,z+1)
        seg=path[0]-path[1];seg/=np.linalg.norm(seg)
        path[0]-=seg*(s*.8)
    line(path,c,w,z,**kw)
def arr(x1,y1,x2,y2,**kwargs):
    flow([(x1,y1),(x2,y2)],**kwargs)
def draw_image(x,y,w,h,d,interp='nearest',z=5):
    colors=np.clip(d,0.,1.)
    # Keep sampled values as individually editable vector tiles.
    if interp=='nearest':
        ny,nx=colors.shape[:2]
        ax.pcolormesh(np.linspace(x,x+w,nx+1),np.linspace(y,y+h,ny+1),colors,
                      shading='flat',edgecolors='none',antialiased=False,rasterized=False,zorder=z)
    else:
        # Keep native 128 x 128 pixels in the vector masters.
        ax.imshow(colors,extent=(x,x+w,y+h,y),interpolation='none',aspect='auto',zorder=z)

PC=np.load(P/'pbmc_projection.npz')
if has_images:
    TRAIN=np.load(P/'train_cell.npz')
def verify():
    assert np.array_equal(D['landmarks'], np.arange(5))
    assert np.array_equal(D['edges'],[[0,1],[0,4],[1,2],[2,3],[3,4]])
    adj=norm_dist(D['X'])
    assert np.allclose(D['eps'],np.quantile(minimum_spanning_tree(adj).data,[.3,.7,.9]),atol=2e-6)
    for s,ep in enumerate(D['eps']):
        es={tuple(row) for row in D['E'+str(s)]}
        assert es=={(i,j) for i in range(19) for j in range(i+1,19) if adj[i,j]<=ep+1.e-6}
        ts={tuple(row) for row in D['T'+str(s)]}
        assert ts=={(i,j,k) for i,j in es for k in range(j+1,19) if (i,k) in es and (j,k) in es}
    err=[]
    for q in '01':
        for tag in 'XZ':
            M=D['H'+q+tag]
            err.append(abs(expm(-D['L'+q+tag].astype(float))-M).max())
            assert np.allclose(M,M.T,atol=1e-6) and M.shape==(5,5)
            assert (.14 if q=='0' else -.2)<=M.min() and M.max()<=(.28 if q=='0' else 1.)
    assert max(err)<1e-6
    for k in ('atac','rna','mapped'):
        assert PC[k].shape==(10412,2) and np.isfinite(PC[k]).all()
    if not has_images:
        print('Rendering panels a-e. External cell crops for panel f were not supplied.')
        return
    assert TRAIN['cell'].shape==(128,128,5) and int(TRAIN['row'])==50349
    assert CP['expression'].shape==(977,) and CP['compound']!=TRAIN['compound']
    assert CP['real'].shape==CP['generated'].shape==(3,128,128,5)
    print("All source checks passed. Max heat kernel error: %.3g" % max(err))
def norm_dist(points):
    d=cdist(points,points)
    return d/np.sqrt((d**2).sum()/(len(d)*(len(d)-1))+1e-8)

def section(lab,x,y,name=''):
    txt(x,y,lab,11.25,ink,True,'left')
    if name: txt(x+14,y+.4,name,8.55,ink,False,'left')

def wedge(x,y,w,h,label='',decode=False,fs=8,depth=3.4):
    # Orthographic vector frusta, with one common oblique extrusion.
    col='#fcb875' if decode else '#91bbdd'
    face=blend(col,white,.24)
    l,r=(.28,.5) if decode else (.5,.28)
    d=np.array([depth,-depth*.72])
    v=np.array([x,y])-d/2+np.array([[-w/2,-l*h],[w/2,-r*h],[w/2,r*h],[-w/2,l*h]])
    a,b,c,e=v
    edge=blend(col,ink,.73)
    poly([a,a+d,b+d,b],blend(col,white,.56),edge,.57,4)
    poly([b,b+d,c+d,c],blend(col,ink,.12),edge,.57,4)
    poly(v,face,edge,.57,4)
    if label: txt(x-d[0]/2,y-d[1]/2,label,fs)

def manifold(cx,cy,stage):
    rng=np.random.default_rng(142)
    count=1570
    u,v=rng.uniform(0,1,(2,count))
    cmap=LinearSegmentedColormap.from_list('manifold',
        ['#493591','#405ab0','#2588bc','#079eab','#55bfa0','#e6ba58','#ed7c4c','#c63756'])
    if stage==1:
        x=u+.18*(v-.5)+.013*np.sin(6*v)
        y=.64*(v-.5)-.23*(u-.5)+.026*np.sin(u*7.)
        depth=v
    else:
        theta=.77*np.pi+3.45*np.pi*u
        if stage==2:theta=theta+.09*np.cos(11*u)+.033*v
        rad=2.6+9.8*u
        xx=rad*np.cos(theta);yy=rad*np.sin(theta)
        z=(v-.5)*14.
        x=xx*.92+z*.39
        y=-yy*.976+(.39*xx-.92*z)*.218
        depth=(.39*xx-.92*z)*.976+yy*.218
        if stage==2:
            x+=.35*np.sin(5*v)
            y+=.26*np.sin(u*12)
    order=np.argsort(depth)
    width,height=(68,45) if stage==1 else (82,56)
    x=(x-(x.max()+x.min())/2)*width/np.ptp(x)+cx
    y=(y-(y.max()+y.min())/2)*height/np.ptp(y)+cy
    cols=cmap(u)
    if stage!=1:
        f=.37*(1-(depth-depth.min())/np.ptp(depth))**1.3
        cols[:,:3]=cols[:,:3]*(1-f[:,None])+f[:,None]
    ax.scatter(x[order],y[order],s=2.02 if stage!=1 else 2.08,c=cols[order],edgecolors='none',zorder=4)


def a_panel():
    section('a',3,10,'PS-AE')
    xs=[56,C,W-56]
    y=61
    for j,(x,lab) in enumerate(zip(xs,[r'Input  $X$',r'Latent space  $Z$',r'Reconstruction  $\hat{X}$'])):
        with unit(('Input manifold','Latent manifold','Reconstructed manifold')[j]):
            txt(x,24.5,lab,8.4)
            manifold(x,y,j)
    with unit('Reconstruction'):
        for x,to in [(56,C-44),(W-56,C+44)]:
            flow([(x,17),(x,10),(to,10)],w=.65,s=3.8)
        txt(C,10,'Reconstruction loss',8.25)
    with unit('Encoder'):
        wedge(157,y,58,43,'Encoder',fs=8.3,depth=5.6)
    with unit('Decoder'):
        wedge(W-157,y,58,43,'Decoder',True,fs=8.3,depth=5.6)
    for x1,x2 in [(101,121),(193,220),(W-220,W-193),(W-121,W-101)]:
        arr(x1,y,x2,y,s=4.4,w=.79)
    with unit('Spectral loss'):
        flow([(56,94),(56,104),(113,104)],w=.7,s=4)
        flow([(C,89),(C,104),(201,104)],w=.7,s=4)
        txt(157,104,r'Spectral loss  $\mathcal{L}_{\mathrm{top}}$',8.9)
    txt(388,104,r'$\mathcal{L}=\mathcal{L}_{\mathrm{base}}+\lambda_{\mathrm{top}}\,(\mathcal{L}_0+\alpha_1\mathcal{L}_1)$',10.5)

def filtration(x,y,tag,s):
    points=D[tag]
    xy=points*8.65+[x,y]
    d=norm_dist(points)
    soft=np.maximum(1e-6,1/(1+np.exp((d-D['eps'][s])/.05)))
    for idx in D['T'+str(s)]:
        poly(xy[idx],'#bed8eb',z=1)
    for i,j in D['E'+str(s)]:
        line(xy[[i,j]],'#24384a',.26+.70*soft[i,j],z=2)
    for k,(xx,yy) in enumerate(xy):
        if k<5: dot(xx,yy,2.57,blue,ink,.35)
        else: dot(xx,yy,1.63,gray,'#4d555a',.26)

def b_panel():
    section('b',3,130,r'Shared filtration for $Q_1$')
    for s,(x,k) in enumerate(zip((52,112.5,173),(2,4,5))):
        with unit('Filtration at epsilon %d'%k):
            txt(x,151,r'$\varepsilon_{%d}$'%k,9.4)
            filtration(x,181,'X',s)
            filtration(x,249,'Z',s)
    txt(11.8,181,r'$X$',9.45)
    txt(11.8,249,r'$Z$',9.45)
    for x in (52,112.5):
        arr(x+11,151,x+50,151,w=.57,s=3.4)
    with unit('Simplices key'):
        dot(11,289,2.57,blue,ink,.35)
        txt(17,289,'Landmark',7.1,ha='left')
        dot(70,289,1.78,gray,'#4d555a',.3)
        txt(76,289,'Other sample',7.1,ha='left')
        poly([(141,292),(144.5,285.9),(148,292)],'#bed8eb','#24384a',.52)
        txt(152,289,'Triangle',7.1,ha='left')

vc=mpl.colormaps['YlGnBu']
ec=mpl.colormaps['RdBu_r']
def hcolor(v,q):
    # Linear value axes. Each signed half of the diverging palette ends at white at zero.
    if q:
        return ec(.5+float(v)*(.50 if v>=0 else 2.5))
    return vc((v-.14)/.14)

def draw_edge(a,b,fc,src=False):
    e=(b-a)/np.linalg.norm(b-a)
    n=np.array([-e[1],e[0]])
    l=a+(6.15 if src else 5.25)*e
    r=b-(6.15 if src else 5.25)*e
    k=r-e*4.1
    p=[l-n*1.35,k-n*1.35,k-n*2.75,r,k+n*2.75,k+n*1.35,l+n*1.35]
    if src:
        poly(p,fc,ink,1.72,2,joinstyle='round')
        poly(p,fc,white,.82,3,joinstyle='round')
    else:poly(p,fc,'#363636',.36,3)
def network(x,y,tag,q):
    pts=D[tag][:5]*20.9+[x,y+1.2]
    col=D[f'H{q}{tag}'][:,0]
    if not q:
        weights=-D['L0'+tag]
        for i in range(5):
            for j in range(i+1,5):
                line(pts[[i,j]],blend('#c9c9c9','#303030',min(1,weights[i,j])),.35+.67*weights[i,j])
    else:
        for k,(a,b) in enumerate(D['edges']):
            draw_edge(pts[a],pts[b],hcolor(col[k],1),k==0)
    for i,((xx,yy),v) in enumerate(zip(pts,col)):
        if not q:
            if not i: dot(xx,yy,6.55,white,ink,.69)
            dot(xx,yy,5.3,hcolor(v,0),ink,.33)
        else:
            dot(xx,yy,4.5,white,ink,.5)
        txt(xx,yy+.1,chr(65+i),6.45,white if not q and v>.218 else ink)

def matrix(x,y,q,tag):
    mat=D[f'H{q}{tag}']
    w=8.15
    left=x-2.5*w
    top=y-2.5*w
    for i in range(5):
        for j in range(5):
            rect(left+j*w,top+i*w,w,w,hcolor(mat[i,j],q),white,.3)
    for color,lw in [(white,1.5),(ink,.7)]:
        rect(left,top,w,5*w,'none',color,lw,z=6)
def scale_bar(q,x,y):
    v0,v1=(-.2,1.) if q else (.14,.28)
    width=100
    for j in range(144):
        rect(x+width*j/144,y-2.35,width*(144-j)/144,4.7,hcolor(v0+(v1-v0)*j/143,q))
    rect(x,y-2.35,width,4.7,'none',ink,.45,z=3)
    vals=[-.2,0,.5,1] if q else [.14,.21,.28]
    for val in vals:
        u=x+(val-v0)/(v1-v0)*width
        line([(u,y+2.35),(u,y+4.6)],ink,.46)
        txt(u,y+9.5,('%g'%val).replace('-','−'),6.5)
def comparison(q):
    x0=212+155*q
    section('cd'[q],x0,130,[r'Vertex diffusion  $Q_0$',r'Edge diffusion  $Q_1$'][q])
    x=x0+28
    k=x0+94
    u=x0+138
    with unit('Heat scale'):
        scale_bar(q,x0+22,284)
    for cy,tag in [(181,'X'),(249,'Z')]:
        with unit('Response in '+tag):
            txt(x,cy-33,r'$%s$'%tag,8.8)
            network(x,cy,tag,q)
        with unit('Heat matrix in '+tag):
            txt(k,cy-33,r'$H_{%d}^{%s}$'%(q,tag),9.4)
            matrix(k,cy,q,tag)
        arr(x+28.3,cy,k-24,cy,s=3.5,w=.63)
    with unit('Full matrix comparison'):
        for cy,sg in [(181,-1),(249,1)]:
            flow([(k+23,cy),(u,cy),(u,215+sg*8.4)],s=3.6,w=.66)
        txt(u,215,r'$\mathcal{L}_{%d}$'%q,10.)
def cloud(cx,cy,keys,w,h,sz):
    base=['rna','mapped'] if 'rna' in keys else ['atac']
    ref=np.concatenate([PC[k] for k in base])
    xy=np.concatenate([PC[k] for k in keys])
    colors=np.repeat([aqua if k=='rna' else violet for k in keys],10412)
    order=np.random.default_rng(17).permutation(len(xy))
    lo,hi=ref.min(0),ref.max(0)
    pp=(xy-(lo+hi)/2)/(hi-lo)*[w,-h]+[cx,cy]
    ax.scatter(*pp[order].T,c=colors[order],s=sz,alpha=.47,linewidths=0,edgecolors='none',rasterized=False,zorder=6)

def embedding(x,y,keys,w,h,s):
    rect(x-w/2,y-h/2,w,h,white,ink,.48)
    cloud(x,y,keys,w-4,h-4,s)
def e_panel():
    section('e',3,316,'Single-cell RNA–ATAC alignment')
    with unit('Assay key'):
        for x,label,col in [(436,'ATAC',violet),(479,'RNA',aqua)]:
            dot(x,316.5,2.2,col)
            txt(x+5,316.5,label,7.15,ha='left')
    for y,key,sub in [(351,'atac','LSI'),(402,'rna','PCA')]:
        with unit(key.upper()+' input'):
            txt(20,y-4.6,key.upper(),7.7)
            txt(20,y+5,'('+sub+')',7.1)
            mat=PB[key].T
            assert mat.shape==(50,50)
            draw_image(39,y-18,51,36,pcmap((mat+.85)/1.7))
            rect(39,y-18,51,36,ec=ink,lw=.45,z=8)
        arr(94,y,109,y)
        with unit(key.upper()+' encoder'):
            wedge(137,y,45,32,'PS-AE',fs=7.55)
        arr(165,y,181,y)
        with unit(key.upper()+' embedding'):
            embedding(216,y,[key],63,39,.38)
    with unit('GAN and reference'):
        flow([(251,351),(302,351),(302,365),(319,365)])
        txt(277,343.2,'GAN mapping',7.05)
        flow([(251,402),(302,402),(302,388),(319,388)])
        txt(277,394,'Reference',7.1)
    with unit('Aligned cells'):
        embedding(366,376.5,['mapped','rna'],86,65,.48)
        txt(366,417.5,'RNA latent space',7.5)
    with unit('Label transfer'):
        arr(413,376.5,450,376.5)
        txt(431.5,369.,'5-NN',7.4)
        txt(484,372,'ATAC cell',7.75)
        txt(484,382,'labels',7.75)

def cprgb(arr):
    # Common linear pseudocolor rule in both rows, applied to numerical channels.
    # R = AGP + Mito, G = ER + RNA, B = Hoechst + RNA.
    low=np.array([.035,.098,.054,.070,.065])
    mat=np.array([[.19,.24,1.3],[.05,1.52,.26],[.50,.74,.51],[1.43,.10,.37],[.73,.25,.07]])
    return np.clip((arr-low)@mat,0,1)

def latent(x,y):
    # Four spatial channels, no synthetic pixel values.
    for i in range(3,-1,-1):
        rect(x-12+i*2.8,y-6-i*2.35,17,17,blend('#75ae99',white,.58-i*.13),ink,.5,z=7-i)

def unet(x,y):
    # Five resolutions. Block height is schematic, not a scale for channel counts.
    for j in range(4):
        u=9.4*(4-j)
        top=y-13+6.1*j
        h=16-1.65*j
        arr(x-u+2.25,top+2.5,x+u-2.6,top+2.5,c=slate,w=.45,s=2.5,z=2)
        # Vary the skip endpoints, leaving the central path below.
        for side in [-1,1]:
            xpos=x+side*u
            rect(xpos-2.55,top,5.1,h,('#a8cbe6' if side<0 else '#faca91'),ink,.49,z=5)
            v=xpos-side*9.4
            line([(xpos,top+h-2.25),(v,top+h-2.25),(v,top+6.1+3.1)],ink,.55,z=3)
    rect(x-3.05,y+11.4,6.1,8.7,'#94c4af',ink,.49,z=5)

def f_panel():
    section('f',3,441,'Expression-guided cell image generation')
    real=CP['real'].astype(float)/255
    gen=CP['generated'].astype(float)/2+.5
    train=TRAIN['cell'].astype(float)/255
    top=483
    bot=558
    with unit('Five channels of one training cell'):
        for j in range(5):
            a=train[:,:,j]
            low,high=np.quantile(a,[.005,.998])
            assert high>low
            thumb=np.clip((a-low)/(high-low),0,1)
            draw_image(8+27*j,top-13,26,26,np.stack([thumb]*3,axis=-1),interp='antialiased')
        txt(75,460,'Five-channel single-cell crop',7.4)
    arr(145,top,157,top,s=3.5)
    with unit('Image VAE encoder'):
        wedge(183,top,41,32,'Encoder',fs=7.1)
    with unit('VAE bottleneck'):
        arr(207,top,218,top,s=3.3)
        latent(233,top)
        txt(237,460,r'Image VAE with $\mathcal{L}_{\mathrm{top}}$',8.25)
        txt(233,504,r'$4\times32\times32$',7.0)
        arr(249,top,262,top,s=3.35)
    with unit('Image VAE decoder'):
        wedge(290,top,46,32,'Decoder',True,fs=7.1)
    with unit('Reuse frozen decoder'):
        arr(290,502,290,537,w=.63,s=3.7,ls=(0,(3,2.2)))
        txt(295,519,'Freeze',7.1,ha='left')
    with unit('Expression profile'):
        gene=CP['expression'].astype(float)
        vec=np.array([v.mean() for v in np.array_split(gene,56)])
        draw_image(82,537.6,60,11.8,pcmap((vec[None]+35)/70))
        rect(82,537.6,60,11.8,ec=ink,lw=.4,z=6)
        txt(43,543.5,'L1000 (977 genes)',7.45)
    with unit('Gaussian noise'):
        noise=np.random.default_rng(9).normal(.5,.17,(17,17))
        draw_image(122,562,20,20,np.stack([noise]*3,-1))
        txt(103,572,'Noise',7.45)
    with unit('Conditional U-Net'):
        flow([(146,543.5),(154,543.5),(154,549),(164,549)],s=3.3,w=.61)
        flow([(146,572),(154,572),(154,557),(164,557)],s=3.3,w=.61)
        unet(207,bot)
        txt(207,536,'Latent diffusion (U-Net)',7.4)
    arr(251,553,262,553,s=3.5)
    with unit('Frozen decoder'):
        wedge(290,553,46,32,'Decoder',True,fs=7.1)
    arr(318,553,339,553,s=3.75)
    for yy,items,name in [(top,real,'Real images (gallery)'),(553,gen,'Generated images (queries)')]:
        with unit(name):
            for j,v in enumerate(items):
                draw_image(343+j*37,yy-17.9,35.8,35.8,cprgb(v),interp='antialiased')
            txt(397.9,yy-26,name,7.55)
    with unit('Compound retrieval'):
        for yy,sy in [(top,513),(553,523)]:
            flow([(455,yy),(490,yy),(490,sy+(-7 if sy<518 else 7))],s=3.7,w=.65)
        txt(490,513,'Compound',7.4)
        txt(490,523,'retrieval',7.4)

panels={'a':(0,0,W,116),'b':(0,120,206,301),
        'c':(209,120,363,301),'d':(364,120,W,301),
        'e':(0,305,W,428),'f':(0,430,W,H)}
names={'a':'PS-AE','b':'Shared filtration','c':'Vertex heat kernel','d':'Edge heat kernel',
       'e':'RNA-ATAC alignment','f':'Cell image generation'}
def layers(svg,orders):
    # Regroup native SVG objects, preserving draw order inside non-overlapping components.
    ns='http://www.w3.org/2000/svg'
    inks='http://www.inkscape.org/namespaces/inkscape'
    for prefix,s in [('',ns),('inkscape',inks),('xlink','http://www.w3.org/1999/xlink'),
                     ('dc','http://purl.org/dc/elements/1.1/'),('cc','http://creativecommons.org/ns#'),
                     ('rdf','http://www.w3.org/1999/02/22-rdf-syntax-ns#')]:
        ET.register_namespace(prefix,s)
    tree=ET.parse(svg)
    root=tree.getroot()
    tag='{'+ns+'}g'
    group=root.find(".//"+tag+"[@id='axes_1']")
    bins={}
    for obj in list(group):
        gid=obj.attrib.get('id','')
        if not gid and len(obj)==1 and obj[0].tag=='{'+ns+'}image':
            gid=obj[0].get('id','')  # clipped native image
        assert gid in orders,gid
        panel,part=orders[gid]
        bins.setdefault(panel,{}).setdefault(part,[]).append(obj)
        group.remove(obj)
    figgroup=root.find(tag+"[@id='figure_1']")
    assert not group.attrib.get('transform') and not figgroup.attrib.get('transform')
    figgroup.remove(group)
    for panel in sorted(bins):
        gl=ET.SubElement(root,tag,{'id':'layer_'+panel,'{'+inks+'}groupmode':'layer',
                                    '{'+inks+'}label':panel+'  '+names[panel]})
        for j,(part,objects) in enumerate(bins[panel].items(),1):
            sub=ET.SubElement(gl,tag,{'id':'part_%s_%02d'%(panel,j),'{'+inks+'}label':part})
            sub.extend(objects)
    tree.write(svg,encoding='UTF-8',xml_declaration=True)

def draw(individual=False,preview=False):
    verify()
    if not has_images:
        panels.pop('f',None)
    groups={}
    lookup={}
    for letter,func in zip('abcdef',[a_panel,b_panel,lambda:comparison(0),lambda:comparison(1),e_panel,f_panel]):
        if letter=='f' and not has_images:continue
        before=set(ax.get_children())
        func()
        objects=[artist for artist in ax.get_children() if artist not in before]
        groups[letter]=objects
        for j,artist in enumerate(objects):
            gid='panel_%s_%04d'%(letter,j)
            artist.set_gid(gid)
            lookup[gid]=(letter,getattr(artist,'fig1_unit','Labels and connectors'))
    if preview:
        import io
        buf=io.BytesIO()
        fig.savefig(buf,format='png',dpi=300)
        with Image.open(buf) as thumb:
            thumb.thumbnail((1340,1800),Image.Resampling.LANCZOS)
            thumb.save(OUT/'preview.png')
        plt.close(fig)
        return
    fig.savefig(OUT/'Fig1.pdf',dpi=600,metadata={'Title':'Persistent spectral autoencoder and applications'})
    fig.savefig(OUT/'Fig1.svg',dpi=600)
    layers(OUT/'Fig1.svg',lookup)
    fig.savefig(OUT/'Fig1.png',dpi=380)
    fig.savefig(OUT/'Fig1.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    if individual:
        panel_root=OUT/'panels'
        panel_root.mkdir(exist_ok=True)
        for letter,(x1,y1,x2,y2) in panels.items():
            for group,items in groups.items():
                for obj in items: obj.set_visible(group==letter)
            bounds=Bbox.from_extents(x1/72,(H-y2)/72,x2/72,(H-y1)/72)
            for ext in ('pdf','svg'):
                dst=panel_root/f'Fig1{letter}.{ext}'
                fig.savefig(dst,bbox_inches=bounds,dpi=600)
                if ext=='svg': layers(dst,lookup)
    plt.close(fig)
    # Thumbnail of the complete figure for on-screen review.
    with Image.open(OUT/'Fig1.png') as src:
        src.thumbnail((1340,1800),Image.Resampling.LANCZOS)
        src.save(OUT/'preview.png')
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panels',action='store_true',help='Also render individual PDFs and SVGs.')
    parser.add_argument('--preview',action='store_true',help='Only preview the composition.')
    args=parser.parse_args()
    draw(args.panels,args.preview)
