"""Reproduce the Muon report's exact certificate and numerical experiments E1–E3."""
import argparse
from pathlib import Path
import math, json, csv
from fractions import Fraction as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "runs" / "latest"
A,B,C=3.4445,4.775,2.0315

def poly(x): return x*(A+x*x*(-B+C*x*x))
def phi(x,k,cubic=False):
    for _ in range(k): x=x*(1.5-.5*x*x) if cubic else poly(x)
    return x

def ratio(s,c,b,d): return np.dot(s,d)**2/(np.dot(c,d*d)*np.dot(b,s*s))
def geometry(E,H):
    G=E@H; U,s,Vt=np.linalg.svd(G,full_matrices=False)
    # Explicit numerical active-rank convention, only for computations.
    keep=s>np.finfo(float).eps*max(G.shape)*s[0]; U,s,Vt=U[:,keep],s[keep],Vt[keep]
    c=np.einsum('ij,ji->i',Vt,H@Vt.T); b=np.einsum('ij,ji->i',Vt,np.linalg.solve(H,Vt.T)); z=s/c
    N=np.dot(s*s,b); S=np.dot(s,z); M=np.sum(s)**2/np.sum(c)
    D=(U*z)@Vt; P=U@Vt
    q=H@Vt.T-Vt.T*c
    dg=np.sum(z*z*np.sum(q*np.linalg.solve(H,q),axis=0))/N
    sg=np.dot(c,(z-np.dot(c,z)/c.sum())**2)/N
    assert np.isclose(dg,1-S/N,atol=2e-10)
    assert np.isclose(sg,(S-M)/N,atol=2e-10)
    eig=np.linalg.eigvalsh(H); mu,L=eig[0],eig[-1]; r=len(s); k=L/mu
    lo=4*k/(1+k)**2 if r==1 else mu/(mu+eig[-(r-1):].sum())
    assert M/N>=lo-1e-10
    ns=ratio(s,c,b,phi(s/np.linalg.norm(s),5))
    assert ns>=64/(225*r*k)-1e-10
    gd=ratio(s,c,b,s)
    return dg,sg,M/N,gd,ns

def e1(output):
    """Compare one-step efficiencies across Hessian spectra and alignments."""
    rows=[]; rng=np.random.default_rng(20261214); m,n=16,64
    for kh in [1,10,100,1000]:
      h=np.geomspace(1,1/kh,n); H=np.diag(h)
      for ke in [1,10,100,1000]:
        e=np.geomspace(1,1/ke,m); e/=np.linalg.norm(e)
        for mode in ['top_same','top_reverse','bottom_same','bottom_reverse','spread_same','spread_reverse','random']:
          for seed in range(3 if mode=='random' else 1):
            if mode=='random': V=np.linalg.qr(rng.normal(size=(n,m)))[0]
            else:
              ix=np.arange(m) if mode.startswith('top') else np.arange(n-m,n) if mode.startswith('bottom') else np.round(np.linspace(0,n-1,m)).astype(int)
              if mode.endswith('reverse'): ix=ix[::-1]
              V=np.eye(n)[:,ix]
            E=e[:,None]*V.T; dg,sg,pol,gd,ns=geometry(E,H)
            rows.append(dict(kh=kh,ke=ke,mode=mode,seed=seed,direction=dg,spectrum=sg,polar=pol,gd=gd,ns5=ns))
    write_csv(output / "tables" / "E1.csv", rows)
    modes=['spread_same','spread_reverse','random']; fig,ax=plt.subplots(3,3,figsize=(11,9),layout='constrained')
    for i,mode in enumerate(modes):
      for j,key in enumerate(['direction','spectrum','ratio']):
        mat=np.array([[np.mean([x[key] if key!='ratio' else np.log10(x['polar']/x['gd']) for x in rows if x['mode']==mode and x['kh']==h and x['ke']==e]) for e in [1,10,100,1000]] for h in [1,10,100,1000]])
        im=ax[i,j].imshow(mat,origin='lower',cmap='coolwarm' if key=='ratio' else 'viridis',vmin=-2 if key=='ratio' else 0,vmax=2 if key=='ratio' else 1)
        ax[i,j].set(title=mode+' / '+key,xticks=range(4),yticks=range(4),xticklabels=[1,10,100,1000],yticklabels=[1,10,100,1000],xlabel='kappa E',ylabel='kappa H'); fig.colorbar(im,ax=ax[i,j],shrink=.75)
    fig.savefig(output / "figures" / "E1.png", dpi=140)
    plt.close(fig)
    return {'count':len(rows),'polar_wins':sum(x['polar']>x['gd']+1e-10 for x in rows),'gd_wins':sum(x['gd']>x['polar']+1e-10 for x in rows),'ties':sum(abs(x['gd']-x['polar'])<=1e-10 for x in rows),'max_direction':max(x['direction'] for x in rows),'max_spectrum':max(x['spectrum'] for x in rows),'min_polar':min(x['polar'] for x in rows)}

def two(e,k,r=16,kappa=1000,cubic=False):
    s=np.sqrt(1+(r-1)*e*e); a,b=phi(1/s,k,cubic),phi(e/s,k,cubic)
    return (a+(r-1)*e*b)**2/((a*a+(r-1)*kappa*b*b)*(1+(r-1)*e*e/kappa))
def polar(e,r=16,kappa=1000): return (1+(r-1)*e)**2/((1+(r-1)*kappa)*(1+(r-1)*e*e/kappa))
def e2(output):
    """Sweep the small singular value in the two-level example from section 5.5."""
    e=np.logspace(-10,-1,100001); rows=[]; fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    ax.loglog(e,polar(e),label='exact polar',color='black',linestyle='--'); ax.axhline(1/15001,color='gray',linestyle=':')
    for cubic in [False,True]:
      for k in [1,3,5,7,9]:
        vals=two(e,k,cubic=cubic); j=int(np.argmin(vals)); rows.append(dict(kind='cubic' if cubic else 'quintic',k=k,epsilon=float(e[j]),value=float(vals[j]),scaled=float(e[j]*(1.5 if cubic else A)**k)))
        if not cubic or k==5: ax.loglog(e,vals,label=('cubic' if cubic else 'quintic')+f' {k}')
    ax.set(xlabel='epsilon', ylabel='one-step efficiency', ylim=(1e-5, 1.2))
    ax.legend(ncol=2)
    fig.savefig(output / "figures" / "E2.png", dpi=150)
    plt.close(fig)
    write_csv(output / "tables" / "E2.csv", rows)
    return rows

def traj(E,h,method,T=10000,tol=1e-6):
    # Hessian diagonal; standard CG is on the vectorized operator, not block CG.
    E=E.copy(); f=lambda x:np.sum(x*x*h); f0=f(E); vals=[1.]; prev=E.copy(); g=E*h; P=-g.copy(); rr=np.sum(g*g)
    for t in range(T):
      g=E*h
      if method=='Newton': E[:]=0
      elif method=='Nesterov':
        beta=(np.sqrt(h.max())-np.sqrt(h.min()))/(np.sqrt(h.max())+np.sqrt(h.min())); y=E+beta*(E-prev); prev=E; E=y-y*h/h.max()
      elif method=='CG':
        hp=P*h; alpha=rr/np.sum(P*hp); E=E+alpha*P; gn=E*h; rrn=np.sum(gn*gn); P=-gn+(rrn/rr)*P; rr=rrn
      else:
        if method=='GD': D=g
        else:
          U,s,Vt=np.linalg.svd(g,full_matrices=False); keep=s>np.finfo(float).eps*max(g.shape)*s[0]; U,s,Vt=U[:,keep],s[keep],Vt[keep]; c=np.sum(Vt*Vt*h,axis=1)
          d=np.ones_like(s) if method=='polar' else phi(s/np.linalg.norm(s),5) if method=='NS5' else s/c if method=='OSN' else s**.5
          D=(U*d)@Vt
        eta=np.sum(g*D)/np.sum(D*D*h); E=E-eta*D
      vals.append(float(f(E)/f0));
      if vals[-1]<=tol: break
    return vals

def e3(output):
    """Measure convergence on aligned, worst-family, and randomly rotated problems."""
    m,n=16,64; h=np.geomspace(1,1/1000,n); e=np.geomspace(1,.01,m); rng=np.random.default_rng(19)
    aligned=np.zeros((m,n)); aligned[:,np.round(np.linspace(0,n-1,m)).astype(int)]=np.diag(e)
    worst=np.zeros((m,n)); hw=np.r_[1/1000,np.ones(n-1)]; worst[:,:m]=np.diag(np.r_[1/hw[0],np.full(m-1,.0039)])
    random=e[:,None]*np.linalg.qr(rng.normal(size=(n,m)))[0].T
    rows=[]; fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,(name,E,hh) in zip(axs,[('aligned',aligned,h),('worst',worst,hw),('random',random,h)]):
      for method in ['GD','polar','NS5','power0.5','OSN','Newton','Nesterov','CG']:
        v=traj(E,hh,method); rows.append(dict(case=name,method=method,steps=len(v)-1,first_progress=1-v[1],last_loss=v[-1],hit=v[-1]<=1e-6)); ax.loglog(np.arange(1,len(v)+1),np.maximum(v,1e-15),label=method)
      ax.set(title=name,xlabel='iteration + 1',ylabel='relative loss',ylim=(1e-8,1.5)); ax.legend(fontsize=7)
    fig.savefig(output / "figures" / "E3.png", dpi=150)
    plt.close(fig)
    write_csv(output / "tables" / "E3.csv", rows)
    return rows

def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

# Exact rational Bernstein certificates for p on subintervals.
CO=[F(0),F('3.4445'),F(0),-F('4.775'),F(0),F('2.0315')]
def bernstein(l,u):
    q=[sum(CO[j]*math.comb(j,k)*l**(j-k)*(u-l)**k for j in range(k,6)) for k in range(6)]
    return [sum(q[k]*F(math.comb(i,k),math.comb(5,k)) for k in range(i+1)) for i in range(6)]
def pinterval(l,u):
    v=bernstein(l,u); return min(v),max(v)
def cert():
    # 60 subintervals of length 1/48 over [0,5/4]; 32nd starts at 2/3.
    bounds=[pinterval(F(j,48),F(j+1,48)) for j in range(60)]
    assert all(l>=0 and u<=F(5,4) for l,u in bounds)
    assert all(l>=F(2,3) for l,u in bounds[32:])
    # For 0<=x<=2/3, p(x)/x >= a-b*4/9 >1.
    assert F('3.4445')-F('4.775')*F(4,9)>1
    # Certified witness: rational unit spectrum from stereographic parametrization.
    t=F(39,20000); x=(1-15*t*t)/(1+15*t*t); y=2*t/(1+15*t*t); assert x*x+15*y*y==1
    # Directed rational rounding at every step, using exact Bernstein enclosures.
    scale=10**15
    def outward(l,u): return F(math.floor(l*scale),scale),F(math.ceil(u*scale),scale)
    def iterate(x):
        l,u=x,x
        for _ in range(5): l,u=outward(*pinterval(l,u))
        return l,u
    al,au=iterate(x); bl,bu=iterate(y)
    upper=(x*au+15*y*bu)**2/((al*al+15000*bl*bl)*(x*x+15*y*y/1000))
    lower=(x*al+15*y*bl)**2/((au*au+15000*bu*bu)*(x*x+15*y*y/1000))
    assert upper<F(273,10**7)<F(1,15001)
    return dict(max_bernstein=float(max(u for l,u in bounds)),min_bernstein_after_2_3=float(min(l for l,u in bounds[32:])),witness_A=[float(al),float(au)],witness_B=[float(bl),float(bu)],witness_R=[float(lower),float(upper)],global_lower=64/(225*16*1000),polar_bound=1/15001)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT,
        help="Directory for figures, tables, and results.json (default: runs/latest).",
    )
    output = parser.parse_args().output_dir
    for directory in ("tables", "figures"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    results = {
        "certificate": cert(),
        "E1": e1(output),
        "E2": e2(output),
        "E3": e3(output),
    }
    summary = json.dumps(results, indent=2, default=lambda value: value.item())
    (output / "results.json").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
