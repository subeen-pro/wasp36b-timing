import os,numpy as np
# requires: lightkurve (pip install lightkurve)
import lightkurve as lk,warnings;warnings.filterwarnings('ignore')
from scipy.optimize import least_squares
os.makedirs('output',exist_ok=True)
P0,T00=1.53736596,2455569.83771
sr=lk.search_lightcurve('WASP-36',author='SPOC',exptime=120)
TT=[];FF=[];EE=[];SS=[]
for r in sr:
    lc=r.download(quality_bitmask='default',flux_column='pdcsap_flux').remove_nans().normalize()
    t=lc.time.value+2457000;f=np.asarray(lc.flux.value,float);e=np.asarray(lc.flux_err.value,float);m=np.isfinite(f)&np.isfinite(e)
    TT.append(t[m]);FF.append(f[m]);EE.append(e[m]);SS.append(np.full(m.sum(),int(lc.sector)))
    print('sector',lc.sector,'points',m.sum())
t=np.concatenate(TT);f=np.concatenate(FF);e=np.concatenate(EE);sec=np.concatenate(SS)
np.save('output/raw.npy',np.c_[t,f,e,sec])
U1,U2=0.32,0.22
rg=(np.arange(1000)+0.5)/1000;mu=np.sqrt(1-rg**2);I=1-U1*(1-mu)-U2*(1-mu)**2;den=np.pi*np.sum(I*rg)
def lcm(tt,tc,P,k,a,b):
    ph=2*np.pi*(tt-tc)/P;ci=b/a;z=a*np.sqrt(np.sin(ph)**2+(ci*np.cos(ph))**2);z=np.where(np.cos(ph)>0,z,9.)[:,None];r=rg[None,:]
    c=np.clip((r**2+z**2-k**2)/(2*r*np.maximum(z,1e-9)),-1,1)
    ang=np.where(r<=k-z,np.pi,np.where((r>=z+k)|(r<=z-k),0.,np.arccos(c)))
    return 1-np.sum(I*ang*r,axis=1)/den
def nj(fun,H):
    def j(q):return np.stack([(fun(q+h*e_)-fun(q-h*e_))/(2*h) for h,e_ in zip(H,np.eye(len(H)))],axis=1)
    return j
W=0.12;H=0.038
n=np.round((t-T00)/P0);dt=t-(T00+n*P0)
wins=[]
for ep in np.unique(n[np.abs(dt)<W]):
    m=(n==ep)&(np.abs(dt)<W);d=dt[m]
    if (np.abs(d)<H).sum()<38 or (d<-H-0.005).sum()<20 or (d>H+0.005).sum()<20: continue
    wins.append((int(ep),np.where(m)[0]))
print('usable transit windows',len(wins))
tb=[];fb=[];eb=[]
for ep,ix in wins:
    d=dt[ix];o=np.abs(d)>H+0.005;p=np.polyfit(t[ix][o]-t[ix].mean(),f[ix][o],1);tb.append(t[ix]);fb.append(f[ix]/np.polyval(p,t[ix]-t[ix].mean()));eb.append(e[ix])
tb=np.concatenate(tb);fb=np.concatenate(fb);eb=np.concatenate(eb)
nm=np.round(np.median(n[np.concatenate([w[1] for w in wins])]));Tm=T00+nm*P0
def rg_(q):return (fb-lcm(tb,Tm+q[0],P0+q[1],q[2],q[3],q[4]))/eb
g=least_squares(rg_,[0.,0.,0.138,5.9,0.66],jac=nj(rg_,[20/86400,2e-7,1e-3,0.01,0.005]),bounds=([-0.02,-1e-4,0.05,2,0],[0.02,1e-4,0.3,15,1.0]),x_scale=[1e-3,1e-6,0.01,0.1,0.05])
tc0,Pg,K,A,B=Tm+g.x[0],P0+g.x[1],g.x[2],g.x[3],g.x[4];rc=np.sum(g.fun**2)/(len(fb)-5)
print('GLOBAL k=%.4f a/Rs=%.3f b=%.3f depth=%.3f%% redchi2=%.2f'%(K,A,B,100*K**2,rc))
rows=[]
for ep,ix in wins:
    tt=t[ix];ff=f[ix];ee=e[ix];tp=tc0+(ep-nm)*Pg;x0=tt.mean()
    def rr(q):return (ff-(q[1]+q[2]*(tt-x0))*lcm(tt,tp+q[0],Pg,K,A,B))/ee
    s=least_squares(rr,[0.,1.,0.],jac=nj(rr,[20/86400,1e-4,1e-3]),x_scale=[1e-3,1e-3,1e-3])
    J=s.jac;cov=np.linalg.inv(J.T@J);r2=np.sum(s.fun**2)/(len(tt)-3);err=np.sqrt(cov[0,0]*max(r2,1))
    res=s.fun*ee;bs=[]
    for nb in (5,10,15):
        if len(res)//nb>3:
            sb=np.std([res[i:i+nb].mean() for i in range(0,len(res)-nb+1,nb)]);bs.append(sb/(np.std(res)/np.sqrt(nb)*np.sqrt((len(res)//nb)/(len(res)//nb-1))))
    beta=max(1,np.median(bs)) if bs else 1
    rows.append((ep,tp+s.x[0],err*beta,int(sec[ix][0]),len(tt),r2,beta))
R=np.array(rows);np.savetxt('output/tess_times.csv',R,delimiter=',',header='epoch,tc_bjd_tdb,err_d,sector,npts,redchi2,beta',fmt=['%d','%.6f','%.6f','%d','%d','%.3f','%.3f'])
X=np.c_[np.ones(len(R)),R[:,0]];w=1/R[:,2]**2;C=np.linalg.inv(X.T@(X*w[:,None]));q=C@(X.T@(w*R[:,1]));oc=R[:,1]-X@q;chi=np.sum(oc**2*w)/(len(R)-2)
print('TESS-only linear: T0=%.6f +- %.6f (epoch 0), P=%.8f +- %.8f, redchi2 %.2f, O-C rms %.2f min'%(q[0],np.sqrt(C[0,0]),q[1],np.sqrt(C[1,1]),chi,np.std(oc)*1440))
for s_ in np.unique(R[:,3]):
    m=R[:,3]==s_;print('  sector %d: %d transits, median err %.2f min, mean O-C %+.2f min'%(s_,m.sum(),np.median(R[m,2])*1440,np.average(oc[m],weights=w[m])*1440))
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,2,figsize=(11,3.8));ph=((tb-tc0+0.5*Pg)%Pg-0.5*Pg)*24
ax[0].plot(ph,fb,',',alpha=.4);xs=np.linspace(-2.9,2.9,400);ax[0].plot(xs,lcm(tc0+xs/24,tc0,Pg,K,A,B),'r');ax[0].set_xlabel('hours from mid-transit');ax[0].set_ylabel('relative flux');ax[0].set_title('WASP-36 b, TESS 2-min, %d transits'%len(R))
ax[1].errorbar(R[:,0],oc*1440,R[:,2]*1440,fmt='o',ms=3);ax[1].axhline(0,c='k',lw=.5);ax[1].set_xlabel('epoch');ax[1].set_ylabel('O-C [min]');ax[1].set_title('TESS-only timing residuals')
plt.tight_layout();plt.savefig('output/tess_overview.png',dpi=110)
print('TESSDONE')
