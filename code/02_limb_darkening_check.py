import numpy as np,os
from scipy.optimize import least_squares
d=np.load('output/raw.npy');t,f,e,sec=d[:,0],d[:,1],d[:,2],d[:,3]
old=np.loadtxt('output/tess_times.csv',delimiter=',')
P0,T00=1.53736596,2455569.83771
rg=(np.arange(1000)+0.5)/1000;mu=np.sqrt(1-rg**2)
def lcm(tt,tc,P,k,a,b,u1,u2):
    I=1-u1*(1-mu)-u2*(1-mu)**2;den=np.pi*np.sum(I*rg)
    ph=2*np.pi*(tt-tc)/P;z=a*np.sqrt(np.sin(ph)**2+((b/a)*np.cos(ph))**2);z=np.where(np.cos(ph)>0,z,9.)[:,None];r=rg[None,:]
    c=np.clip((r**2+z**2-k**2)/(2*r*np.maximum(z,1e-9)),-1,1)
    ang=np.where(r<=k-z,np.pi,np.where((r>=z+k)|(r<=z-k),0.,np.arccos(c)))
    return 1-np.sum(I*ang*r,axis=1)/den
def nj(fun,H):
    def j(q):return np.stack([(fun(q+h*e_)-fun(q-h*e_))/(2*h) for h,e_ in zip(H,np.eye(len(H)))],axis=1)
    return j
W=0.12;H=0.038;n=np.round((t-T00)/P0);dt=t-(T00+n*P0)
wins=[(int(ep),np.where((n==ep)&(np.abs(dt)<W))[0]) for ep in old[:,0].astype(int)]
tb=[];fb=[];eb=[]
for ep,ix in wins:
    o=np.abs(dt[ix])>H+0.005;p=np.polyfit(t[ix][o]-t[ix].mean(),f[ix][o],1);tb.append(t[ix]);fb.append(f[ix]/np.polyval(p,t[ix]-t[ix].mean()));eb.append(e[ix])
tb=np.concatenate(tb);fb=np.concatenate(fb);eb=np.concatenate(eb)
nm=np.round(np.median(old[:,0]));Tm=T00+nm*P0
def q2u(q1,q2):return 2*np.sqrt(q1)*q2,np.sqrt(q1)*(1-2*q2)
def rg_(q):
    u1,u2=q2u(q[5],q[6]);return (fb-lcm(tb,Tm+q[0],P0+q[1],q[2],q[3],q[4],u1,u2))/eb
g=least_squares(rg_,[0.,0.,0.13,5.9,0.66,0.3,0.3],jac=nj(rg_,[20/86400,2e-7,1e-3,0.01,0.005,0.01,0.01]),bounds=([-0.02,-1e-4,0.05,2,0,0.001,0.001],[0.02,1e-4,0.3,15,1,0.999,0.999]),x_scale=[1e-3,1e-6,0.01,0.1,0.05,0.05,0.05])
tc0,Pg,K,A,B=Tm+g.x[0],P0+g.x[1],g.x[2],g.x[3],g.x[4];U1,U2=q2u(g.x[5],g.x[6])
cov=np.linalg.inv(g.jac.T@g.jac)*max(1,np.sum(g.fun**2)/(len(fb)-7))
print('LDFIT u1=%.3f u2=%.3f (q1=%.3f+-%.3f q2=%.3f+-%.3f) k=%.4f a/Rs=%.3f b=%.3f'%(U1,U2,g.x[5],np.sqrt(cov[5,5]),g.x[6],np.sqrt(cov[6,6]),K,A,B))
new=[]
for ep,ix in wins:
    tt=t[ix];ff=f[ix];ee=e[ix];tp=tc0+(ep-nm)*Pg;x0=tt.mean()
    def rr(q):return (ff-(q[1]+q[2]*(tt-x0))*lcm(tt,tp+q[0],Pg,K,A,B,U1,U2))/ee
    s=least_squares(rr,[0.,1.,0.],jac=nj(rr,[20/86400,1e-4,1e-3]),x_scale=[1e-3,1e-3,1e-3]);new.append(tp+s.x[0])
new=np.array(new);dd=(new-old[:,1])*1440
print('LDCMP times change: mean %+.3f min, sd %.3f min, max |%.3f| min (typical error %.2f min)'%(dd.mean(),dd.std(),np.abs(dd).max(),np.median(old[:,2])*1440))
np.savetxt('output/tess_times_ldfit.csv',np.c_[old[:,0],new,old[:,2]],delimiter=',',fmt=['%d','%.6f','%.6f'])
print('T2DONE')
