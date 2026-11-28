"""2-D conductive heat equation, km, years, degrees C.
Cell-centered finite differences, insulated faces, backward Euler.
"""
import numpy as np
from scipy.fft import dctn, idctn
K = 1e-6 * 31557600 / 1e6

def grid(nx=96,nz=72,lx=12,lz=9):
    return (np.arange(nx)+.5)*lx/nx,(np.arange(nz)+.5)*lz/nz

def implicit_step(T,dt,dx,dz,k=K):
    # Discrete Neumann Laplacian eigenvalues: centered second differences
    nz,nx=T.shape
    ex=-4*np.sin(np.pi*np.arange(nx)/(2*nx))**2/dx**2
    ez=-4*np.sin(np.pi*np.arange(nz)/(2*nz))**2/dz**2
    # Solve (I-dt*k*L)Tnew=Told by diagonalizing L in cosine basis.
    return idctn(dctn(T,norm='ortho')/(1-dt*k*(ez[:,None]+ex[None,:])),norm='ortho')

def initial(p):
    x,z=grid(); X,Z=np.meshgrid(x,z)
    chamber=((X-6)/1.9)**2+((Z-6.4)/1.05)**2<=1
    a=np.deg2rad(p['dip']); u=X-p['cx']; v=Z-p['cz']
    dyke=(abs(u*np.cos(a)+v*np.sin(a))<=p['length']/2)&(abs(-u*np.sin(a)+v*np.cos(a))<=p['width']/2)
    T=np.full(X.shape,float(p['host'])); T[chamber]=p['chamber']; T[dyke]=p['magma']
    return T,chamber

def integrate(T,dx,dz,years=3000,frames=91,tol=.35,k=K):
    times=np.linspace(0,years,frames); out=[T.copy()]; t=0.; dt=1.; accepted=rejected=0
    for target in times[1:]:
        while target-t>1e-9:
            h=min(dt,target-t)
            full=implicit_step(T,h,dx,dz,k)
            fine=implicit_step(implicit_step(T,h/2,dx,dz,k),h/2,dx,dz,k)
            err=np.max(abs(fine-full)); factor=np.clip(.9*np.sqrt(tol/max(err,1e-15)),.2,2)
            if err<=tol:
                T=fine; t+=h; accepted+=1
            else:
                rejected+=1
                if h<1e-10: raise RuntimeError('Step too small')
            dt=min(250,h*factor)
        out.append(T.copy())
    return times,np.array(out),accepted,rejected

def simulate(p):
    T,mask=initial(p); times,fields,a,r=integrate(T,.125,.125)
    gz,gx=np.gradient(fields,.125,.125,axis=(1,2))
    return dict(times=times.tolist(),fields=fields.tolist(),gradient=np.hypot(gx,gz).tolist(),mean=fields[:,mask].mean(axis=1).tolist(),accepted=a,rejected=r)

DEFAULT=dict(cx=6,cz=4.8,dip=75,width=.5,length=4,magma=1200,chamber=900,host=300)
if __name__=='__main__':
    result=simulate(DEFAULT); print(result['mean'][0],result['mean'][-1],result['accepted'],result['rejected'])
