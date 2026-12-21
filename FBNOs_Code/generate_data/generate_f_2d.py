import numpy as np
from scipy import interpolate
from scipy.interpolate import RegularGridInterpolator as RGI

def vec_to_grid(x,N):
    res = np.zeros((N, N))
    if N**2==x.shape[0]:
        for i in range(N):
            res[i]=x[i*N:(i+1)*N].T
    elif N**2>x.shape[0]:
        for i in range(1,N-1):
            res[i,1:-1]=x[(i-1)*(N-2):i*(N-2)].T
    else:
        for i in range(N):
            res[i]= x[(i+1)*(N+2)+1:(i+2)*(N+2)-1].T
    return res

class GRF(object):
    def __init__(self, begin=0, end=1, length_scale=1, N=1000, interp="cubic"):
        self.N = N
        self.interp = interp
        self.x = np.linspace(begin, end, num=N)
        self.z=np.zeros((self.N**2,2))
        for j in range(self.N):
            for i in range(self.N):
                self.z[j*self.N+i]=[self.x[i],self.x[j]]
        self.K=np.exp(-0.5*self.distance_matrix(self.z,length_scale))
        self.L = np.linalg.cholesky(self.K + 1e-12 * np.eye(self.N**2))
    def distance_matrix(self,x,length_scale):
        n=x.shape[0]
        grid=np.zeros((n,n))
        for i in range(n):
            for j in range(i):
                grid[i][j]=((x[i][0]-x[j][0])**2+(x[i][1]-x[j][1])**2)/length_scale**2
                grid[j][i]=grid[i][j]
        return grid


    def random(self, n, A):
        u = np.random.randn(self.N**2, n)
        return np.dot(self.L, u).T + A

    def eval_u_1(self, ys, x, y):
        # scipy.interpolate.interp2d was removed in scipy 1.14; RegularGridInterpolator is
        # the supported replacement (note the y-first axis order, hence the transpose).
        res = np.zeros((ys.shape[0], x.shape[0], x.shape[0]))
        for i in range(ys.shape[0]):
            res[i] = RGI((self.x, self.x), ys[i].T, method=self.interp,
                         bounds_error=False, fill_value=None)((x, y))
        return res
    
    def eval_u(self, ys, x,y):
        res = np.zeros((ys.shape[0], x.shape[0]))
        for i in range(ys.shape[0]):
            res[i] = RGI((self.x,self.x), ys[i].T,method=self.interp,bounds_error=False,fill_value=None)((x,y))
        return res


def generate(samples=10, begin=0, end=1, random_dim=11, out_dim=101, length_scale=0.2, interp="linear", A=0):
    space = GRF(begin, end, length_scale=length_scale, N=random_dim, interp=interp)
    features = space.random(samples, A)
    features=np.array([vec_to_grid(y,N=random_dim) for y in features])
    x_grid = np.linspace(begin, end, out_dim)
    x_data = space.eval_u_1(features, x_grid,x_grid)
    return x_data 


