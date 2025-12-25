import numpy as np
import matplotlib.pyplot as plt

def solve_diffusion_1d(L, T_max, Dx, Dt, D_coeff):
    """
    Solves 1D Fick's Law: dC/dt = D * d2C/dx2
    """
    Nx = int(L/Dx)
    Nt = int(T_max/Dt)
    x = np.linspace(0, L, Nx)
    C = np.zeros(Nx)
    
    # Initial Condition: Delta function (implantation)
    C[Nx//2] = 1e20 # Peak concentration
    
    for t in range(Nt):
        C_new = C.copy()
        for i in range(1, Nx-1):
            grad2 = (C[i+1] - 2*C[i] + C[i-1]) / Dx**2
            C_new[i] = C[i] + Dt * D_coeff * grad2
        C = C_new
        
    return x, C

if __name__ == "__main__":
    x, C = solve_diffusion_1d(1e-6, 10e-3, 1e-9, 1e-6, 1e-14)
    plt.plot(x*1e9, C)
    plt.xlabel('Depth (nm)')
    plt.ylabel('Concentration (cm^-3)')
    plt.title('Dopant Diffusion Profile')
    plt.yscale('log')
    plt.savefig('diffusion_profile.png')
