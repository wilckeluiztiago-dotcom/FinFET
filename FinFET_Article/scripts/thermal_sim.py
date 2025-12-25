import numpy as np
import matplotlib.pyplot as plt

def solve_heat_equation_3d(Lx, Ly, Lz, Nx, Ny, Nz, kappa, source_power):
    """
    Finite Difference solver for 3D Poisson Heat Equation:
    - div(kappa * grad(T)) = -H
    """
    dx = Lx / (Nx - 1)
    dy = Ly / (Ny - 1)
    dz = Lz / (Nz - 1)
    
    # Grid initialization
    T = np.ones((Nx, Ny, Nz)) * 300.0  # Ambient temp 300K
    
    # Source Term Map (Joule Heating in Channel)
    H = np.zeros((Nx, Ny, Nz))
    # Define active region (center of fin)
    cx, cy, cz = Nx//2, Ny//2, Nz//2
    # Simple box profile for heating
    H[cx-5:cx+5, cy-2:cy+2, cz-10:cz+10] = source_power # W/m^3
    
    # Iterative Solver (SOR - Successive Over-Relaxation)
    omega = 1.8 # Relaxation factor
    max_iter = 5000
    tolerance = 1e-4
    
    for it in range(max_iter):
        T_old = T.copy()
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                for k in range(1, Nz-1):
                    # Discretized Laplacian
                    d2Tx = (T[i+1,j,k] + T[i-1,j,k]) / dx**2
                    d2Ty = (T[i,j+1,k] + T[i,j-1,k]) / dy**2
                    d2Tz = (T[i,j,k+1] + T[i,j,k-1]) / dz**2
                    
                    bg_term = (d2Tx + d2Ty + d2Tz + H[i,j,k]/kappa)
                    denom = 2*(1/dx**2 + 1/dy**2 + 1/dz**2)
                    
                    T_new = bg_term / denom
                    T[i,j,k] = (1-omega)*T[i,j,k] + omega*T_new
        
        # Boundary Conditions (Adiabatic on top, Sink on bottom)
        T[:,:,0] = 300.0 # Heat Sink at z=0 (Substrate contact)
        T[:,:,-1] = T[:,:,-2] # Adiabatic top
        
        err = np.max(np.abs(T - T_old))
        if err < tolerance:
            print(f"Converged in {it} iterations")
            break
            
    return T

if __name__ == "__main__":
    SIM_T = solve_heat_equation_3d(100e-9, 20e-9, 50e-9, 40, 10, 20, 148.0, 1e12)
    plt.imshow(SIM_T[:, 5, :].T, origin='lower', cmap='inferno')
    plt.colorbar(label='Temperature (K)')
    plt.title('Cross-section Thermal Profile')
    plt.savefig('thermal_map.png')
