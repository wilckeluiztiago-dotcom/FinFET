import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import inv
import scipy.constants as const

# --- CONSTANTS ---
hbar = const.hbar
m0 = const.m_e
q = const.e
kB = const.k
T = 300.0
beta = 1.0 / (kB * T)
EPS_SI = 11.7 * const.epsilon_0
EPS_OX = 3.9 * const.epsilon_0

# --- DEVICE PARAMETERS ---
L_channel = 20e-9  # 20 nm
W_fin = 8e-9       # 8 nm
H_fin = 30e-9      # 30 nm
t_ox = 1.5e-9      # 1.5 nm EOT
N_points = 50      # Grid points along transport direction
dx = L_channel / N_points
m_eff = 0.19 * m0  # Transverse effective mass

# --- HAMILTONIAN SETUP ---
t0 = hbar**2 / (2 * m_eff * dx**2)

def build_hamiltonian(U_pot):
    """
    Constructs the 1D effective mass Hamiltonian matrix.
    U_pot: Electrostatic potential array (1D)
    """
    H = np.zeros((N_points, N_points))
    for i in range(N_points):
        H[i, i] = 2 * t0 + U_pot[i]
        if i > 0:
            H[i, i-1] = -t0
        if i < N_points - 1:
            H[i, i+1] = -t0
    return H

# --- SELF ENERGY ---
def self_energy(E, eta=1e-9j):
    """
    Calculates surface Green's function for semi-infinite leads
    using analytical solution for 1D chain.
    """
    ka = np.arccos(1 - (E + eta)/(2*t0))
    # This is a simplified analytic form for demonstration
    Sigma = -t0 * np.exp(1j * ka)
    return Sigma

# --- GREEN'S FUNCTION ---
def compute_greens_function(E, H, Sigma_S, Sigma_D):
    """
    Computes Retarded Green's Function G^R = [EI - H - S_S - S_D]^-1
    """
    size = H.shape[0]
    Self_Energy_Matrix = np.zeros((size, size), dtype=complex)
    Self_Energy_Matrix[0, 0] = Sigma_S
    Self_Energy_Matrix[-1, -1] = Sigma_D
    
    GR = inv((E * np.eye(size)) - H - Self_Energy_Matrix)
    return GR

# --- NEGF MAIN LOOP ---
def negf_simulation(Vg, Vd):
    """
    Main simulation loop for a bias point.
    """
    # Initial Potential Guess (Linear Drop)
    U = np.linspace(0, -Vd, N_points)
    # Gate Control (Simplified Capacitive Coupling)
    U += -Vg 

    # Energy Grid integration
    E_grid = np.linspace(-2.0, 2.0, 200)
    dE = E_grid[1] - E_grid[0]
    
    current_density = []
    
    # ... (Self-consistent loop would go here) ...
    # For demonstration, we calculate Transmission T(E) once
    
    Total_Current = 0.0
    
    for E in E_grid:
        Sigma_S = self_energy(E)
        Sigma_D = self_energy(E - (-q*Vd)) # Shifted by drain bias
        
        H = build_hamiltonian(U)
        GR = compute_greens_function(E, H, Sigma_S, Sigma_D)
        GA = GR.conjugate().T
        
        Gamma_S = 1j * (Sigma_S - Sigma_S.conjugate())
        Gamma_D = 1j * (Sigma_D - Sigma_D.conjugate())
        
        # Broadening matrices (only non-zero at boundaries)
        Gam_S_Mat = np.zeros_like(GR); Gam_S_Mat[0,0] = Gamma_S
        Gam_D_Mat = np.zeros_like(GR); Gam_D_Mat[-1,-1] = Gamma_D
        
        # Transmission
        T_E = np.trace(Gam_S_Mat @ GR @ Gam_D_Mat @ GA).real
        
        # Fermi Functions
        fS = 1 / (1 + np.exp((E - 0)/ (kB*T/q))) # Source Fermi level at 0
        fD = 1 / (1 + np.exp((E - (-Vd))/ (kB*T/q)))
        
        Total_Current += (2*q/const.h) * T_E * (fS - fD) * dE

    return Total_Current

# --- PLOTTING ---
def plot_iv_curves():
    Vgs = np.linspace(0.0, 1.0, 11)
    Ids = []
    for vg in Vgs:
        Ids.append(negf_simulation(vg, 0.6))
        
    plt.figure()
    plt.semilogy(Vgs, Ids, 'o-')
    plt.xlabel('Gate Voltage (V)')
    plt.ylabel('Drain Current (A)')
    plt.title('FinFET Transfer Characteristics (NEGF)')
    plt.grid(True)
    plt.savefig('output_iv.png')

if __name__ == '__main__':
    print("Starting NEGF Simulation...")
    plot_iv_curves()
    print("Simulation Complete.")
