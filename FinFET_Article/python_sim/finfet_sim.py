import numpy as np
import matplotlib.pyplot as plt
import os

# Configurar estilo para parecer academicamente rigoroso
plt.style.use('default')
plt.rcParams.update({
    "text.usetex": False, # Evitar depedencia de latex no sistema do user se nao tiver
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 14,
    "legend.fontsize": 10,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12
})

OUTPUT_DIR = "/home/luiztiagowilcke188/Área de trabalho/Projetos/FinFET_Article/figures"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Constantes Físicas
q = 1.602e-19       # Carga elementar (C)
kB = 1.38e-23       # Constante de Boltzmann (J/K)
T = 300             # Temperatura (K)
Vth = kB * T / q    # Tensão térmica (~26mV)
epsilon_0 = 8.854e-12 
epsilon_si = 11.7 * epsilon_0
epsilon_ox = 3.9 * epsilon_0

# Parâmetros do FinFET (High Performance)
W_fin = 8e-9        # 8 nm
H_fin = 32e-9       # 32 nm
L_g = 14e-9         # 14 nm
t_ox = 1.2e-9       # 1.2 nm EOT
mu_eff = 300e-4     # Mobilidade efetiva (m^2/V.s) - ajustada para fins de simulação
n_body = 1e22       # Dopagem do corpo (m^-3)

# Modelo Compacto Simplificado (Baseado em BSIM-CMG conceitual)
def finfet_current(Vg, Vd, Vt0=0.3, DIBL=0.1, SS_ideal=60):
    # Ajuste de limiar com DIBL
    Vt = Vt0 - DIBL * Vd
    
    # Região Subthreshold
    # SS (Swing) em mV/dec
    # Id_sub ~ exp((Vg - Vt) / (n * Vth))
    n = SS_ideal / 60.0 # fator de idealidade
    
    # Região de Inversão Forte (Modelo de Lei Quadrática Modificado para FinFET)
    # W_eff = 2*H_fin + W_fin
    W_eff = 2 * H_fin + W_fin
    C_ox = epsilon_ox / t_ox # Capacitância por unidade de área
    
    beta = mu_eff * C_ox * (W_eff / L_g)
    
    V_ov = Vg - Vt
    
    # Função de suavização entre subthreshold e forte inversão
    # Usando log-exp para transição suave
    # Id = beta * Vth^2 * log^2(1 + exp(V_ov / (2*n*Vth))) 
    # Adaptação para incluir Vds
    
    # Vdsat (Saturação de velocidade)
    v_sat = 1e5 # m/s (velocidade de saturação)
    E_sat = 2 * v_sat / mu_eff
    V_dsat = (V_ov) * L_g * E_sat / (V_ov + L_g * E_sat)
    
    if V_dsat < 0: V_dsat = 0

    # Tensão efetiva de dreno
    # Vd_eff = Vd / (1 + (Vd/V_dsat)^m)^(1/m)
    import math
    
    # Cálculo unificado aproximado
    # Corrente de dreno simplificada com transição suave
    
    # Termo de Gate Overdrive suavizado
    mf = 2 * n * Vth
    V_gt_eff = mf * np.log(1 + np.exp((Vg - Vt)/mf))
    
    # Efeito de saturação
    V_ds_sat = V_gt_eff
    # V_ds_eff intercala linear e saturação suavemente
    V_ds_eff = Vd / np.power(1 + np.power(Vd/V_ds_sat, 2), 0.5) if V_ds_sat > 1e-6 else 0
    
    Id = beta * (V_gt_eff * V_ds_eff - 0.5 * V_ds_eff**2)
    
    # Correção para canal curto extremos e tunelamento (simplificado como piso)
    Id = Id + 1e-13 # Corrente de fuga mínima
    
    return Id

# Gerar Curvas Id x Vg (Transferência)
Vg_range = np.linspace(0, 1.0, 100)
Vd_values = [0.05, 1.0] # Linear e Saturação

plt.figure(figsize=(8, 6))
for Vd in Vd_values:
    Id_curves = [finfet_current(v, Vd) for v in Vg_range]
    plt.semilogy(Vg_range, Id_curves, linewidth=2, label=f'$V_{{DS}}$ = {Vd} V')

plt.title('Curva de Transferência ($I_D - V_G$) do FinFET 14nm')
plt.xlabel('Tensão de Porta $V_{GS}$ (V)')
plt.ylabel('Corrente de Dreno $I_D$ (A) [Escala Log]')
plt.grid(True, which="both", ls="-", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/id_vg_log.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 6))
for Vd in Vd_values:
    Id_curves = [finfet_current(v, Vd) for v in Vg_range]
    plt.plot(Vg_range, [i*1e6 for i in Id_curves], linewidth=2, label=f'$V_{{DS}}$ = {Vd} V')

plt.title('Curva de Transferência ($I_D - V_G$) - Escala Linear')
plt.xlabel('Tensão de Porta $V_{GS}$ (V)')
plt.ylabel('Corrente de Dreno $I_D$ ($\mu$A)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/id_vg_lin.png", dpi=300)
plt.close()

# Gerar Curvas Id x Vd (Saída)
Vd_range = np.linspace(0, 1.0, 100)
Vg_values = [0.4, 0.6, 0.8, 1.0]

plt.figure(figsize=(8, 6))
for Vg in Vg_values:
    Id_curves = [finfet_current(Vg, v) for v in Vd_range]
    plt.plot(Vd_range, [i*1e3 for i in Id_curves], linewidth=2, label=f'$V_{{GS}}$ = {Vg} V')

plt.title('Curva de Saída ($I_D - V_{DS}$) do FinFET 14nm')
plt.xlabel('Tensão de Dreno $V_{DS}$ (V)')
plt.ylabel('Corrente de Dreno $I_D$ (mA)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/id_vd.png", dpi=300)
plt.close()

# Efeito da Temperatura
T_values = [250, 300, 350, 400] # Kelvin
plt.figure(figsize=(8, 6))
for Temp in T_values:
    # Atualizar Vth e mu_eff (simplificado: mu cai com T)
    Vth_T = kB * Temp / q
    mu_eff_T = mu_eff * (300/Temp)**1.5 
    
    # Redefinir função local ou parametrizada (simulação rápida)
    beta_T = mu_eff_T * (epsilon_ox/t_ox) * ((2*H_fin+W_fin)/L_g)
    
    Id_curves = []
    for Vg in Vg_range:
        Vt_T = 0.3 - 0.5e-3 * (Temp - 300) # Vt cai com T
        mf_T = 2 * (1.1) * Vth_T
        V_gt = mf_T * np.log(1 + np.exp((Vg - Vt_T)/mf_T))
        Id = beta_T * (V_gt * 0.05) + 1e-13 * (Temp/300)**2 # Fuga aumenta
        Id_curves.append(Id)
        
    plt.semilogy(Vg_range, Id_curves, linewidth=2, label=f'T = {Temp} K')

plt.title('Variação de $I_D - V_{GS}$ com a Temperatura')
plt.xlabel('$V_{GS}$ (V)')
plt.ylabel('$I_D$ (A)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/temp_effect.png", dpi=300)
plt.close()

# Comparação Planar vs FinFET (Simulada - Efeito DIBL)
# Planar tem DIBL pior
Vg_low = 0.0
Vg_high = 1.0
Id_planar_lowVd = [finfet_current(v, 0.05, Vt0=0.35, DIBL=0.0) for v in Vg_range] # Planar Ideal
Id_planar_highVd = [finfet_current(v, 1.0, Vt0=0.35, DIBL=0.3) for v in Vg_range] # Planar Real (DIBL alto)

Id_finfet_lowVd = [finfet_current(v, 0.05, Vt0=0.3, DIBL=0.02) for v in Vg_range] # FinFET (DIBL baixo)
Id_finfet_highVd = [finfet_current(v, 1.0, Vt0=0.3, DIBL=0.02) for v in Vg_range]

plt.figure(figsize=(8, 6))
plt.semilogy(Vg_range, Id_planar_lowVd, 'r--', label='Planar $V_{DS}=0.05V$', alpha=0.5)
plt.semilogy(Vg_range, Id_planar_highVd, 'r-', label='Planar $V_{DS}=1.0V$ (Alto DIBL)')
plt.semilogy(Vg_range, Id_finfet_lowVd, 'b--', label='FinFET $V_{DS}=0.05V$', alpha=0.5)
plt.semilogy(Vg_range, Id_finfet_highVd, 'b-', label='FinFET $V_{DS}=1.0V$ (Baixo DIBL)')

plt.title('Comparação de DIBL: Planar vs FinFET')
plt.xlabel('$V_{GS}$ (V)')
plt.ylabel('$I_D$ (A)')
plt.grid(True)
plt.legend()
plt.annotate('Grande separação = Mau controle', xy=(0.2, 1e-9), xytext=(0.4, 1e-11),
             arrowprops=dict(facecolor='black', shrink=0.05))
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/dibl_comparison.png", dpi=300)
plt.close()

print("Figuras geradas com sucesso em", OUTPUT_DIR)
