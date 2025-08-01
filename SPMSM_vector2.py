import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def save_data(file_name, data):
    file_path = Path() / os.getcwd() / file_name
    file_path.touch()
    np.savetxt(file_path, data, delimiter=',')

def main():
    #-------------------------------
    mu_0   = 4*np.pi*1e-7
    
    #-------------------------------
    R_i   = 25 * 1e-3
    R_r   = 30 * 1e-3
    R_m   = 33 * 1e-3
    R_s   = 38 * 1e-3
    R_so  = 50 * 1e-3
    g     = R_s - R_m
    r     = R_m + g/2
    
    #-------------------------------
    p     = 2
    mu_r1 = 3000
    mu_r2 = 1.05
    mu_r3 = 1
    mu_r4 = 3000
    
    M_rn  = 1.2 / (mu_0 / mu_r2)
    M_tn  = 0
    
    #-------------------------------
    n = 1
    alpha  = n*p - 1
    beta   = n*p + 1
    
    #-------------------------------
    C_11 =  np.power(R_i, alpha + beta)
    C_12 =  1
    
    C_21 =  np.power(R_r,  alpha)
    C_22 =  np.power(R_r, -beta)
    C_23 = -np.power(R_r,  alpha)
    C_24 = -np.power(R_r, -beta)
    
    C_31 =  mu_r2 * np.power(R_r,  alpha)
    C_32 = -mu_r2 * np.power(R_r, -beta)
    C_33 = -mu_r1 * np.power(R_r,  alpha)
    C_34 =  mu_r1 * np.power(R_r, -beta)
    
    C_43 =  np.power(R_m,  alpha)
    C_44 =  np.power(R_m, -beta)
    C_45 = -np.power(R_m,  alpha)
    C_46 = -np.power(R_m, -beta)
    
    C_53 =  mu_r3 * np.power(R_m,  alpha)
    C_54 = -mu_r3 * np.power(R_m, -beta)
    C_55 = -mu_r2 * np.power(R_m,  alpha)
    C_56 =  mu_r2 * np.power(R_m, -beta)
    
    C_65 =  np.power(R_s,  alpha)
    C_66 =  np.power(R_s, -beta)
    C_67 = -np.power(R_s,  alpha)
    C_68 = -np.power(R_s, -beta)
    
    C_75 =  mu_r4 * np.power(R_s,  alpha)
    C_76 = -mu_r4 * np.power(R_s, -beta)
    C_77 = -mu_r3 * np.power(R_s,  alpha)
    C_78 =  mu_r3 * np.power(R_s, -beta)
    
    C_87 =  np.power(R_so, alpha + beta)
    C_88 =  1
    
    F_2 =  -mu_0      *(M_tn + n*p*M_rn)/(1 - np.power(n*p, 2))
    F_3 =  -mu_0*mu_r1*(M_rn + n*p*M_tn)/(1 - np.power(n*p, 2))
    F_4 =   mu_0      *(M_tn + n*p*M_rn)/(1 - np.power(n*p, 2))
    F_5 =   mu_0*mu_r3*(M_rn + n*p*M_tn)/(1 - np.power(n*p, 2))
    
    CC = np.array([[C_11, C_12,    0,    0,    0,    0,    0,    0], 
                   [C_21, C_22, C_23, C_24,    0,    0,    0,    0], 
                   [C_31, C_32, C_33, C_34,    0,    0,    0,    0], 
                   [   0,    0, C_43, C_44, C_45, C_46,    0,    0],
                   [   0,    0, C_53, C_54, C_55, C_56,    0,    0],
                   [   0,    0,    0,    0, C_65, C_66, C_67, C_68],
                   [   0,    0,    0,    0, C_75, C_76, C_77, C_78],
                   [   0,    0,    0,    0,    0,    0, C_87, C_88]])
    FF =  np.array([   0,  F_2,  F_3,  F_4,  F_5,    0,    0,    0])
    
    iCC = np.linalg.inv(CC)
    XX = np.matmul(iCC, FF)
    print(XX)
    
    D_1 = XX[0]
    E_1 = XX[1]
    D_2 = XX[2]
    E_2 = XX[3]
    D_3 = XX[4]
    E_3 = XX[5]
    D_4 = XX[6]
    E_4 = XX[7]
    
    #-------------------------------
    theta = 2*np.arange(1000)*np.pi/1000
    B_r2 =  n*p * (D_2*np.power(r, alpha) + E_2*np.power(r, -beta) - mu_0*((M_tn + n*p*M_rn) / (1 - np.power(p, 2)))) * np.cos(p*theta)
    B_t2 = -n*p * (D_2*np.power(r, alpha) - E_2*np.power(r, -beta) - mu_0*((M_rn + n*p*M_tn) / (1 - np.power(p, 2)))) * np.sin(p*theta)
    
    B_r3 =  n*p * (D_3*np.power(r, alpha) + E_3*np.power(r, -beta)) * np.cos(p*theta)
    B_t3 = -n*p * (D_3*np.power(r, alpha) - E_3*np.power(r, -beta)) * np.sin(p*theta)
    
    
    print(np.max(B_r2), np.max(B_t2 / mu_r2))
    print(np.max(B_r3), np.max(B_t3 / mu_r3))
    fig, ax = plt.subplots()

    #ax.set(xlim=(0, 8), xticks=np.arange(1, 8), ylim=(0, 8), yticks=np.arange(1, 8))
    ax.plot(theta*180/np.pi, B_r3, linewidth=2.0)
    plt.show()
    
    save_data("SPMSM_Br.csv", B_r3)
    save_data("SPMSM_Bt.csv", B_t3)
        

if __name__ == '__main__':
    main()
