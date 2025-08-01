import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def main():
    mu0  = 4*np.pi*1e-7
    R_i  = 25 * 1e-3
    R_r  = 30 * 1e-3
    R_m  = 33 * 1e-3
    r    = 33.5 * 1e-3
    R_s  = 34 * 1e-3
    R_so = 50 * 1e-3
    p = 2
    M_r = 1.2 / mu0
    mu_r = 3000
    
    C_11 =  np.power(R_r, 2*p)
    C_12 =  1
    
    C_21 =  mu_r * np.power(R_r,  (p-1))
    C_22 = -mu_r * np.power(R_r, -(p+1))
    C_23 = -np.power(R_r,  (p-1))
    C_24 =  np.power(R_r, -(p+1))
    
    C_31 =  np.power(R_r,  (p-1))
    C_32 =  np.power(R_r, -(p+1))
    C_33 = -np.power(R_r,  (p-1))
    C_34 = -np.power(R_r, -(p+1))
    
    C_43 =  np.power(R_m,  (p-1))
    C_44 = -np.power(R_m, -(p+1))
    C_45 = -np.power(R_m,  (p-1))
    C_46 =  np.power(R_m, -(p+1))
    
    C_53 =  np.power(R_m,  (p-1))
    C_54 =  np.power(R_m, -(p+1))
    C_55 = -np.power(R_m,  (p-1))
    C_56 = -np.power(R_m, -(p+1))
    
    C_65 =  np.power(R_s,  (p-1))
    C_66 = -np.power(R_s, -(p+1))
    C_67 = -mu_r*np.power(R_s,  (p-1))
    C_68 =  mu_r*np.power(R_s, -(p+1))
    
    C_75 =  np.power(R_s,  (p-1))
    C_76 =  np.power(R_s, -(p+1))
    C_77 = -np.power(R_s,  (p-1))
    C_78 = -np.power(R_s, -(p+1))
    
    C_87 =  np.power(R_so, 2*p)
    C_88 =  1
    
    F_2 =  p*M_r / (1 - np.power(p, 2))
    F_3 =    M_r / (1 - np.power(p, 2))
    F_4 = -p*M_r / (1 - np.power(p, 2))
    F_5 =   -M_r / (1 - np.power(p, 2))
    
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
    
    A_1 = XX[0]
    B_1 = XX[1]
    A_2 = XX[2]
    B_2 = XX[3]
    A_3 = XX[4]
    B_3 = XX[5]
    A_4 = XX[6]
    B_4 = XX[7]
    
    theta = 2*np.arange(1000)*np.pi/1000
    Br2 = -mu0 * (p*A_2*np.power(r, p-1) - p*B_2*np.power(r, -(1+p)) + np.power(p, 2)/(1 - np.power(p, 2))*M_r) * np.cos(p*theta)
    Bt2 =  mu0 * (p*A_2*np.power(r, p-1) + p*B_2*np.power(r, -(1+p)) + p/(1 - np.power(p, 2))*M_r) * np.sin(p*theta)
    
    Br3 = -mu0 * (p*A_3*np.power(r, p-1) - p*B_3*np.power(r, -(1+p))) * np.cos(p*theta)
    Bt3 =  mu0 * (p*A_3*np.power(r, p-1) + p*B_3*np.power(r, -(1+p))) * np.sin(p*theta)
    
    #print(Br2, Br3)
    print(np.max(Br2),np.max(Bt2))
    print(np.max(Br3),np.max(Bt3))
    #print(Br)
    fig, ax = plt.subplots()

    #ax.set(xlim=(0, 8), xticks=np.arange(1, 8), ylim=(0, 8), yticks=np.arange(1, 8))
    ax.plot(theta*180/np.pi, Br3, linewidth=2.0)
    plt.show()
        

if __name__ == '__main__':
    main()
