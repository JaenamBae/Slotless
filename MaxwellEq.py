import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def main():
    mu0  = 4*np.pi*1e-7
    R_i  = 30 * 1e-3
    R_r  = 30 * 1e-3
    R_m  = 33 * 1e-3
    r    = 33.5 * 1e-3
    R_s  = 40 * 1e-3
    R_so = 34 * 1e-3
    p = 2
    M_r = 1.2 / mu0
    
    C_11 =  p * np.power(R_r, p-1) + p * np.power(R_i, 2*p) / np.power(R_r, p+1)
    C_12 = -p * np.power(R_r, p-1)
    C_13 =  0
    C_14 =  p / np.power(R_r, p+1)
    
    C_21 =  np.power(R_r, p) - np.power(R_i, 2*p) / np.power(R_r, p)
    C_22 = -np.power(R_r, p)
    C_23 =  0
    C_24 = -1/np.power(R_r, p)
    
    C_31 =  0
    C_32 =  p * np.power(R_m, p-1)
    C_33 = -p * np.power(R_m, p-1) - p * np.power(R_so, 2*p) / np.power(R_m, p+1)
    C_34 = -p / np.power(R_m, p+1)
    
    C_41 =  0
    C_42 =  np.power(R_m, p)
    C_43 = -np.power(R_m, p) + np.power(R_so, 2*p) / np.power(R_m, p)
    C_44 =  1/np.power(R_m, p)
    
    F_1 =  M_r / (1 - np.power(p, 2)) - M_r
    F_2 =  M_r / (1 - np.power(p, 2)) * R_r
    F_3 = -M_r / (1 - np.power(p, 2)) + M_r
    F_4 = -M_r / (1 - np.power(p, 2)) * R_m
    
    CC = np.array([[C_11,C_12,C_13,C_14], 
                   [C_21,C_22,C_23,C_24], 
                   [C_31,C_32,C_33,C_34], 
                   [C_41,C_42,C_43,C_44]])
    FF = np.array([F_1, F_2, F_3, F_4])
    
    iCC = np.linalg.inv(CC)
    XX = np.matmul(iCC, FF)
    print(XX)
    
    Y = 2*(np.power(p, 2) - 1)*(np.power(R_i, 2*p) - np.power(R_so, 2*p))
    A_1 =  ((1-p)*(np.power(R_r, p+1) - np.power(R_m, p+1)) + (1+p)*(np.power(R_r, 1-p) - np.power(R_m, 1-p))*np.power(R_so, 2*p))* M_r / Y
    A_2 =  ((1-p)*(np.power(R_r, p+1) - np.power(R_m, p+1)) + (1+p)*(np.power(R_r, 1-p)*np.power(R_i, 2*p) - np.power(R_m, 1-p)*np.power(R_so, 2*p))) * M_r / Y
    A_3 =  ((1-p)*(np.power(R_r, p+1) - np.power(R_m, p+1)) + (1+p)*(np.power(R_r, 1-p) - np.power(R_m, 1-p))*np.power(R_i, 2*p)) * M_r / Y
    B_2 = -((1-p)*(np.power(R_r, p+1)*np.power(R_so, 2*p) - np.power(R_m, p+1)*np.power(R_i, 2*p)) + (1+p)*(np.power(R_r, 1-p) - np.power(R_m, 1-p))*np.power(R_i, 2*p)*np.power(R_so, 2*p)) * M_r / Y
    
    print(A_1, A_2, A_3, B_2)
    A_1 = XX[0]
    A_2 = XX[1]
    A_3 = XX[2]
    B_2 = XX[3]
    XX2 = np.array([A_1, A_2, A_3, B_2])
    dX = XX - XX2
    print(dX)
    
    
    theta = 2*np.arange(1000)*np.pi/1000
    Br2 = -mu0 * (p*A_2*np.power(r, p-1) - p*B_2/np.power(r, 1+p) + M_r/(1 - np.power(p, 2)) - M_r) * np.cos(p*theta)
    Bt2 =  mu0 * (p*A_2*np.power(r, p-1) + p*B_2/np.power(r, 1+p) + p*M_r/(1 - np.power(p, 2))) * np.sin(p*theta)
    
    B_3 = -A_3*np.power(R_so, 2*p)
    Br3 = -mu0 * (p*A_3*np.power(r, p-1) - p*B_3/np.power(r, 1+p)) * np.cos(p*theta)
    Bt3 =  mu0 * (p*A_3*np.power(r, p-1) + p*B_3/np.power(r, 1+p)) * np.sin(p*theta)
    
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
