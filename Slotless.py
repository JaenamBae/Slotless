import os
from pathlib import Path
from scipy.special import jv, jvp
import numpy as np
from matplotlib import cm
from matplotlib.ticker import LinearLocator
import matplotlib.animation as animation
import matplotlib.pyplot as plt

#----------------------------------------------------------------------------------------------------------------
# COMMON
mu_0   = 4*np.pi*1e-7

#----------------------------------------------------------------------------------------------------------------
# PART I -- Magnetostatic Field for Slotless BLDC Motor
def save_data(file_name, data):
    file_path = Path() / os.getcwd() / file_name
    file_path.touch()
    np.savetxt(file_path, data, delimiter=',')
    
def cal_coefficient_motor(info, n):
    R_i = info["R_i"]
    R_r = info["R_r"]
    R_m = info["R_m"]
    R_s = info["R_s"]
    R_so = info["R_so"]
    p = info["p"]
    alpha_p = info["alpha_p"]
    B_r = info["B_r"]
    mu_r1 = info["mu_r1"]
    mu_r2 = info["mu_r2"]
    mu_r3 = info["mu_r3"]
    mu_r4 = info["mu_r4"]
    
    #-------------------------------
    # 자속축이 x축에 정렬된 상태를 가정
    k1n  = (n*p + 1) * alpha_p * np.pi/(2*p)
    k2n  = (n*p - 1) * alpha_p * np.pi/(2*p)
    M_1n = np.sin(k1n) / k1n
    M_2n = np.sin(k2n) / k2n
    
    H_crn = B_r / (mu_0*mu_r2) * alpha_p * (M_1n + M_2n)
    H_ctn = B_r / (mu_0*mu_r2) * alpha_p * (M_1n - M_2n)
    
    #-------------------------------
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
    
    F_2 =  -mu_0*mu_r2*      (H_ctn + n*p*H_crn)/(1 - np.power(n*p, 2))
    F_3 =  -mu_0*mu_r1*mu_r2*(H_crn + n*p*H_ctn)/(1 - np.power(n*p, 2))
    F_4 =   mu_0*mu_r2*      (H_ctn + n*p*H_crn)/(1 - np.power(n*p, 2))
    F_5 =   mu_0*mu_r2*mu_r3*(H_crn + n*p*H_ctn)/(1 - np.power(n*p, 2))
    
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
    
    return XX
    
def cal_harmonic_field(info, r, theta, D3, E3, n, sample=1000):
    p = info["p"]
    
    #-------------------------------
    # 특정 반경에서 자속밀도 데이터 뽑기: Maxwell 과 데이터 비교 위함
    alpha  = n*p - 1
    beta   = n*p + 1
    B_r =  n*p * (D3*np.power(r, alpha) + E3*np.power(r, -beta)) * np.cos(n*p*theta)
    B_t = -n*p * (D3*np.power(r, alpha) - E3*np.power(r, -beta)) * np.sin(n*p*theta)
    
    return B_r, B_t

def plot_2d(theta, B_r, B_t):
    fig, ax = plt.subplots()
    ax.set_xlabel('theta [degE]')
    ax.set_ylabel('Flux Density [T]')
    ax.set_xlim([0, 360])
    ax.plot(theta*180/np.pi, B_r, linewidth=2.0)
    ax.plot(theta*180/np.pi, B_t, linewidth=2.0)
    plt.show()
    
def plot_vector_2d(x, y, B_x, B_y):   
    # 2D 벡터 플롯팅
    fig, ax = plt.subplots()
    ax.set_xlabel('X [mm]')
    ax.set_ylabel('Y [mm]')
    ax.set_aspect('equal','box')
    ax.quiver(x*1000, y*1000, B_x, B_y)
    plt.show()
    
    
#----------------------------------------------------------------------------------------------------------------
# PART II -- Eddy Current Field for Conductor
def cal_coefficient_conductor(k, a):
    gamma = k*a
    KK = np.array([[       jv(1, gamma), -np.power(a, -1)],
                   [gamma*jvp(1, gamma), +np.power(a, -1)]])
    CC = np.array([a, a])
    
    iKK = np.linalg.inv(KK)
    XX = np.matmul(iKK, CC)
    
    return XX
    
def get_J(r, theta, B_x0, B_y0, D1, k, omega, sigma, time=0):
    K_1 = -1j*B_y0*np.cos(theta) + B_x0*np.sin(theta)
    K_2 = D1 * jv(1, k*r)
    J = -1j * omega * sigma * K_1 * K_2 * np.exp(1j*omega*time)
    return J
    
def cal_eddyloss(r, B_x0, B_y0, D1, k, omega, sigma):
    gamma = k*r   
    P_k1 = sigma * omega * omega * D1 * D1.conjugate()
    P_k2 = np.pi * (np.power(B_y0, 2) + np.power(B_x0, 2))
    P_k3 = gamma * jv(0, gamma) * jv(1, gamma.conjugate()) - gamma.conjugate() * jv(0, gamma.conjugate()) * jv(1, gamma)
    P_k4 = np.power(k.conjugate(), 2) - np.power(k, 2)
    P_eddy = P_k1 * P_k2 * (P_k3/P_k4) / 2
    
    return P_eddy
    
def plot_J(r, theta, time):
    theta = 0
    rho = (np.arange(0, 100)/100 - 0.5) * r
    J = get_J(rho, theta, B_x0, B_y0, D1, k, omega, sigma)
    
def animation_J(r, B_x0, B_y0, D1, k, omega, sigma):
    radius = np.linspace(0, r, 20)
    theta = np.linspace(0, 2*np.pi, 90)
    
    R,T = np.meshgrid(radius, theta)
    
    x = R * np.cos(T)
    y = R * np.sin(T)
    J = get_J(R, T, B_x0, B_y0, D1, k, omega, sigma)*1e-6
    
    #print(J)
    J_max = 100 #np.max(J.real)

    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})

    # Customize the z axis.
    ax.set_zlim(0, J_max)
    #ax.zaxis.set_major_locator(LinearLocator(10))
    #ax.zaxis.set_major_formatter('{x:.02f}')
    ax.set_xlabel('X [mm]')
    ax.set_ylabel('Y [mm]')
    ax.set_zlabel('J [A/mm2]')

    surf = ax.plot_surface(x*1000, y*1000, np.abs(J.real), cmap=cm.coolwarm, linewidth=0, antialiased=True)
    
    # Add a color bar which maps values to colors.
    #fig.colorbar(surf, shrink=0.5, aspect=5)
    
    N = 100
    f = omega/(2*np.pi)
    def update(framenumber, f, surf):
        ax.clear()
        ax.set_zlim(0, J_max)
        #ax.zaxis.set_major_locator(LinearLocator(10))
        #ax.zaxis.set_major_formatter('{x:.02f}')
        ax.set_xlabel('X [mm]')
        ax.set_ylabel('Y [mm]')
        ax.set_zlabel('J [A/mm2]')
        
        time = 1/f/N*framenumber
        #print(framenumber, time)
        J = get_J(R, T, B_x0, B_y0, D1, k, omega, sigma, time)*1e-6
        
        surf = ax.plot_surface(x*1000, y*1000, np.abs(J.real), cmap=cm.coolwarm, linewidth=0, antialiased=True)
        return surf
        
    ani = animation.FuncAnimation(fig, update, N, fargs=(f, surf), interval=30, blit=False)
    plt.show()
    
def plot_loss(orders, loss):
    fig, ax = plt.subplots()
    ax.set_xlabel('Harmonic order')
    ax.set_ylabel('AC loss [Watt]')
    ax.bar(orders, loss)
    plt.show()
    
def main():
    #-------------------------------
    # 모터 사양
    p       = 10
    alpha_p = 1
    
    # 형상 치수
    L_stk = 19.0 * 1e-3
    R_i   = 28.75 * 1e-3
    R_r   = 47.5 * 1e-3
    R_m   = 57.5 * 1e-3
    R_s   = 60.0 * 1e-3
    R_so  = 63.5 * 1e-3
    g     = R_s - R_m
    r     = R_m + g/2
    #r     = R_m
    
    #-------------------------------
    # 재질 사양
    B_r   = 1.12
    mu_r1 = 3000
    mu_r2 = 1.05
    mu_r3 = 1
    mu_r4 = 3000
    
    info = {
        "R_i": R_i, 
        "R_r": R_r, 
        "R_m": R_m, 
        "R_s": R_s, 
        "R_so": R_so, 
        "p": p, 
        "alpha_p": alpha_p,
        "B_r": B_r,
        "mu_r1": mu_r1,
        "mu_r2": mu_r2,
        "mu_r3": mu_r3,
        "mu_r4": mu_r4
    }
    
    #-------------------------------
    # 공극 중앙에서의 자속밀도(법선, 접선) 파형 플롯팅
    nSample = 3600   # 샘플링 데이터 수
    theta = 2*np.arange(nSample)*np.pi/nSample
    B_r = np.zeros(nSample)
    B_t = np.zeros(nSample)
    #print(len(B_r))
    
    nHarmonics = 5  # 해석에 고려된 고조파 갯수
                    # 홀수 고려파만 고려되므로최대 차수는 2*nHarmonics + 1 이다
    B_rm = np.zeros(nHarmonics)
    B_tm = np.zeros(nHarmonics)
    
    for i in range(nHarmonics):
        n = i*2 + 1
        XX = cal_coefficient_motor(info, n)
        D3 = XX[4]
        E3 = XX[5]
        B_rn, B_tn = cal_harmonic_field(info, r, theta, D3, E3, n)
        B_rm[i] = max(B_rn)
        B_tm[i] = max(B_tn)
        
        B_r = B_r + B_rn
        B_t = B_t + B_tn
    
    plot_2d(theta, B_r, B_t)
    return
    #save_data("SPMSM_Br.csv", B_r)
    #save_data("SPMSM_Bt.csv", B_t)
    
    #-------------------------------
    # 공극에서 자속 벡터 플롯팅
    radius = np.linspace(R_m, R_s, 5)
    theta = np.linspace(0, 2*np.pi, 360)
    
    R, T = np.meshgrid(radius, theta)
    
    x = R * np.cos(T)
    y = R * np.sin(T)
    
    B_r = np.zeros(R.shape)
    B_t = np.zeros(T.shape)
    for i in range(nHarmonics):
        n = i*2 + 1
        XX = cal_coefficient_motor(info, n)
        D3 = XX[4]
        E3 = XX[5]
        B_rn, B_tn = cal_harmonic_field(info, R, T, D3, E3, n)
        
        B_r = B_r + B_rn
        B_t = B_t + B_tn
        
    # 직교좌표계 변환
    B_x = B_r * np.cos(T) - B_t * np.sin(T)
    B_y = B_r * np.sin(T) + B_t * np.cos(T)
    plot_vector_2d(x, y, B_x, B_y)
    
    #-------------------------------
    #-------------------------------
    # 도체 사양
    a     = 0.6*1e-3
    sigma = 5.8*1e7
    f     = 566
    nConductors = 180
    
    #-------------------------------
    print("Fundamental of Current Density")
    B_x0 = abs(B_rm[0])
    B_y0 = abs(B_tm[0])
    print("Bxm:{}, Bym:{}".format(B_x0, B_y0))
    omega = 2*np.pi*f
    k = np.sqrt(-1j * mu_0 * sigma * omega)
    [D1, D4] = cal_coefficient_conductor(k, a)
    animation_J(a, B_x0, B_y0, D1, k, omega, sigma)
    
    P_eddy = np.zeros(nHarmonics)
    for i in range(nHarmonics):
        fn    = f * (i*2 + 1)
        B_x0  = abs(B_rm[i])
        B_y0  = abs(B_tm[i])
        omega = 2*np.pi*fn
        k = np.sqrt(-1j * mu_0 * sigma * omega)
        
        [D1, D4] = cal_coefficient_conductor(k, a)
        
        P_eddy[i] = cal_eddyloss(a, B_x0, B_y0, D1, k, omega, sigma).real * L_stk * nConductors
        print("Harmonic Orders:{}, Bx:{}, By:{}, AC loss:{}".format(2*i+1, B_x0, B_y0, P_eddy[i]))
    
    orders = np.arange(nHarmonics)*2 + 1
    plot_loss(orders, P_eddy.real)
    Sum_eddy = np.sum(P_eddy.real)
    print("Total AC Losses in conductors: {}".format(Sum_eddy))
    
if __name__ == '__main__':
    main()