import os
from pathlib import Path
from scipy.special import jv, jvp
import numpy as np
from matplotlib import cm
from matplotlib.ticker import LinearLocator
import matplotlib.animation as animation
import matplotlib.pyplot as plt


def save_data(file_name, data):
    file_path = Path() / os.getcwd() / file_name
    file_path.touch()
    np.savetxt(file_path, data, delimiter=',')
    
def get_J(r, theta, B_x0, B_y0, D1, k, omega, sigma, time=0):
    K_1 = -1j*B_y0*np.cos(theta) + B_x0*np.sin(theta)
    K_2 = D1 * jv(1, k*r)
    J = -1j * omega * sigma * K_1 * K_2 * np.exp(1j*omega*time)
    return J
    
def cal_coefficient(k, a):
    gamma = k*a
    KK = np.array([[       jv(1, gamma), -np.power(a, -1)],
                   [gamma*jvp(1, gamma), +np.power(a, -1)]])
    CC = np.array([a, a])
    
    iKK = np.linalg.inv(KK)
    XX = np.matmul(iKK, CC)
    
    return XX
    
def cal_eddyloss(r, B_x0, B_y0, D1, k, omega, sigma):
    gamma = k*r   
    P_k1 = sigma * omega * omega * D1 * D1.conjugate()
    P_k2 = np.pi * (np.power(B_y0, 2) + np.power(B_x0, 2))
    P_k3 = gamma * jv(0, gamma) * jv(1, gamma.conjugate()) - gamma.conjugate() * jv(0, gamma.conjugate()) * jv(1, gamma)
    P_k4 = np.power(k.conjugate(), 2) - np.power(k, 2)
    P_eddy = P_k1 * P_k2 * (P_k3/P_k4)
    
    return P_eddy
    
def plot_xy(x, y):
    fig, ax = plt.subplots()
    ax.plot(x, y, linewidth=2.0)
    plt.show()
    
def animation_J(r, B_x0, B_y0, D1, k, omega, sigma):
    radius = np.linspace(0, r, 20)
    theta = np.linspace(0, 2*np.pi, 90)
    
    R,T = np.meshgrid(radius, theta)
    
    x = R * np.cos(T)
    y = R * np.sin(T)
    J = get_J(R, T, B_x0, B_y0, D1, k, omega, sigma)*1e-6
    
    #print(J)
    J_max = 20 #np.max(J.real)

    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})

    # Customize the z axis.
    ax.set_zlim(0, J_max)
    #ax.zaxis.set_major_locator(LinearLocator(10))
    #ax.zaxis.set_major_formatter('{x:.02f}')
    ax.set_ylabel('Y')
    ax.set_xlabel('X')
    ax.set_zlabel('J [A/mm2]')

    surf = ax.plot_surface(x, y, np.abs(J.real), cmap=cm.coolwarm, linewidth=0, antialiased=True)
    
    # Add a color bar which maps values to colors.
    #fig.colorbar(surf, shrink=0.5, aspect=5)
    
    N = 100
    f = omega/(2*np.pi)
    def update(framenumber, f, surf):
        ax.clear()
        ax.set_zlim(0, J_max)
        #ax.zaxis.set_major_locator(LinearLocator(10))
        #ax.zaxis.set_major_formatter('{x:.02f}')
        ax.set_ylabel('Y')
        ax.set_xlabel('X')
        ax.set_zlabel('J [A/mm2]')
        
        time = 1/f/N*framenumber
        #print(framenumber, time)
        J = get_J(R, T, B_x0, B_y0, D1, k, omega, sigma, time)*1e-6
        
        surf = ax.plot_surface(x, y, np.abs(J.real), cmap=cm.coolwarm, linewidth=0, antialiased=True)
        return surf
        
    ani = animation.FuncAnimation(fig, update, N, fargs=(f, surf), interval=30, blit=False)
    plt.show()
    
if __name__ == '__main__':
    #-------------------------------
    mu_0  = 4*np.pi*1e-7
    f     = 100
    sigma = 5.8*1e7
    B_x0  = 0.7
    B_y0  = 0.4
    a     = 0.5*1e-3
    a     = 0.5*1e-3
    omega = 2*np.pi*f
    
    k = np.sqrt(-1j * mu_0 * sigma * omega)
    [D1, D4] = cal_coefficient(k, a)
    
    theta = 0
    r = 50 * 1e-3
    rho = (np.arange(0, 100)/100 - 0.5) * r
    J = get_J(rho, theta, B_x0, B_y0, D1, k, omega, sigma) * 1e-6
    plot_xy(rho, abs(J.real))
    
    P_eddy = cal_eddyloss(a, B_x0, B_y0, D1, k, omega, sigma)
    print(P_eddy)
    
    # 
    animation_J(a, B_x0, B_y0, D1, k, omega, sigma)
