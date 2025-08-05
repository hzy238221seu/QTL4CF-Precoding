from numpy import sqrt, log10, diag
from numpy.linalg import norm
import numpy as np
import matplotlib.pyplot as plt


def complex_normal(Ni, Nj):
    return 1 / sqrt(2) * (np.random.standard_normal((Ni, Nj)) + 1j * np.random.standard_normal((Ni, Nj)))


def herm(x):
    return x.conj().T


def generate_scenario(K, L, zone=(60, 50), plot=False, benchmark=False):
    """ Circular service area of radius r1.
        The stripe is wrapped around the perimeter.
        Users are drawn in a concentric circle of radius r2
    """
    # Bandwidth
    B = 20 * 10 ** 6
    # Noise figure (dB)
    noiseFigure = 7
    # Noise power (dBm)
    N0 = -174 + 10 * log10(B) + noiseFigure
    # Pathloss exponent
    PL_exp = 3.67
    # Frequency (GHz)
    f_c = 2
    # Average channel gain in dB at a reference distance of 1 meter.
    G_const = -22.7 - 26 * log10(f_c)

    if benchmark is False:
        cart_TX = []
        mesh = np.linspace(-zone[0], zone[0], int(np.sqrt(L)))
        for i in range(int(np.sqrt(L))):
            for j in range(int(np.sqrt(L))):
                cart_TX.append([mesh[i], mesh[j]])
        cart_TX = np.array(cart_TX).transpose((1, 0))

        x_Rx = np.random.uniform(-zone[1], zone[1], K)
        y_Rx = np.random.uniform(-zone[1], zone[1], K)
        cart_RX = np.array([x_Rx, y_Rx])

    else:
        r_lim = (60, 50)
        # Positions of TXs and RXs (in meters, polar coordinates)
        r1 = r_lim[0]
        r2 = r_lim[1]
        r2_RX = np.random.rand(K) * r2 ** 2
        theta_RX = np.random.rand(K) * 2 * np.pi
        polar_RX = [np.array([sqrt(r2_RX[k]), theta_RX[k]]) for k in range(K)]
        theta_TX = np.linspace(0, 2 * np.pi, L + 1)
        polar_TX = [np.array([r1, theta]) for theta in theta_TX[:L]]

        # Transform to cartesian coordinates
        x_RX = [polar_RX[k][0] * np.cos(polar_RX[k][1]) for k in range(K)]
        y_RX = [polar_RX[k][0] * np.sin(polar_RX[k][1]) for k in range(K)]
        cart_RX = np.array([x_RX, y_RX])
        x_TX = [polar_TX[l][0] * np.cos(polar_TX[l][1]) for l in range(L)]
        y_TX = [polar_TX[l][0] * np.sin(polar_TX[l][1]) for l in range(L)]
        cart_TX = np.array([x_TX, y_TX])

    # TX-RX distances (including 10m height difference)
    D = np.zeros((K, L))
    for l in range(L):
        for k in range(K):
            D[k, l] = np.sqrt(norm(cart_RX[:, k] - cart_TX[:, l]) ** 2 + 10 ** 2)

    # Channel gain (normalized by noise power)
    GdB = G_const - PL_exp * 10 * log10(D) - N0
    R = 10 ** (GdB / 10)

    # Plot
    if plot == True:
        plt.figure()
        plt.plot(cart_TX[0, :], cart_TX[1, :], 'o')
        plt.plot(cart_RX[0, :], cart_RX[1, :], 's')
        plt.axis('equal')
        plt.xlabel('x [m]')
        plt.ylabel('y [m]')
        plt.grid()
        plt.show()
    return R


def get_channel_realizations(R, N_sim, N=1, kappa=0):
    K, L = R.shape[0], R.shape[1]
    H_list = []
    for _ in range(N_sim):
        H = np.zeros((K, L * N), dtype=complex)
        for l in range(L):
            H_iid = complex_normal(K, N)
            H_Rician = sqrt(kappa / (1 + kappa)) + sqrt(1 / (1 + kappa)) * H_iid
            H[:, l * N:(l + 1) * N] = diag(sqrt(R[:, l])) @ H_Rician
        H_list.append(H.T.tolist())
    return np.array(H_list)


class ChannelWrapper:
    def __init__(self, H, instantaneous_cluster, cooperative_cluster):
        self.H = H
        self.ic_size = int((H.shape[1] if len(H.shape) == 3 else H.shape[0]) / instantaneous_cluster)
        self.cc_size = int((H.shape[1] if len(H.shape) == 3 else H.shape[0]) / cooperative_cluster)
        self.instantaneous = True

    def ic(self):
        self.instantaneous = True

    def cc(self):
        self.instantaneous = False

    def __call__(self, *args):
        if len(args) == 1:
            if self.instantaneous:
                return self.H[:, args[0] * self.ic_size:(args[0] + 1) * self.ic_size] \
                    if len(self.H.shape) == 3 else self.H[args[0] * self.ic_size:(args[0] + 1) * self.ic_size]
            else:
                return self.H[:, args[0] * self.cc_size:(args[0] + 1) * self.cc_size] \
                    if len(self.H.shape) == 3 else self.H[args[0] * self.cc_size:(args[0] + 1) * self.cc_size]
        else:
            if self.instantaneous:
                return self.H[:, args[0] * self.ic_size:(args[0] + 1) * self.ic_size, args[1]] \
                    if len(self.H.shape) == 3 else self.H[args[0] * self.ic_size:(args[0] + 1) * self.ic_size, args[1]]
            else:
                return self.H[:, args[0] * self.cc_size:(args[0] + 1) * self.cc_size, args[1]] \
                    if len(self.H.shape) == 3 else self.H[args[0] * self.cc_size:(args[0] + 1) * self.cc_size, args[1]]

    def validate(self, H):
        return self.H is H


def get_uniform_phase_noise(square_sigma, cluster, cluster_size, N_sim=None):
    return np.expand_dims(
        np.kron(np.exp(1j * np.random.uniform(-np.sqrt(square_sigma * 12), np.sqrt(square_sigma * 12), cluster)),
                np.ones((cluster_size,))), 1) if N_sim is None \
        else np.expand_dims(np.kron(
        np.exp(1j * np.random.uniform(-np.sqrt(square_sigma * 12), np.sqrt(square_sigma * 12), (N_sim, cluster))),
        np.ones((1, cluster_size))), -1)


def get_gaussian_phase_noise(square_sigma, cluster, cluster_size, N_sim=None):
    return np.expand_dims(
        np.kron(np.exp(1j * np.random.normal(0, np.sqrt(square_sigma), cluster)), np.ones((cluster_size,))),
        1) if N_sim is None \
        else np.expand_dims(
        np.kron(np.exp(1j * np.random.normal(0, np.sqrt(square_sigma), (N_sim, cluster))), np.ones((1, cluster_size))),
        -1)


if __name__ == '__main__':
    R = generate_scenario(7, 64)
    # H = get_channel_realizations(R, 100)
    # P = get_uniform_phase_noise((np.pi/12)**2/12, 4, 16, 100)
    # G = H*P
    # Gw = ChannelWrapper(G, 4, 2)
    P = get_uniform_phase_noise((np.pi) ** 2 / 12, 4, 1, 100)
    print('done.')
