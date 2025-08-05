import numpy as np
import os
from cf_tools.channel_generator import ChannelWrapper


def mmse_precode(H, power_per_user):
    return np.matmul(np.linalg.pinv(np.matmul(H, H.transpose((0, 2, 1)).conj())+1/(1e-12+power_per_user)*np.eye(H.shape[1])), H)


def cascaded_precode(H, power_per_user, instantaneous_cluster, cooperative_cluster, eta=1.0):
    G = H
    eta_value = np.random.uniform(0, 1, (G.shape[0], instantaneous_cluster))
    mask4eta = (eta_value < eta).astype(np.int32)
    mask4eta_inv = (eta_value >= eta).astype(np.int32)
    mask4instantaneous_raw = np.zeros((instantaneous_cluster, instantaneous_cluster))
    for ci in range(instantaneous_cluster):
        for cj in range(instantaneous_cluster):
            mask4instantaneous_raw[ci, cj] = 1 if int(ci/(instantaneous_cluster/cooperative_cluster)) == int(cj/(instantaneous_cluster/cooperative_cluster)) else 0
    mask4instantaneous = np.kron(mask4instantaneous_raw, np.ones((G.shape[-1], G.shape[-1])))
    Hw = ChannelWrapper(H, instantaneous_cluster, cooperative_cluster)
    B = np.zeros((H.shape[0], instantaneous_cluster, Hw.ic_size, H.shape[-1]), dtype=H.dtype)
    # C = np.zeros((H.shape[0], instantaneous_cluster, H.shape[-1], H.shape[-1]), dtype=H.dtype)
    # D = np.zeros((cooperative_cluster, H.shape[-1], H.shape[-1]), dtype=H.dtype)
    HB = np.zeros((H.shape[0], instantaneous_cluster, H.shape[-1], H.shape[-1]), dtype=H.dtype)
    K = H.shape[-1]
    for c in range(instantaneous_cluster):
        # B[:, c] = np.matmul(np.linalg.pinv(np.matmul(Hw(c), np.transpose(Hw(c), (0, 2, 1)).conj())+1/(power_per_user+1e-12)*np.eye(Hw.ic_size)), Hw(c))
        B[:, c] = np.matmul(Hw(c), np.linalg.pinv(
            np.matmul(np.transpose(Hw(c), (0, 2, 1)).conj(), Hw(c))))
        HB[:, c] = np.matmul(np.transpose(Hw(c), (0, 2, 1)).conj(), B[:, c])
    EHB = HB.mean(0)
    LinearSystem = np.zeros((H.shape[0], instantaneous_cluster*H.shape[-1], instantaneous_cluster*H.shape[-1]), dtype=H.dtype)
    ELinearSystem = np.zeros((instantaneous_cluster*H.shape[-1], instantaneous_cluster*H.shape[-1]), dtype=H.dtype)
    for ci in range(instantaneous_cluster):
        for cj in range(instantaneous_cluster):
            LinearSystem[:, ci*H.shape[-1]:(ci+1)*H.shape[-1], cj*H.shape[-1]:(cj+1)*H.shape[-1]] = (np.eye(H.shape[-1]) \
                if ci == cj else (np.expand_dims(mask4eta[:, cj], (1, 2))*(
                    (HB[:, cj])
                ) + np.expand_dims(mask4eta_inv[:, cj], (1, 2))*EHB[cj]))
            ELinearSystem[ci*H.shape[-1]:(ci+1)*H.shape[-1], cj*H.shape[-1]:(cj+1)*H.shape[-1]] = (np.eye(H.shape[-1]) \
                if ci == cj else EHB[cj])
    LinearSystem = LinearSystem * mask4instantaneous
    I = np.concatenate([np.eye(H.shape[-1]) for _ in range(instantaneous_cluster)])
    C = np.matmul(np.linalg.pinv(LinearSystem), I)
    EC = np.matmul(np.linalg.pinv(ELinearSystem), I)
    C = C.reshape(-1, instantaneous_cluster, H.shape[-1], H.shape[-1])
    EC = EC.reshape(instantaneous_cluster, H.shape[-1], H.shape[-1])
    return HB, B, C


def concatenate_precoder_double(B, C):
    precoder = np.zeros(B.shape, dtype=B.dtype)
    instantaneous_cluster = B.shape[1]
    for c in range(instantaneous_cluster):
        precoder[:, c] = np.matmul(B[:, c], C[:, c])
    return precoder.reshape(-1, B.shape[1]*B.shape[2], B.shape[-1])


def get_equivalent_channel(G, BorW, instantaneous_cluster=None):
    if len(BorW.shape) == 4:
        return np.matmul(G.reshape(-1, instantaneous_cluster, int(G.shape[1]/instantaneous_cluster), G.shape[-1]).transpose((0, 1, 3, 2)).conj(), BorW)
    else:
        return np.matmul(G.transpose(0, 2, 1).conj(), BorW)


def get_rate(G, W, power_per_user, reduce=True):
    normalized_W = W / np.linalg.norm(W, axis=(1, 2), keepdims=True)
    He = get_equivalent_channel(G, normalized_W)
    # MSE = np.linalg.norm(He-np.concatenate([np.expand_dims(np.eye(G.shape[-1]), 0)], axis=0), axis=1)**2 + np.linalg.norm(W, axis=1)**2/power_per_user
    # return -np.log2(MSE.mean(axis=0))
    He_signal = He * np.eye(G.shape[-1])
    He_interference = He - He_signal
    return np.log2(1+np.linalg.norm(He_signal, axis=1).mean(0)/(np.linalg.norm(He_interference, axis=1).mean(0)+1/power_per_user)) \
        if reduce else np.log2(1+np.linalg.norm(He_signal, axis=1)/(np.linalg.norm(He_interference, axis=1)+1/power_per_user))


def output_se(se_collection, directory):
    for schema in se_collection:
        linspace = np.linspace(0, 1, len(se_collection[schema]))
        content = '\n'.join(['{},{}'.format(se_collection[schema][i], linspace[i]) for i in range(len(se_collection[schema]))])
        with open(os.path.join(directory, schema+'.txt'), 'w') as f:
            f.write(content)


def conduct_precoding(H, power_per_user, instantaneous_cluster, cooperative_cluster, eta):
    B, C = cascaded_precode(H, power_per_user, instantaneous_cluster, cooperative_cluster, eta)
    W = concatenate_precoder_double(B, C)
    return W
