import numpy as np
import torch
import torch.nn as nn
from fourier.transforms import DFT
from ff_safe import FourierFlowSafe


class DFTPorFase(nn.Module):
    """Una DFT de n por fase sobre una fila (fase 0 | fase 1 | ...) de g*n muestras.

    Salida (N, 2, g*c) con c = n//2 + 1: fila 0 = [Re_0 | Re_1 | ...], fila 1 = [Im_0 | Im_1 | ...].
    Aplanada da [Re_a, Re_b, Re_c | Im_a, Im_b, Im_c], asi que el corte del acople (k = g*c) separa Re de Im
    igual que en el modo por canal. Cada bloque es exactamente la DFT del modo por canal.
    """

    def __init__(self, g, n=49):
        super().__init__()
        self.g, self.n = g, n
        self.dft = DFT(N_fft=n)
        self.c = self.dft.crop_size

    def forward(self, x):
        if len(x.shape) == 1:
            x = x.reshape((1, -1))
        partes = [self.dft(x[:, j * self.n:(j + 1) * self.n])[0] for j in range(self.g)]  # (N, 2, c) cada una
        return torch.cat(partes, dim=2), None, 0

    def inverse(self, z):
        z = z.view((-1, 2, self.g * self.c))
        partes = [self.dft.inverse(z[:, :, j * self.c:(j + 1) * self.c].contiguous()) for j in range(self.g)]
        return torch.cat(partes, dim=1)


class FourierFlowFase(FourierFlowSafe):
    """FourierFlowSafe con una DFT por fase. Misma red (SpectralFilter); solo cambia el orden de entrada.

    El vector espectral tiene g*(n+1) componentes; se construye con fft_size = g*(n+1) - 1 para que
    d + 1 y k = d//2 + 1 = g*c coincidan con ese vector.
    """

    def __init__(self, hidden, g, n_flows, n=49, normalize=True):
        c = n // 2 + 1
        super().__init__(hidden=hidden, fft_size=2 * g * c - 1, n_flows=n_flows, normalize=normalize)
        self.g, self.n_fase = g, n
        self.FourierTransform = DFTPorFase(g, n)

    def fit(self, X, *args, **kwargs):
        # FourierFlowSafe.fit fija self.d = X.shape[1] (= g*n); aqui d debe seguir siendo 2*g*c - 1.
        return _fit_fase(self, X, 2 * self.g * self.FourierTransform.c - 1, *args, **kwargs)


def _fit_fase(modelo, X, d_espectral, epochs=500, batch_size=128, learning_rate=1e-3,
              display_step=100, eps=1e-6, gamma=0.999, al_paso=None):
    """Copia de FourierFlowSafe.fit salvo self.d / self.k (que quedan en la dimension espectral)."""
    X_train = torch.from_numpy(np.array(X)).float()

    X_train_spectral = modelo.FourierTransform(X_train)[0]
    modelo.fft_mean = torch.mean(X_train_spectral, dim=0)
    modelo.fft_std = torch.clamp(torch.std(X_train_spectral, dim=0), min=eps)

    modelo.d = d_espectral
    modelo.k = int(np.floor(d_espectral / 2))

    optim = torch.optim.Adam(modelo.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optim, gamma)

    losses = []
    for step in range(epochs):
        optim.zero_grad()
        z, log_pz, log_jacob = modelo(X_train)
        loss = (-log_pz - log_jacob).mean()
        losses.append(loss.detach().numpy())
        loss.backward()
        optim.step()
        scheduler.step()
        if al_paso is not None:
            al_paso(step + 1)

        if (step % display_step == 0) or (step == epochs - 1):
            print("step: %d / %d \t loss: %.3f" % (step, epochs, loss))

    print("Finished training!")
    return losses
