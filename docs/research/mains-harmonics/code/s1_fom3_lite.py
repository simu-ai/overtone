import numpy as np
FS=4096
def smear(f, P, seglen):
    """PSD as seen through a Hann window of length seglen: convolve the fine PSD with the window's spectral kernel."""
    df = f[1]-f[0]; n = int(seglen*FS); L = int(64*FS)
    w = np.zeros(L); w[:n] = np.hanning(n)
    K = np.abs(np.fft.fft(w))**2; K = np.fft.fftshift(K); K /= K.sum()
    k0 = L//2; half = int(4/ (1/64))  # +-4 Hz kernel
    ker = K[k0-half:k0+half+1]
    return np.convolve(P, ker, mode="same")
