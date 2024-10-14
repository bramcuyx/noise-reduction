from nmf import nmf
import numpy as np
from numba import njit

test = np.random.rand(100, 100)
B, G = nmf.nmf_approximation(test, rank=25, maxiter=500, alpha=1e-2, beta=1e-8)

# Start with activity detection on a fixed chunk of spectrogram
# 10s, 128 fft bins, 64 bins overlap, 48khz sampling rate
# 10s = 480000 samples ==> this corresponds to 7500 frames of 

def estimate_mask(spectrogram, method = 'nmf', rank = 25, maxiter = 500, alpha = 1e-2, beta = 1e-8):
    # Generate docstrung
    '''
    Estimate the mask of the signal in a spectrogram
    
    Parameters
    ----------
    spectrogram: np.array
        The spectrogram to estimate the mask on
    method: str
        The method to use to estimate the mask
    rank: int
        The rank of the NMF decomposition
    maxiter: int
        The maximum number of iterations
    alpha: float
        The alpha parameter of the NMF
    beta: float
        The beta parameter of the NMF

    Returns 
    -------
    mask: np.array
        The mask of the signal in the spectrogram
    '''
    if method == 'nmf':
        # Estimate the mask using NMF
        B, G = nmf.nmf_approximation(spectrogram, rank=rank, maxiter=maxiter, alpha=alpha, beta=beta)
        # Order the dictionary and activation matrix by the energy of the dictionary
        B_ordered = B[:,np.argsort(np.sum(B**2, axis= 0)*np.sum(G, axis= 1))]
        G_ordered = G[np.argsort(np.sum(B**2, axis= 0)*np.sum(G, axis= 1)),:]
        
        # Get the low rank reconstucted spectrogram --> assumption here is that noise shows up as high total energy
        reconstruction = np.log10(B_ordered[:,0:10]@G_ordered[0:10,:])
        
        # Find outliers 
        mu = reconstruction.mean(axis = 1)
        sig = reconstruction.std(axis = 1)
        
        boundary = mu + 1.5*sig # frequency dependent boundary
        
        # Create the mask
        mask = reconstruction>boundary[:,np.newaxis]

    return mask

@njit
def wiener_filter(spectrogram, vad, alpha=0.1, Xi=1e-4, beta=0.92, verbose=False):
    '''
    Apply a wiener filter to a spectrogram
    
    Parameters
    ----------
    spectrogram: np.array
        The spectrogram to apply the wiener filter to
    mask: np.array
        The activity detection mask
    alpha: float
        The alpha parameter of the wiener filter
    Xi: float
        The Xi parameter of the wiener filter
    beta: float
        The beta parameter of the wiener filter
    verbose: bool
        Whether to return the intermediate steps of the wiener filter
    
        
    Returns
    -------
    signal_estimate: np.array
        The estimated signal after applying the wiener filter
    If verbose is True:
    wiener_filt: np.array
        The wiener filter
    sig_s: np.array 
        The signal estimate
    sig_n: np.array
        The noise estimate
    
    '''
    sig_n = np.zeros(spectrogram.shape)
    sig_s = np.zeros(spectrogram.shape)
    NFFT = spectrogram.shape[0]
    Nframes = spectrogram.shape[1]
    signal_estimate = np.zeros((NFFT, Nframes), dtype=np.complex128)
    wiener_filt = np.zeros((NFFT, Nframes), dtype=np.complex128)
    
    for i in range(Nframes):
        for j in range(NFFT):
            if mask[j,i] == 1:
                sig_n[j,i] = sig_n[j,i-1]
            else:
                sig_n[j,i] = alpha * sig_n[j,i-1] + (1-alpha) * np.abs(spectrogram[j,i])**2
            
            # Decission-directed approach
            sig_s[j,i] = np.maximum( beta * np.abs(signal_estimate[j,i-1])**2 + (1-beta) * (np.abs(spectrogram[j,i])**2 - sig_n[j,i]), Xi*sig_n[j,i])
            wiener_filt[j,i] = sig_s[j,i] / (sig_s[j,i] + sig_n[j,i])
            signal_estimate[j,i] = wiener_filt[j,i] * spectrogram[j,i]
    
    if verbose:
        return signal_estimate, wiener_filt, sig_s, sig_n
    
    return signal_estimate