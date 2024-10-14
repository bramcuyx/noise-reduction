from nmf import nmf
import numpy as np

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

