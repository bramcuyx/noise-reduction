from nmf import nmf
import numpy as np
from numba import njit
from noise_reduction.read_audio import read_spectrogram


# Start with activity detection on a fixed chunk of spectrogram
# 10s, 128 fft bins, 64 bins overlap, 48khz sampling rate
# 10s = 480000 samples ==> this corresponds to 7500 frames of 

def estimate_mask(spectrogram, method = 'nmf', rank = 15, maxiter = 500, alpha = 1e-2, beta = 1e-8):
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
        B, G = nmf.nmf_approximation(np.abs(spectrogram), rank=rank, maxiter=maxiter, alpha=alpha, beta=beta)
        # Order the dictionary and activation matrix by the energy of the dictionary
        B_ordered = B[:,np.argsort(np.sum(B**2, axis= 0)*np.sum(G, axis= 1))]
        G_ordered = G[np.argsort(np.sum(B**2, axis= 0)*np.sum(G, axis= 1)),:]
        
        # Get the low rank reconstucted spectrogram --> assumption here is that noise shows up as high total energy
        reconstruction = np.log10(B_ordered[:,0:13]@G_ordered[0:13,:])
        
        # Find outliers 
        mu = reconstruction.mean(axis = 1)
        sig = reconstruction.std(axis = 1)
        boundary = mu + 1.25*sig # frequency dependent boundary
        
        # Create the mask
        mask = reconstruction>boundary[:,np.newaxis]

    return mask

# @njit
def wiener_filter(spectrogram, mask, alpha=0.1, Xi=1e-4, beta=0.92, verbose=False):
    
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


        
def accumulate_mask(spectrogram, hop_length, window_length):
    '''
    Accumulate the mask over the spectrogram
    
    Parameters
    ----------
    spectrogram: np.array
        The spectrogram to accumulate the mask over
    hop_length: int
        The number of frames to move forward in the spectrogram
    window_length: int
        The number of frames in the window for the mask calculation
        
        
    Returns
    -------
    mask_accumulator: np.array
        The accumulated mask
    '''
    NFFT = spectrogram.shape[0]
    L = spectrogram.shape[1]
    mask_accumulator = np.zeros((NFFT, L),dtype=bool)
    index = 0
    N_windows = spectrogram.shape[1]
    while index + hop_length < N_windows:
        if index+window_length < N_windows:
            current_mask = estimate_mask(spectrogram[:,index:index+window_length])
            mask_accumulator[:,index:index+hop_length] = current_mask[:,:hop_length]
        elif index + window_length > N_windows:
            # Current window is the last window
            current_mask = estimate_mask(spectrogram[:,index:])
            mask_accumulator[:,index:] = current_mask
        
        index += hop_length
    
    return mask_accumulator

def single_channel_denoising(wav_path, method = 'nmf', rank = 25, maxiter = 500, alpha = 1e-2, beta = 1e-8, alpha_wiener=0.1, Xi=1e-4, beta_wiener=0.92, resample = 48000, verbose = False):
    '''
    Denoise a single channel wav file
    
    Parameters
    ----------
    wav_path: str
        The path to the wav file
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
    alpha_wiener: float
        The alpha parameter of the wiener filter
    Xi: float
        The Xi parameter of the wiener filter
    beta_wiener: float
        The beta parameter of the wiener filter
        
    Returns
    -------
    signal_estimate: np.array
        The estimated signal after denoising
    '''
    
    # Read the wav file and resample if needed
    samplerate, spectrogram = read_spectrogram(wav_path, resample = resample, overlap = 64, n_fft = 128, multichannel = False)
    mask =np.zeros_like(spectrogram)
    # Process the spectrogram in 10s chunks
    index = 0
    
    hop_length = 5*samplerate/overlap # Number of frames to move forward in the spectrogram
    window_length = 10*samplerate/overlap # Number of frames in the window for the mask calculation
    
    # Use an overlap save method where the first 5s are saved of every 10s window
    N_windows = spectrogram.shape[1]
    # calculate the spectrogram for the whole file
    # then, calculate the mask in chunks of 10s
    # Using the accumulated mask apply the wiener filter
    mask = accumulate_mask(spectrogram, hop_length = hop_length, window_length = window_length)
    

    signal_estimate, wiener_filt, sig_s, sig_n = wiener_filter(spectrogram, mask, alpha=alpha_wiener, Xi=Xi, beta=beta_wiener, verbose=True)
        
    if verbose:
        return signal_estimate, wiener_filt, sig_s, sig_n
    else:
        return signal_estimate

def single_channel_denoising_data(spectrogram, fs, alpha_wiener=0.1, Xi=1e-4, beta_wiener=0.92, resample = 48000, verbose = False):
    '''
    Denoise a single channel wav file
    
    Parameters
    ----------
    spectrogram: np.array
        The spectrogram to denoise
    fs: int
        The sampling rate of the signal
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
    alpha_wiener: float
        The alpha parameter of the wiener filter
    Xi: float
        The Xi parameter of the wiener filter
    beta_wiener: float
        The beta parameter of the wiener filter
        
    Returns
    -------
    signal_estimate: np.array
        The estimated signal after denoising
    '''
    
    NFFT = spectrogram.shape[0]
    overlap = 64
    Nframes = spectrogram.shape[1]
    # Process the spectrogram in 10s chunks
    index = 0
    
    hop_length = int(2.5*fs/overlap) # Number of frames to move forward in the spectrogram
    window_length = int(5*fs/overlap) # Number of frames in the window for the mask calculation
    
    # Use an overlap save method where the first 5s are saved of every 10s window
    N_windows = spectrogram.shape[1]
    # calculate the spectrogram for the whole file
    # then, calculate the mask in chunks of 10s
    # Using the accumulated mask apply the wiener filter
    mask = accumulate_mask(spectrogram, hop_length = hop_length, window_length = window_length)
    

    signal_estimate, wiener_filt, sig_s, sig_n = wiener_filter(spectrogram, mask, alpha=alpha_wiener, Xi=Xi, beta=beta_wiener, verbose=True)
        
    if verbose:
        return signal_estimate, wiener_filt, sig_s, sig_n, mask
    else:
        return signal_estimate