# Implement in this file
# SNR_improvement
# probability of misclassification

def SNR(noise_pre, signal_pre, noise_post, signal_post, mask):
    '''
    Calculate the signal-to-noise ratio
    
    Parameters
    ----------
    noise_pre: np.array
        The noise before applying the noise reduction
    signal_pre: np.array
        The signal before applying the noise reduction
    noise_post: np.array
        The noise after applying the noise reduction
    signal_post: np.array
        The signal after applying the noise reduction
        
    Returns
    -------
    masked_snr: float
        The SNR where signal is active 
    broadband_snr: float
        The SNR of the broadband signal
    '''
    SNR_after = 10*np.log10(np.sum(np.abs(signal_post)**2, where=mask)/np.sum(np.abs(noise_post)**2, where=mask) )
    print('SNR after beamforming:',SNR_after)
    SNR_before = 10*np.log10(np.sum(np.abs(signal_pre)**2, where=mask)/np.sum(np.abs(noise_pre)**2, where=mask) )
    print('SNR before processing', SNR_before)
    
    masked_snr = SNR_after - SNR_before

    SNR_after = 10*np.log10(np.sum(np.abs(signal_post)**2)/np.sum(np.abs(noise_post)**2) )
    print('SNR non-masked after beamforming:',SNR_after)
    SNR_before = 10*np.log10(np.sum(np.abs(signal_pre)**2)/np.sum(np.abs(noise_pre)**2) )
    print('SNR non-masked before processing', SNR_before)
    
    broadband_snr = SNR_after - SNR_before
    return masked_snr, broadband_snr