from scipy.io import wavfile
from scipy.signal import stft, resample

def read_spectrogram(wav_path, resample = 48000, overlap = 128, n_fft = 256, multichannel = False):
    '''
    Read the spectrogram of a wav file
    
    Parameters
    ----------
    wav_path: str
        The path to the wav file
    resample: int
        The sampling rate to resample the wav file to
    hop_length: int
        The hop length of the spectrogram
    n_fft: int
        The number of fft bins
    multichannel: bool
        Whether the wav file is multichannel
        
    Returns
    -------
    spectrogram: np.array
        The spectrogram of the wav file
    '''
    # Read the wav file and resample if needed
    try:
        if resample:
            samplerate, data = wavfile.read(wav_path)
            data = resample(data, resample)
            samplerate = resample
        else:
            samplerate, data = wavfile.read(wav_path)
    except:
        print('Error reading the wav file: ', wav_path)
        print('Skipping file')

    # check if the file is multichannel
    if len(data.shape) > 1 and not multichannel:
        data = data[:,0]
        
    # Calculate the spectrogram
    spectrogram = stft(data, fs = samplerate, nperseg = n_fft, noverlap = overlap)[2]
    return samplerate, spectrogram

