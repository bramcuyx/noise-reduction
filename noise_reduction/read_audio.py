import scipy
import soundfile as sf


def read_spectrogram(
    wav_path,
    resample=False,
    new_samplerate=48000,
    overlap=128,
    n_fft=256,
    multichannel=False,
):
    """
    Read the spectrogram of a wav file

    Parameters
    ----------
    wav_path: str
        The path to the wav file
    resample: bool
        Whether to resample the wav file
    new_samplerate: int
        The target sampling rate used when resample is True
    overlap: int
        The overlap used for STFT
    n_fft: int
        The number of fft bins
    multichannel: bool
        Whether the wav file is multichannel

    Returns
    -------
    spectrogram: np.array
        The spectrogram of the wav file
    """
    # Read the wav file and resample if needed
    try:
        data, samplerate = sf.read(wav_path)

        if resample:
            if not isinstance(new_samplerate, int) or new_samplerate <= 0:
                raise ValueError("new_samplerate must be a positive integer")

            if samplerate != new_samplerate:
                if new_samplerate % samplerate == 0:
                    up = new_samplerate // samplerate
                    down = 1
                elif samplerate % new_samplerate == 0:
                    up = 1
                    down = samplerate // new_samplerate
                else:
                    raise ValueError(
                        "new_samplerate must be a multiple or divisor of the original samplerate"
                    )

                # Resample along the sample axis while preserving channels if present.
                data = scipy.signal.resample_poly(data, up=up, down=down, axis=0)
                samplerate = new_samplerate
    except Exception:
        print("Error reading the wav file: ", wav_path)
        print("Skipping file")
        raise

    # check if the file is multichannel
    if len(data.shape) > 1 and not multichannel:
        data = data[:, 0]

    # Calculate the spectrogram
    spectrogram = scipy.signal.stft(
        data, fs=samplerate, nperseg=n_fft, noverlap=overlap
    )[2]
    return samplerate, spectrogram
