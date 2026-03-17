import numpy as np
from nmf import nmf
from numba import njit

from noise_reduction.read_audio import read_spectrogram

# Start with activity detection on a fixed chunk of spectrogram
# 10s, 128 fft bins, 64 bins overlap, 48khz sampling rate
# 10s = 480000 samples ==> this corresponds to 7500 frames of


def estimate_mask(
    spectrogram, method="nmf", rank=15, maxiter=500, alpha=1e-2, beta=1e-8
):
    """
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
    """
    if method == "nmf":
        # Estimate the mask using NMF
        B, G = nmf.nmf_approximation(
            np.abs(spectrogram), rank=rank, maxiter=maxiter, alpha=alpha, beta=beta
        )
        # Order the dictionary and activation matrix by the energy of the dictionary
        B_ordered = B[:, np.argsort(np.sum(B**2, axis=0) * np.sum(G, axis=1))]
        G_ordered = G[np.argsort(np.sum(B**2, axis=0) * np.sum(G, axis=1)), :]

        # Get the low rank reconstucted spectrogram --> assumption here is that noise shows up as high total energy
        reconstruction = np.log10(B_ordered[:, 0:13] @ G_ordered[0:13, :])

        # Find outliers
        mu = reconstruction.mean(axis=1)
        sig = reconstruction.std(axis=1)
        boundary = mu + 1.25 * sig  # frequency dependent boundary

        # Create the mask
        mask = reconstruction > boundary[:, np.newaxis]

    return mask


def estimate_wiener_filter(noise_est, spectrogram, Xi=1e-4, beta=0.92):
    """
    Estimate the wiener filter given the noise estimate and spectrogram

    Parameters
    ----------
    noise_est: np.array
        The noise power estimate
    spectrogram: np.array
        The complex spectrogram of the signal
    Xi: float
        The Xi parameter of the wiener filter
    beta: float
        The beta parameter of the wiener filter

    Returns
    -------
    wiener_filter: np.array
        The estimated wiener filter
    """

    signal_est = np.zeros(spectrogram.shape, dtype=np.complex128)
    sig_s = np.zeros(spectrogram.shape, dtype=np.complex128)
    wiener_filter = np.zeros(spectrogram.shape, dtype=np.complex128)

    for i in range(signal_est.shape[1]):
        for j in range(signal_est.shape[0]):
            sig_s[j, i] = np.maximum(
                beta * np.abs(signal_est[j, i - 1]) ** 2
                + (1 - beta) * (np.abs(spectrogram[j, i]) ** 2 - noise_est[j, i]),
                Xi * noise_est[j, i],
            )
            wiener_filter[j, i] = sig_s[j, i] / (sig_s[j, i] + noise_est[j, i])

    return wiener_filter


def apply_wiener_filter(spectrogram, wiener_filter):
    """
    Apply the wiener filter to the spectrogram

    Parameters
    ----------
    spectrogram: np.array
        The complex spectrogram of the signal
    wiener_filter: np.array
        The wiener filter to apply

    Returns
    -------
    signal_estimate: np.array
        The estimated signal after applying the wiener filter
    """
    signal_estimate = wiener_filter * spectrogram
    return signal_estimate


def estimate_noise_masked(spectrogram, mask, alpha=0.1):
    """
    Estimate the noise power given a mask and spectrogram

    Parameters
    ----------
    spectrogram: np.array
        The complex spectrogram of the signal
    mask: np.array
        The activity detection mask
    alpha: float
        The alpha parameter for the noise estimation

    Returns
    -------
    noise_estimate: np.array
        The estimated noise power
    """
    noise_estimate = np.zeros(spectrogram.shape)
    for i in range(spectrogram.shape[1]):
        for j in range(spectrogram.shape[0]):
            if mask[j, i] == 1:
                noise_estimate[j, i] = noise_estimate[j, i - 1]
            else:
                noise_estimate[j, i] = (
                    alpha * noise_estimate[j, i - 1]
                    + (1 - alpha) * np.abs(spectrogram[j, i]) ** 2
                )

    return noise_estimate


def estimate_noise_silence(
    spectrogram,
    silence_period,
    NFFT=256,
    overlap=128,
    fs=48000,
    alpha=0.92,
):
    """
    Estimate the noise power during silence period

    Parameters
    ----------
    spectrogram: np.array
        The complex spectrogram of the signal
    silence_period: float
        The number of seconds to consider as silence at the beginning of the spectrogram
    NFFT: int
        The number of fft bins in the spectrogram
    overlap: int
        The number of samples to overlap between frames
    fs: int
        The sampling frequency of the signal
    alpha: float
        The recursive update parameter for the noise estimation


    Returns
    -------
    noise_estimate: np.array
        The estimated noise power
    """
    noise_estimate = np.zeros(spectrogram.shape[0])
    silent_frames = int(silence_period * fs / (NFFT - overlap))
    for j in range(spectrogram.shape[0]):
        for i in range(silent_frames):
            if i == 0:
                noise_estimate[j] = np.abs(spectrogram[j, i]) ** 2
            else:
                # recursive update of the noise estimate during the silence period
                noise_estimate[j] = (
                    alpha * noise_estimate[j] + (1 - alpha) * np.abs(spectrogram[j, i]) ** 2
                )
    return noise_estimate


def estimate_wiener_filter_silence(noise_estimate, spectrogram, Xi=1e-4, beta=0.92):
    """
    Estimate the wiener filter given the noise estimate and spectrogram

    Parameters
    ----------
    noise_estimate: np.array
        The noise power estimate
    spectrogram: np.array
        The complex spectrogram of the signal
    Xi: float
        The Xi parameter of the wiener filter
    beta: float
        The beta parameter of the wiener filter

    Returns
    -------
    wiener_filter: np.array
        The estimated wiener filter
    """

    signal_est = np.zeros(spectrogram.shape, dtype=np.complex128)
    sig_s = np.zeros(spectrogram.shape, dtype=np.complex128)
    wiener_filter = np.zeros(spectrogram.shape, dtype=np.complex128)

    for i in range(signal_est.shape[1]):
        for j in range(signal_est.shape[0]):
            sig_s[j, i] = np.maximum(
                beta * np.abs(signal_est[j, i - 1]) ** 2
                + (1 - beta) * (np.abs(spectrogram[j, i]) ** 2 - noise_estimate[j]),
                Xi * noise_estimate[j],
            )
            wiener_filter[j, i] = sig_s[j, i] / (sig_s[j, i] + noise_estimate[j])

    return wiener_filter


def wiener_filter_masked(spectrogram, mask, alpha=0.1, Xi=1e-4, beta=0.92):
    """
    Apply a wiener filter to a spectrogram when a full mask is given. The noise estimate is updated using a decision directed approach where the previous signal estimate is used to update the noise estimate. The mask is used to determine whether to update the noise estimate or not.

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


    Returns
    -------
    signal_estimate: np.array
        The estimated signal after applying the wiener filter
    If verbose is True:
    wiener_filter: np.array
        The wiener filter
    sig_s: np.array
        The signal estimate
    sig_n: np.array
        The noise estimate

    """
    sig_n = np.zeros(spectrogram.shape)
    sig_s = np.zeros(spectrogram.shape)
    NFFT = spectrogram.shape[0]
    Nframes = spectrogram.shape[1]
    signal_estimate = np.zeros((NFFT, Nframes), dtype=np.complex128)
    wiener_filter = np.zeros((NFFT, Nframes), dtype=np.complex128)

    for i in range(Nframes):
        for j in range(NFFT):
            if mask[j, i] == 1:
                sig_n[j, i] = sig_n[j, i - 1]
            else:
                sig_n[j, i] = (
                    alpha * sig_n[j, i - 1]
                    + (1 - alpha) * np.abs(spectrogram[j, i]) ** 2
                )

            # Decission-directed approach
            sig_s[j, i] = np.maximum(
                beta * np.abs(signal_estimate[j, i - 1]) ** 2
                + (1 - beta) * (np.abs(spectrogram[j, i]) ** 2 - sig_n[j, i]),
                Xi * sig_n[j, i],
            )
            wiener_filter[j, i] = sig_s[j, i] / (sig_s[j, i] + sig_n[j, i])
            signal_estimate[j, i] = wiener_filter[j, i] * spectrogram[j, i]

    return signal_estimate, wiener_filter, sig_s, sig_n


def accumulate_mask(spectrogram, hop_length, window_length):
    """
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
    """
    NFFT = spectrogram.shape[0]
    L = spectrogram.shape[1]
    mask_accumulator = np.zeros((NFFT, L), dtype=bool)
    index = 0
    N_windows = spectrogram.shape[1]
    while index + hop_length < N_windows:
        if index + window_length < N_windows:
            current_mask = estimate_mask(spectrogram[:, index : index + window_length])
            mask_accumulator[:, index : index + hop_length] = current_mask[
                :, :hop_length
            ]
        elif index + window_length > N_windows:
            # Current window is the last window
            current_mask = estimate_mask(spectrogram[:, index:])
            mask_accumulator[:, index:] = current_mask

        index += hop_length

    return mask_accumulator


def single_channel_denoising(
    wav_path,
    alpha_wiener=0.1,
    Xi=1e-4,
    beta_wiener=0.92,
    resample=False,
    new_samplerate=48000,
    verbose=False,
    hop_length=2.5,
    window_length=10,
    method="masked",
    silence_period=1,
    nfft=128,
    overlap=64
):
    """
    Denoise a single channel wav file

    Parameters
    ----------
    wav_path: str
        The path to the wav file
    alpha_wiener: float
        The alpha parameter of the wiener filter
    Xi: float
        The Xi parameter of the wiener filter
    beta_wiener: float
        The beta parameter of the wiener filter
    resample: bool
        Whether to resample before denoising
    new_samplerate: int
        Target sampling rate used when resample is True
    hop_length: float
        The hop length in seconds
    window_length: float
        The window length in seconds
    method: str
        The method to use to estimate the mask. Options are "masked" and "silence"


    Returns
    -------
    signal_estimate: np.ndarray
        The estimated signal after denoising
    """

    # Read the wav file and resample if needed
    samplerate, spectrogram = read_spectrogram(
        wav_path,
        resample=resample,
        new_samplerate=new_samplerate,
        overlap=overlap,
        n_fft=nfft,
        multichannel=False,
    )

    # Process the spectrogram in chunks
    hop_length = int(
        hop_length * samplerate / 64
    )  # Number of frames to move forward in the spectrogram
    window_length = int(
        window_length * samplerate / 64
    )  # Number of frames in the window for the mask calculation

    if method == "masked":
        # Calculate the mask in chunks
        mask = accumulate_mask(
            spectrogram, hop_length=hop_length, window_length=window_length
        )

        # Apply the Wiener filter using the accumulated mask
        signal_estimate, wiener_filt, sig_s, sig_n = wiener_filter_masked(
            spectrogram, mask, alpha=alpha_wiener, Xi=Xi, beta=beta_wiener
        )
        return signal_estimate, wiener_filt, sig_s, sig_n, mask
    elif method == "silence":
        # Estimate the noise power during the silence period
        sig_n = estimate_noise_silence(
            spectrogram,
            silence_period=silence_period,
            NFFT=nfft,
            overlap=overlap,
            fs=samplerate,
        )

        # Estimate the wiener filter using the noise estimate
        wiener_filt = estimate_wiener_filter_silence(
            sig_n, spectrogram, Xi=Xi, beta=beta_wiener
        )
        # Apply the wiener filter to the spectrogram
        signal_estimate = apply_wiener_filter(spectrogram, wiener_filt)

        return signal_estimate, wiener_filt, sig_n


def single_channel_denoising_data(
    spectrogram,
    fs,
    alpha_wiener=0.1,
    Xi=1e-4,
    beta_wiener=0.92,
    hop_length=2.5,
    window_length=10,
):
    """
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
    alpha_wiener: float
        The alpha parameter of the wiener filter
    Xi: float
        The Xi parameter of the wiener filter
    beta_wiener: float
        The beta parameter of the wiener filter
    hop_length: float
        The hop length in seconds
    window_length: float
        The window length in seconds

    Returns
    -------
    signal_estimate: np.ndarray
        The estimated signal after denoising
    """

    NFFT = spectrogram.shape[0]
    overlap = int(NFFT / 2)
    Nframes = spectrogram.shape[1]

    hop_length = int(
        hop_length * fs / overlap
    )  # Number of frames to move forward in the spectrogram
    window_length = int(
        window_length * fs / overlap
    )  # Number of frames in the window for the mask calculation

    # Use an overlap save method where the first 5s are saved of every 10s window
    N_windows = spectrogram.shape[1]

    # Calculate the mask in chunks
    mask = accumulate_mask(
        spectrogram, hop_length=hop_length, window_length=window_length
    )

    # Apply the Wiener filter using the accumulated mask
    signal_estimate, wiener_filt, sig_s, sig_n = wiener_filter(
        spectrogram, mask, alpha=alpha_wiener, Xi=Xi, beta=beta_wiener
    )

    return signal_estimate, wiener_filt, sig_s, sig_n, mask
