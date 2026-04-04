import numpy as np

import noise_reduction.single_channel as sc


def SNR(noise_pre, signal_pre, noise_post, signal_post, mask, verbose=False):
    """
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
    SNR_after: float
        The SNR after applying the noise reduction
    SNR_before: float
        The SNR before applying the noise reduction
    SNR_after_nonmasked: float
        The SNR after applying the noise reduction without masking
    SNR_before_nonmasked: float
        The SNR before applying the noise reduction without masking

    """
    SNR_after = 10 * np.log10(
        np.mean(np.abs(signal_post) ** 2, where=mask)
        / np.mean(np.abs(noise_post) ** 2, where=mask)
    )
    if verbose:
        print("SNR after noise reduction:", SNR_after)
    SNR_before = 10 * np.log10(
        np.mean(np.abs(signal_pre) ** 2, where=mask)
        / np.mean(np.abs(noise_pre) ** 2, where=mask)
    )
    if verbose:
        print("SNR before processing", SNR_before)

    masked_snr = SNR_after - SNR_before

    SNR_after_nonmasked = 10 * np.log10(
        np.mean(np.abs(signal_post) ** 2) / np.mean(np.abs(noise_post) ** 2)
    )
    if verbose:
        print("SNR non-masked after Noise reduction:", SNR_after_nonmasked)
    SNR_before_nonmasked = 10 * np.log10(
        np.mean(np.abs(signal_pre) ** 2) / np.mean(np.abs(noise_pre) ** 2)
    )
    if verbose:
        print("SNR non-masked before processing", SNR_before_nonmasked)

    return SNR_after, SNR_before, SNR_after_nonmasked, SNR_before_nonmasked


def SNR_framed(
    noise_pre,
    signal_pre,
    noise_post,
    signal_post,
    start_frame,
    end_frame,
    masked=False,
    mask=None,
    masked_noise = False,
):
    """
    Calculate the signal-to-noise ratio for a specific time frame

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
    start_frame: int
        The start index of the time frame
    end_frame: int
        The end index of the time frame
    masked: bool
        Whether to calculate the SNR only for the masked region
    mask: np.array
        The mask indicating the active signal regions (1 for active, 0 for inactive)
    masked_noise: bool
        Whether to calculate the SNR for noise only in the masked region (default: False)

    Returns
    -------
    SNR_POST: float
        The SNR where signal is active after noise reduction
    SNR_PRE: float
        The SNR where signal is active before noise reduction
    """
    mask = mask == 1.0
    if masked and not masked_noise:
        SNR_PRE = 10 * np.log10(
            np.mean(
                np.abs(signal_pre[:, start_frame:end_frame]) ** 2,
                where=mask[:, start_frame:end_frame],
            )
            / np.mean(np.abs(noise_pre[:, start_frame:end_frame]) ** 2)
        )
        SNR_POST = 10 * np.log10(
            np.mean(
                np.abs(signal_post[:, start_frame:end_frame]) ** 2,
                where=mask[:, start_frame:end_frame],
            )
            / np.mean(np.abs(noise_post[:, start_frame:end_frame]) ** 2)
        )
    elif masked and masked_noise:
        SNR_PRE = 10 * np.log10(
            np.mean(
                np.abs(signal_pre[:, start_frame:end_frame]) ** 2,
                where=mask[:, start_frame:end_frame],
            )
            / np.mean(
                np.abs(noise_pre[:, start_frame:end_frame]) ** 2,
                where=mask[:, start_frame:end_frame],
            )
        )
        SNR_POST = 10 * np.log10(
            np.mean(
                np.abs(signal_post[:, start_frame:end_frame]) ** 2,
                where=mask[:, start_frame:end_frame],
            )
            / np.mean(
                np.abs(noise_post[:, start_frame:end_frame]) ** 2,
                where=mask[:, start_frame:end_frame],
            )
        )
    else:
        SNR_PRE = 10 * np.log10(
            np.mean(np.abs(signal_pre[:, start_frame:end_frame]) ** 2)
            / np.mean(np.abs(noise_pre[:, start_frame:end_frame]) ** 2)
        )
        SNR_POST = 10 * np.log10(
            np.mean(np.abs(signal_post[:, start_frame:end_frame]) ** 2)
            / np.mean(np.abs(noise_post[:, start_frame:end_frame]) ** 2)
        )

    return SNR_POST, SNR_PRE


def misclassification_probability(noise_pre, signal_pre, noise_post, signal_post, mask):
    """
    Calculate the probability of misclassification
    WIP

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
    masked_probability: float
        The probability of misclassification where signal is active

    """
    total_post = noise_post + signal_post
    total_pre = noise_pre + signal_pre

    NFFT = total_post.shape[0]
    prob_post = np.zeros(NFFT)
    prob_pre = np.zeros(NFFT)

    # need to weigh for number of event frames
    total_eventbins = np.sum(mask)
    for i in range(NFFT):
        # calculate the histogram of the total signal for frequency i

        range_hist_pre = (np.min(total_pre[i, :]), np.max(total_pre[i, :]))
        range_hist_post = (np.min(total_post[i, :]), np.max(total_post[i, :]))

        event_bins = np.sum(mask[i, :])

        if event_bins == 0:
            continue

        masked_pre = total_pre[i, :][mask[i, :]]
        masked_post = total_post[i, :][mask[i, :]]

        inverse_mask = np.logical_not(mask[i, :])

        demasked_pre = total_pre[i, :][inverse_mask]
        demasked_post = total_post[i, :][inverse_mask]

        hist_pre_sig, _ = np.histogram(
            masked_pre[i, :], bins=100, range=range_hist_pre, density=True
        )
        hist_post_sig, _ = np.histogram(
            masked_post[i, :], bins=100, range=range_hist_post, density=True
        )

        hist_pre_noise, _ = np.histogram(
            demasked_pre[i, :], bins=100, range=range_hist_pre, density=True
        )
        hist_post_noise, _ = np.histogram(
            demasked_post[i, :], bins=100, range=range_hist_post, density=True
        )

        overlap_pre = np.minimum(hist_pre_sig, hist_pre_noise)
        overlap_post = np.minimum(hist_post_sig, hist_post_noise)

        union_pre = np.maximum(hist_pre_sig, hist_pre_noise)
        union_post = np.maximum(hist_post_sig, hist_post_noise)

        probability_post = np.sum(overlap_post) / np.sum(union_post)
        probability_pre = np.sum(overlap_pre) / np.sum(union_pre)

        prob_post[i] = probability_post * event_bins / total_eventbins
        prob_pre[i] = probability_pre * event_bins / total_eventbins

    prob_post = np.sum(prob_post)
    prob_pre = np.sum(prob_pre)

    return prob_pre - prob_post
