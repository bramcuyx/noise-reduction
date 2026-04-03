{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "6c5a956e",
   "metadata": {},
   "source": [
    "# Single-channel denoising demo\n",
    "\n",
    "This notebook demonstrates how to denoise a WAV file with `single_channel_denoising` using the `silence` method.\n",
    "\n",
    "Assumption: the first part of the file contains mostly background noise."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "23587361",
   "metadata": {},
   "outputs": [],
   "source": [
    "from pathlib import Path\n",
    "import sys\n",
    "\n",
    "import numpy as np\n",
    "from scipy.signal import istft\n",
    "from scipy.io import wavfile\n",
    "\n",
    "# Ensure the package import works when notebook is opened from demo/.\n",
    "repo_root = Path.cwd().resolve().parent\n",
    "if str(repo_root) not in sys.path:\n",
    "    sys.path.insert(0, str(repo_root))\n",
    "\n",
    "from noise_reduction.single_channel import single_channel_denoising"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "716b178e",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Update this path to your noisy input file.\n",
    "input_wav = repo_root / \"data\" / \"input_noisy.wav\"\n",
    "output_wav = repo_root / \"data\" / \"input_noisy_denoised.wav\"\n",
    "\n",
    "if not input_wav.exists():\n",
    "    raise FileNotFoundError(f\"Input file not found: {input_wav}\")\n",
    "\n",
    "nfft = 256\n",
    "overlap = 128\n",
    "\n",
    "signal_estimate, wiener_filter, noise_estimate = single_channel_denoising(\n",
    "    wav_path=str(input_wav),\n",
    "    method=\"silence\",\n",
    "    silence_period=1.0,\n",
    "    nfft=nfft,\n",
    "    overlap=overlap,    \n",
    ")\n",
    "\n",
    "signal_estimate.shape, wiener_filter.shape, noise_estimate.shape"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "e83eae8d",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Reconstruct the denoised waveform and write it to disk.\n",
    "_, denoised = istft(signal_estimate, nperseg=nfft, noverlap=overlap)\n",
    "\n",
    "# Normalize to avoid clipping and save as 16-bit PCM WAV.\n",
    "denoised = np.real(denoised)\n",
    "peak = np.max(np.abs(denoised))\n",
    "if peak > 0:\n",
    "    denoised = denoised / peak\n",
    "\n",
    "wavfile.write(str(output_wav), 48000, (denoised * 32767).astype(np.int16))\n",
    "print(f\"Saved denoised file to: {output_wav}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "c96f98ce",
   "metadata": {},
   "outputs": [],
   "source": [
    "from IPython.display import Audio\n",
    "\n",
    "Audio(str(output_wav))"
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
