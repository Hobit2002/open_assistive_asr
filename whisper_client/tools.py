from datetime import datetime
import torch
import torchaudio.transforms as at
import torchaudio
import librosa
import json
import numpy as np
SAMPLE_RATE = 16000

# Logging function
def log_message(*messages):
    message = " ".join([str(msg) for msg in messages])
    timestamp = datetime.now().strftime("[%d:%m:%Y:%H:%M:%S]")
    full_message = f"{timestamp} {message}"
    print(full_message)
    with open("whisper_client.log", "a", encoding="utf-8") as f:
        f.write(full_message + "\n")

# Utility: Load and process wave
def load_wave(wave_path, sample_rate: int = 16000) -> torch.Tensor:
    waveform, sr = torchaudio.load(wave_path, normalize=True)
    if sample_rate != sr:
        waveform = at.Resample(sr, sample_rate)(waveform)
    if waveform.ndim == 2:
        waveform = torch.mean(waveform, dim=0)
    return waveform

# Helper function to compute mel spectrogram
def compute_mel(audio, sr=16_000, n_mels=64):
    mel = librosa.feature.melspectrogram(
            y=audio,
            sr=sr,
            n_mels=n_mels,
            hop_length=256,
            n_fft=1024,
            power=2.0
        )

    # Convert to log scale (dB)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Normalize (per sample)
    mel_db = (mel_db - np.mean(mel_db)) / (np.std(mel_db) + 1e-6)

    # Convert to tensor
    mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return mel_tensor

def load_healthy_references(filepath="knowledge_base/healthy_speech_references.json"):
    """
    Loads the reference values for healthy speech from a JSON file.
    """
    try:
        with open(filepath, 'r') as f:
            references = json.load(f)
        return references
    except Exception as e:
        print(f"Error loading speech references: {e}")
        # Return default values if file is missing
        return {
            "energy": {"mean": 0.05, "advice_low": "Try speaking a bit louder and with more projection."},
            "zcr": {"mean": 0.08, "advice_high": "Your speech sounds a bit breathy. Try to make your voice clearer."},
            "flatness": {"mean": 0.01, "advice_high": "Your voice sounds a bit 'flat'. Try to add more intonation and variation."}
        }

def compute_and_compare_analysis(audio_data, references = None):
    """
    Computes acoustic features, compares them to references, and provides advice.
    """
    results = {}
    advice = []

    try:
        if references is None: references = load_healthy_references()
        # 1. Calculate features
        # Energy (RMS)
        rms_energy = librosa.feature.rms(y=audio_data)
        results["energy"] = float(np.mean(rms_energy))
        
        # Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y=audio_data)
        results["zcr"] = float(np.mean(zcr))
        
        # Spectral Flatness
        flatness = librosa.feature.spectral_flatness(y=audio_data)
        results["flatness"] = float(np.mean(flatness))

        # 2. Compare and generate advice
        
        # Energy Check (Too low)
        if results["energy"] < references["energy"]["mean"]:
            advice.append(references["energy"]["advice_low"])

        # ZCR Check (Too high -> breathy/noisy)
        if results["zcr"] > references["zcr"]["mean"]:
            advice.append(references["zcr"]["advice_high"])
            
        # Flatness Check (Too high -> flat/less tonal)
        if results["flatness"] > references["flatness"]["mean"]:
            advice.append(references["flatness"]["advice_high"])
            
        # Default advice if no issues
        if not advice:
            advice.append("Your acoustic features look good! Keep it up.")

    except Exception as e:
        print(f"Error during acoustic analysis: {e}")
        results = {"error": str(e)}
        advice = ["Could not analyze audio."]

    return results, advice