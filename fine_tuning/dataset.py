import whisper, torch, librosa
import numpy as np
from pathlib import Path
import time, random
import torchaudio, csv
import torchaudio.transforms as at
import pickle, os
from whisper_config import *
import pandas as pd
from tqdm import tqdm
from pydub import AudioSegment
import torchaudio.functional as af


def load_wave(wave_path, sample_rate:int=16000) -> torch.Tensor:
    waveform, sr = torchaudio.load(wave_path, normalize=True, format="wav")
    if sample_rate != sr: waveform = at.Resample(sr, sample_rate)(waveform)
    waveform = waveform.squeeze()
    return waveform


### CREATE THE DATASET OBJECT
class SpeechDataset(torch.utils.data.Dataset):
    def __init__(self, meta_file, tokenizer, sample_rate, hold_out_idcs = None, val = False) -> None:
        super().__init__()

        with open(meta_file, "r") as f:
            self.meta_rows = list(csv.reader(f))

        if hold_out_idcs:
            if val: self.meta_rows = self.meta_rows[hold_out_idcs[0]:hold_out_idcs[1]]
            else: self.meta_rows = self.meta_rows[:hold_out_idcs[0]] + self.meta_rows[hold_out_idcs[1]:]

        self.client_name = meta_file.split("/")[meta_file.split("/").index("clients") + 1]
        self.sample_rate = sample_rate
        self.tokenizer = tokenizer
        self.debug = False
        self.val = val

    def __len__(self):
        return len(self.meta_rows)

    def __getitem__(self, id):

        meta_row = self.meta_rows[id]
        text,datetime,rec_path,_ = meta_row
        date = datetime.split()[0]
        text = text.replace("\"", "").replace("'", "")
        filename = rec_path.replace("recordings/audio","fine_tuning")
        if not os.path.exists(filename):
            print("WARNING: Path:",filename,f"(id: {id}) does not exists")
            return self[id+1 % len(self)]
        audio = load_wave(filename, sample_rate=self.sample_rate)

        if audio.numel()/self.sample_rate < 10 and id < len(self) - 1:
            next_date = self.meta_rows[id + 1][1].split()[0]
            if date == next_date:
                next_filename = self.meta_rows[id + 1][2].replace("recordings/audio","fine_tuning")
                audio_suffix = load_wave(next_filename, sample_rate=self.sample_rate)
                text_suffix = self.meta_rows[id + 1][0]
                audio = torch.cat([audio, audio_suffix],dim=-1)
                text = f"{text} {text_suffix}"

        """if not self.val:
            # Noise augmentation
            noise = torch.randn(audio.shape)
            snr = torch.tensor(25, dtype=audio.dtype, device=audio.device)
            audio = af.add_noise(audio, noise, snr)"""

        audio = whisper.pad_or_trim(audio.flatten())
        mel = whisper.log_mel_spectrogram(audio)

        text_ids = [*self.tokenizer.sot_sequence_including_notimestamps] + self.tokenizer.encode(text)
        labels = text_ids[1:] + [self.tokenizer.eot]

        return {
            "input_ids": mel,
            "labels": labels,
            "dec_input_ids": text_ids
        }
    
### DEFINE THE DATA COLLATOR
class WhisperDataCollatorWhithPadding:
    def __init__(self) -> None:
        super().__init__()

    def __call__(self, features):
        input_ids, labels, dec_input_ids = [], [], []
        for f in features:
            input_ids.append(f["input_ids"])
            labels.append(f["labels"])
            dec_input_ids.append(f["dec_input_ids"])

        input_ids = torch.concat([input_id[None, :] for input_id in input_ids])

        label_lengths = [len(lab) for lab in labels]
        dec_input_ids_length = [len(e) for e in dec_input_ids]
        max_label_len = max(label_lengths+dec_input_ids_length)
        

        labels = [np.pad(lab, (0, max_label_len - lab_len), 'constant', constant_values=-100) for lab, lab_len in zip(labels, label_lengths)]
        dec_input_ids = [np.pad(e, (0, max_label_len - e_len), 'constant', constant_values=50257) for e, e_len in zip(dec_input_ids, dec_input_ids_length)] # 50257 is eot token id

        batch = {
            "labels": labels,
            "dec_input_ids": dec_input_ids
        }

        batch = {k: torch.tensor(np.array(v), requires_grad=False) for k, v in batch.items()}
        batch["input_ids"] = input_ids #self.vocalize_model(input_ids)

        return batch
    
    def pad_and_stack(self, tensors, pad_value=0.0):
        """
        Pads a list of 2D tensors (timesteps, vocab_size) along the timesteps dimension 
        so they all have the same length, then stacks them into a single tensor.

        Args:
            tensors (list of torch.Tensor): List of 2D tensors of shape (timesteps, vocab_size).
            pad_value (float, optional): The value used for padding. Default is 0.0.

        Returns:
            torch.Tensor: A stacked tensor of shape (batch_size, max_timesteps, vocab_size).
        """
        # Find the max timesteps length
        max_timesteps = max(tensor.shape[0] for tensor in tensors)

        # Pad each tensor to max_timesteps
        padded_tensors = [
            torch.cat([tensor, torch.full((max_timesteps - tensor.shape[0], tensor.shape[1]), pad_value, device=tensor.device)])
            if tensor.shape[0] < max_timesteps else tensor
            for tensor in tensors
        ]

        # Stack them together
        return torch.stack(padded_tensors)
    
    def pad_with_eot(self, tensors):
        """
        Pads a list of 2D tensors (timesteps, vocab_size) along the timesteps dimension.
        Padding rows contain 1 at the position corresponding to whisper.tokenizer.eot.

        Args:
            tensors (list of torch.Tensor): List of 2D tensors (timesteps, vocab_size).
            tokenizer (whisper.tokenizer): Whisper tokenizer to get the EOT token index.

        Returns:
            torch.Tensor: A stacked tensor of shape (batch_size, max_timesteps, vocab_size).
        """
        # Find the max timesteps length
        max_timesteps = max(tensor.shape[0] for tensor in tensors)

        # Process each tensor
        padded_tensors = []
        for tensor in tensors:
            if tensor.shape[0] < max_timesteps:
                # Find the EOT token index (argmax of last timestep logits)
                eot_token_index = torch.argmax(tensor[-1], dim=-1).item()
                
                # Create padding tensor filled with zeros
                pad_tensor = torch.zeros((max_timesteps - tensor.shape[0], tensor.shape[1]), device=tensor.device)
                
                # Set the EOT token position to 1 in each row of padding
                pad_tensor[:, eot_token_index] = 1.0
                
                # Concatenate the original tensor with the padding
                padded_tensor = torch.cat([tensor, pad_tensor], dim=0)
            else:
                padded_tensor = tensor

            padded_tensors.append(padded_tensor)

        # Stack them into a single tensor
        return torch.stack(padded_tensors)