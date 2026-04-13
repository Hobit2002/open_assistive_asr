import whisper
from tools import log_message
import time
import numpy as np
import torch
from specialist_decoder import WhisperSpecialistDecoder
from tqdm import tqdm
import re

AUDIO_CUMULATOR = []
TEXT_CUMULATOR = []
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLD = -3#0.34
VOCABULARY = "Default"
CUMULATE_AUDIOS = 10
MODEL_PATH = "artifacts/checkpoint/base_adapted_filip_e8_b4_denoise_ckpt.ckpt"
REPETITION_REGEX = re.compile(r"(\b.+?\b)(\s+\1){3,}", re.IGNORECASE)

# Load the Whisper model
model = whisper.load_model("base")
options = whisper.DecodingOptions(language="cs", without_timestamps=True, fp16=False, beam_size=5)
finetuned_path = MODEL_PATH
checkpoint = torch.load(finetuned_path,  map_location=DEVICE)
state_dict = checkpoint['state_dict']
new_state_dict = {}
for k,v in state_dict.items():
    if "model." in k:new_state_dict[k.replace("model.","")] = v
model.load_state_dict(new_state_dict)
tokenizer = whisper.tokenizer.get_tokenizer(True, language="cs", task = options.task) 
# Prepare specialist deocder
SPECIALIZED_DECODERS = {}

def change_vocabulary(vocabulary):
    global VOCABULARY
    VOCABULARY = vocabulary

def default_transcribe(audio_inp, verbose = True, clear_cumulator = False, **kwargs):
    global TEXT_CUMULATOR # <-- Added global
    if verbose: log_message(f"Transcribing {len(AUDIO_CUMULATOR) + 1} chunks") #<-- Fixed log
    if clear_cumulator:
        AUDIO_CUMULATOR.clear()
        TEXT_CUMULATOR.clear() # <-- Clear text
    start_time = time.time()
    
    # Use AUDIO_CUMULATOR as a list of numpy arrays
    while len(AUDIO_CUMULATOR) > CUMULATE_AUDIOS: AUDIO_CUMULATOR.pop(0)
    valid_audio = AUDIO_CUMULATOR + [audio_inp]
    
    if not valid_audio: return None

    audio_merged = np.concatenate(valid_audio)

    if len(audio_merged.shape) > 1:
        audio_merged = np.mean(audio_merged, axis=1)

    audio = whisper.pad_or_trim(audio_merged)
    mel = whisper.log_mel_spectrogram(audio).to(model.device)

    result = whisper.decode(model, mel, options)

    if verbose: log_message("Vanilla transcription time:", time.time() - start_time)
    logprob = result.avg_logprob
    if verbose: print("Raw transcription:",result.text,"......",logprob)

    # --- NEW: Check for model collapse (repetition) ---
    if result.text and REPETITION_REGEX.search(result.text):
        log_message(f"Repetitive collapse detected: {result.text}")
        AUDIO_CUMULATOR.clear()
        TEXT_CUMULATOR.clear()
        return None
    # --- End of check ---
    
    if logprob > THRESHOLD:
        text = result.text.replace("Zaměříme","").strip()
        if text == "Z": text = ""
        # --- End of Request #2 ---

        if text:
            AUDIO_CUMULATOR.append(audio_inp) # <-- Fix: append array as one item
            TEXT_CUMULATOR.append(text) # <-- User Request #1: Store new text
            return text
        else: 
            # Logprob was good, but no new text (e.g., repetition)
            return None # Return None, but keep cumulator
    else: 
        # Logprob is bad, clear everything
        AUDIO_CUMULATOR.clear()
        TEXT_CUMULATOR.clear() # <-- Clear text
        return None 

def custom_multiword_transcribe(audio_inp, vocabulary, verbose = True, clear_cumulator = False, cut_prefix = True, return_logprob = False, **kwargs):
    if clear_cumulator:
        AUDIO_CUMULATOR.clear()
    if verbose: log_message(f"Transcribing {len(AUDIO_CUMULATOR + [audio_inp])} words")
    start_time = time.time()
    valid_audio = []
    for counter, audio in AUDIO_CUMULATOR + [audio_inp]:
        valid_audio.append(audio)
    if not valid_audio: return (None, None) if return_logprob else None

    audio_merged = torch.Tensor(np.concatenate(valid_audio))

    if vocabulary not in SPECIALIZED_DECODERS.keys():
        SPECIALIZED_DECODERS[vocabulary] = WhisperSpecialistDecoder(vocabulary.replace(".txt",""),tokenizer, model)
    
    specialized_decoder = SPECIALIZED_DECODERS[vocabulary]
    res_list = specialized_decoder.decode_soft_mask(audio_merged,25,1, **kwargs)[0] 
    word,logprob = res_list

    log_message("Vanilla transcription time:", time.time() - start_time)
    print("Raw transcription:",word,"......",logprob)
    
    if vocabulary in CUSTOM_POSTPROCESSNG.keys(): word =  CUSTOM_POSTPROCESSNG[vocabulary](word, logprob)
    if logprob > THRESHOLD:
        text = word.replace("Zaměříme","").strip()
        if text == "Z": text = ""
        elif len(AUDIO_CUMULATOR) and cut_prefix: text = " ".join(text.split()[len(AUDIO_CUMULATOR):])
        elif len(AUDIO_CUMULATOR) >= 2 and len(text.split()) <= len(TEXT_CUMULATOR[-2].split()): text = ""
        if text.strip() and len(AUDIO_CUMULATOR) < 7:
            if not cut_prefix: TEXT_CUMULATOR.append(text)
            AUDIO_CUMULATOR.extend([audio_inp])
            if return_logprob: return text, logprob
            else: return text
        else:
            AUDIO_CUMULATOR.clear()
            TEXT_CUMULATOR.clear()
            return (None, None) if return_logprob else None 
    else: return (None, None) if return_logprob else None 

def transcribe_audio(audio_inp, **kwargs):
    if VOCABULARY == "Default": return default_transcribe(audio_inp, **kwargs)
    else: return custom_multiword_transcribe(audio_inp, VOCABULARY, **kwargs)

def clear_cumulators():
    AUDIO_CUMULATOR.clear()
    TEXT_CUMULATOR.clear()

### ******** VOCABULARY SPECIFIC POSTPROCESSING*******

def associates_postproc(word, logprob):
    prominent_list = ["Zdeněk","Přibyl","Aleš","Svoboda","Brovkin","Majer"]
    if word in prominent_list and logprob > THRESHOLD: return word
    elif word not in prominent_list and logprob > -2: return word 

CUSTOM_POSTPROCESSNG = {
    #"voc_znami": associates_postproc
}