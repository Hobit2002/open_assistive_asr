import asyncio
import numpy as np
import websockets
import torch
import random
import soundfile as sf
import json, time, os, csv
from datetime import datetime
import librosa, torch
from concurrent.futures import ThreadPoolExecutor
from tools import log_message, compute_and_compare_analysis
from transcriber import transcribe_audio, change_vocabulary, clear_cumulators
import aiohttp
from pathlib import Path
from pydub import AudioSegment
import requests
import conversations
file_lock = asyncio.Lock()

# --- Configuration ---
SAMPLE_RATE = 16000
MIN_AUDIO_SECONDS = 2.9
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Hardcode the server address as requested
SERVER_DOMAIN = "assitive-asr-czech.onrender.com"
NODE_UPLOAD_URL = f"https://{SERVER_DOMAIN}/upload_audio"
SERVER_PROTOCOL = "wss"
SERVER_URI = f"{SERVER_PROTOCOL}://{SERVER_DOMAIN}"
HTTP_PROTOCOL = "https"
HEALTH_CHECK_URL = f"{HTTP_PROTOCOL}://{SERVER_DOMAIN}"


# --- State ---
executor = ThreadPoolExecutor(max_workers=1)
TO_TRANSCRIBE = asyncio.Queue()
CURRENT_CLIENT_ID_FOR_AUDIO = None # Stores ID for incoming binary audio
CLIENT_CONTEXTS = {} # key: client_id, value: context (e.g., "practice")
CLIENT_NAMES = {} # key: client_id, value: context (e.g., "practice")
idx = 0 # Simple counter for audio chunks

# --- Training Dirs
TEXT_LINES_FILE = "clients/<ClientName>/reading_data.txt"

# --- NEW: Content State ---
CONVERSATION_TOPICS = []
REFERENCES = {}

# --- NEW: Load Content Implementation ---
def load_content_files():
    """
    Loads all dynamic content files from disk.
    This is the "implementation of loading data" you requested.
    """
    global CONVERSATION_TOPICS, REFERENCES

    try:
        with open('conversation_topics.json', 'r') as f:
            # Assuming it's a list of topics, not a single one
            CONVERSATION_TOPICS = json.load(f) 
        log_message(f"Loaded {len(CONVERSATION_TOPICS)} conversation topics.")
    except Exception as e:
        log_message(f"Warning: Could not load conversation_topics.json. {e}")
        CONVERSATION_TOPICS = ["Default topic: Ordering food"]

# --- Handlers for Server Actions ---
async def handle_audio_play(websocket, client_id):
    """
    Loads the training script and sends lines to the client
    based on timestamps.
    """
    log_message(f"Client {client_id} started audio. Loading script of the last conversation...")
    try:
        client_name = CLIENT_NAMES[client_id]
        audio_dir = conversations.AUDIO_DIR.replace("<ClientName>",client_name)
        script_files = [
            os.path.join(audio_dir, f) 
            for f in os.listdir(audio_dir) 
            if f.endswith('.json')
        ]
        latest_file = max(script_files, key=os.path.getmtime)

        with open(latest_file, 'r') as f:
            script = json.load(f)["lines"]
        
        last_time = 0
        for item in script:
            # Display the transcription line 1 second before the end of the corresponding text
            await asyncio.sleep(item['silence_start_ms']/1000 - last_time) # Wait for the next line
            
            # Check that client is still listening
            if CLIENT_CONTEXTS[client_id] != "train_mode2":
                log_message(f"Detected context {CLIENT_CONTEXTS[client_id]} => stopped listening")
                break

            last_time = item['silence_start_ms']/1000
            save_the_audio(client_id, "DROP THIS", False)
            await websocket.send(json.dumps({
                "action": "script_line",
                "client_id": client_id,
                "text": item['text'],
                "send_after": item['silence_end_ms'] - item['silence_start_ms']
            }))
            log_message(f"Sent script line to {client_id}: {item['text']}")

    except Exception as e:
        log_message(f"Error in handle_audio_play for {client_id}: {e}")

async def handle_word_alternatives(websocket, client_id, word):
    """Mocks and sends word alternatives."""
    log_message(f"Generating alternatives for '{word}' for client {client_id}")
    # Mock alternatives
    alternatives = [
        word,
        word.capitalize(),
        "alternative1",
        "alternative2"
    ]
    await websocket.send(json.dumps({
        "action": "word_alternatives",
        "client_id": client_id,
        "word": word,
        "alternatives": alternatives
    }))

async def handle_tts(websocket, client_id, text):
    """Mocks a TTS response."""
    log_message(f"Generating TTS for '{text}' for client {client_id}")
    # Mock: Send back an empty string as placeholder for audio data
    await websocket.send(json.dumps({
        "action": "tts_audio",
        "client_id": client_id,
        "audioData": "" # In real app, this would be base64 audio
    }))

async def handle_practice_phrase_request(websocket, client_id):
    """
    Selects a random practice phrase and sends it to the client.
    """
    client_name = CLIENT_NAMES[client_id]
    practice_phrases = json.load(open(f"clients/{client_name}/practice_words.json"))

    phrase = random.choice(practice_phrases)
    log_message(f"Sending practice phrase to {client_id}: {phrase}")
    await websocket.send(json.dumps({
        "action": "practice_phrase",
        "client_id": client_id,
        "phrase": phrase
    }))

async def handle_train_ai_text(client_id):
    async with file_lock:
        
        # 1. Read all content
        client_name = CLIENT_NAMES[client_id] 
        if not os.path.exists(TEXT_LINES_FILE.replace("<ClientName>",client_name)):
            return "Error: File not found."
            
        with open(TEXT_LINES_FILE.replace("<ClientName>",client_name), "r", encoding="utf-8") as f:
            lines = f.readlines()

        # 2. Handle empty file case
        if not lines:
            return "No phrases remaining."

        # 3. Extract data
        if lines[1].startswith("=="):
            lines = lines[1:]
            remaining_block_lines = len("**".join(lines[1:]).split("**==")[0].split("**"))
            original_block_lines = remaining_block_lines
            lines[0] = lines[0][:-1] + f" =={original_block_lines}\n"
        else:
            remaining_block_lines = len("**".join(lines[1:]).split("**==")[0].split("**"))
            original_block_lines = int(lines[0].split("==")[-1])

        
        block_name = lines[0].split("==")[1]
        # Popped line
        popped_line = lines[1].strip()
        
        # 4. Prepare the remaining lines
        remaining_lines = [lines[0]] + lines[2:]

        # 5. Rewrite the file without the first line
        with open(TEXT_LINES_FILE.replace("<ClientName>",client_name), "w", encoding="utf-8") as f:
            f.writelines(remaining_lines)

        finished_lines = original_block_lines - remaining_block_lines
        return popped_line, original_block_lines, finished_lines, block_name

# --- Core Audio Processing ---

async def process_audio_chunk(pcm_bytes, client_id, sample_rate=48000):
    """
    Processes a single audio chunk, resamples, and enqueues for transcription.
    """
    global idx
    try:
        # 1. Decode the 4-byte counter.
        #    We explicitly set signed=False to match the client's setUint32().
        counter = int.from_bytes(pcm_bytes[:4], byteorder='little', signed=False)
        
        # 2. Get the remaining bytes which are the raw PCM data.
        raw_pcm = pcm_bytes[4:]
        
        # 3. Interpret the raw bytes as a NumPy array of float32 values.
        #    This is correct as np.float32 is equivalent to the client's Float32Array.
        float32_array = np.frombuffer(raw_pcm, dtype=np.float32)

        # 4. Resample to 16 kHz (or your target sample rate)
        float32_array_resampled = librosa.resample(float32_array, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
        
        # Optional: Save for debugging
        client_name = CLIENT_NAMES[client_id]
        sf.write(f"clients/{client_name}/tmp_wav/{idx}.wav", float32_array_resampled, samplerate=SAMPLE_RATE)
        
        # 5. Get the context for this client
        context = CLIENT_CONTEXTS.get(client_id, "default")
        
        # 6. Enqueue for transcription (now with context)
        await TO_TRANSCRIBE.put((counter, float32_array_resampled, client_id, context))
        
        print(f"Processed chunk #{counter} for client {client_id}") # Added a print for clarity
        idx += 1
        
    except Exception as e:
        log_message(f"Error in process_audio_chunk: {e}")

async def save_the_audio(client_id, annotation, save_data):
    # 1. Setup Paths
    client_name = CLIENT_NAMES[client_id]
    base_dir = Path(f"clients/{client_name}/recordings")
    audio_dir = base_dir / "audio"
    csv_path = base_dir / "annotation.csv"
    client_name = CLIENT_NAMES[client_id]
    tmp_dir = Path(f"clients/{client_name}/tmp_wav")

    audio_dir.mkdir(parents=True, exist_ok=True)

    # 2. Get and Sort Files Numerically
    # We look for .wav files, but we sort based on the integer value of the name
    # f.stem gives "0" from "0.wav", int() makes it a number.
    try:
        wav_files = sorted(
            tmp_dir.glob("*.wav"), 
            key=lambda f: int(f.stem)
        )
    except ValueError:
        print("Error: Found non-numeric filenames in tmp_wav. Cannot sort.")
        return

    if not wav_files:
        print("No audio files found in tmp_wav to merge.")
        return

    print(f"Merging files in order: {[f.name for f in wav_files]}")

    # 3. Merge Audio
    if save_data:
        combined_audio = AudioSegment.empty()
        for wav_file in wav_files:
            segment = AudioSegment.from_wav(wav_file)
            combined_audio += segment

        # 4. Generate Filenames and Paths
        now = datetime.now()
        filename_ts = now.strftime("%Y-%m-%d_%H-%M-%S")
        csv_ts = now.strftime("%Y-%m-%d %H:%M:%S")
        
        output_filename = f"recording_{filename_ts}.wav"
        output_path = audio_dir / output_filename

        # 5. Export Merged File
        combined_audio.export(output_path, format="wav")

        # 6. Update CSV
        file_exists = csv_path.exists()
        context = CLIENT_CONTEXTS[client_id] if client_id in CLIENT_CONTEXTS.keys() else 'default'
        with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["annotation", "timestamp", "file_path","context"])
            writer.writerow([annotation, csv_ts, str(output_path), context])

        print(f"Saved merged audio to: {output_path}")

    # 7. Cleanup
    # Delete the temporary chunks now that the full file is saved
    for wav_file in wav_files:
        try:
            wav_file.unlink()
        except Exception as e:
            print(f"Warning: Could not delete {wav_file}: {e}")
            
    print("Temporary files cleared.")

# --- Main WebSocket and Transcription Loops ---

async def websocket_listener(websocket):
    """
    Listens for messages from the server and routes them.
    """
    global CURRENT_CLIENT_ID_FOR_AUDIO
    
    log_message("WebSocket Listener started.")
    async for msg in websocket:
        if isinstance(msg, bytes):
            # Binary audio data
            if CURRENT_CLIENT_ID_FOR_AUDIO:
                await process_audio_chunk(msg, CURRENT_CLIENT_ID_FOR_AUDIO)
            else:
                log_message("Received audio data but no client_id is set. Ignoring.")
        
        elif isinstance(msg, str):
            try:
                msg_object = json.loads(msg)
                print(msg_object)
                action = msg_object.get("action")
                client_id = msg_object.get("client_id") # Present on all forwarded client messages
                therapist_id = msg_object.get("therapist_id")

                if action == "client_id":
                    # This message precedes binary audio data
                    CURRENT_CLIENT_ID_FOR_AUDIO = msg_object["client_id"]
                    log_message(f"Set active audio client to: {CURRENT_CLIENT_ID_FOR_AUDIO}")
                
                elif action == "select_vocabulary":
                    # Use this to set the context
                    context = msg_object["argument"]
                    if client_id:
                        CLIENT_CONTEXTS[client_id] = context
                        log_message(f"Context for {client_id} set to: {context}")
                        #change_vocabulary(context) # Call mock vocab changer
                    else:
                        log_message("Received select_vocabulary without client_id")
                
                elif action == "clear_cumulators":
                    clear_cumulators()

                elif action == "audio_play_started":
                    if client_id:
                        asyncio.create_task(handle_audio_play(websocket, client_id))
                    
                elif action == "request_word_alternatives":
                    if client_id:
                        await handle_word_alternatives(websocket, client_id, msg_object.get("word"))
                
                elif action == "request_tts":
                    if client_id:
                        await handle_tts(websocket, client_id, msg_object.get("text"))

                elif action == "log":
                    log_message(f"[SERVER LOG]: {msg_object.get('msg')}")

                elif action == "add_practice_words":
                    log_message("Received add_practice_words request from therapist.")
                    try:
                        new_phrases = msg_object.get("phrases", '')[0].replace(";",",").replace(".",",").split(",")
                        client_name = CLIENT_NAMES[client_id]
                        practice_words_path = f"clients/{client_name}/practice_words.json"
                        current_phrases = json.load(open(practice_words_path))
                        with open(practice_words_path, 'w') as f:
                            json.dump(current_phrases + new_phrases, f, indent=2)
                        load_content_files() # Reload content
                        await websocket.send(json.dumps({
                            "action": "therapist_response",
                            "therapist_id": therapist_id,
                            "type": "add_words_success"
                        }))
                    except Exception as e:
                        log_message(f"Error saving practice words: {e}")
                        await websocket.send(json.dumps({
                            "action": "therapist_response",
                            "therapist_id": therapist_id,
                            "type": "error",
                            "message": f"Failed to save words: {e}"
                        }))

                elif action == "add_conversation_topic":
                    log_message("Received add_conversation_topic request from therapist.")
                    try:
                        topic = msg_object.get("topic"," obyčejný, generický small talk") # Assuming multiple topics
                        log_message(f"Generating artificial conversation for: {topic}")
                        client_name = CLIENT_NAMES[client_id]
                        conversations.generate(topic, "artificial_conversation",client_name)

                        load_content_files() # Reload content
                        await websocket.send(json.dumps({
                            "action": "therapist_response",
                            "therapist_id": therapist_id,
                            "type": "add_topic_success"
                        }))
                    except Exception as e:
                        log_message(f"Error saving topics: {e}")
                        await websocket.send(json.dumps({
                            "action": "therapist_response",
                            "therapist_id": therapist_id,
                            "type": "error",
                            "message": f"Failed to save topics: {e}"
                        }))

                elif action == "load_practice_phrase":
                    await handle_practice_phrase_request(websocket, client_id)
                
                elif action == "load_training_text":
                    text, original_block_lines, finished_lines, block_name = await handle_train_ai_text(client_id)
                    await websocket.send(json.dumps({
                            "action": "training_text_line",
                            "client_id": client_id,
                            "text": text,
                            "original_block_lines": original_block_lines,
                            "finished_lines": finished_lines,
                            "block_name": block_name})) 
                
                elif action == "save_the_audio":
                    text = msg_object.get("text")
                    save_data = msg_object.get("save")
                    clear_cumulators()
                    context = CLIENT_CONTEXTS[client_id] if client_id in CLIENT_CONTEXTS.keys() else 'default'
                    if context == "train_mode2": text = text.split(":")[1]
                    await save_the_audio(client_id, text, save_data)

                elif action == "set_client_name":
                    client_name = msg_object.get("client_name", None)
                    if client_id:
                        CLIENT_NAMES[client_id] = client_name
                        log_message(f"Name for {client_id} set to: {client_name}")
                    else:
                        log_message("Received set_client_name without client_id")
                
                elif action == "load_conversation_audio":
                    log_message(f"Handling load_conversation_audio request for client {client_id}")
                    try:
                        # 1. Find the latest audio file
                        client_name = CLIENT_NAMES[client_id]
                        audio_dir = conversations.AUDIO_DIR.replace("<ClientName>",client_name)
                        mp3_files = [
                            os.path.join(audio_dir, f) 
                            for f in os.listdir(audio_dir) 
                            if f.endswith('.mp3')
                        ]

                        if mp3_files:
                            latest_file = max(mp3_files, key=os.path.getmtime)
                            log_message(f"Latest conversation found: {latest_file}")
                            
                            # 2. Upload to Node.js Server
                            if os.path.exists(latest_file):
                                with open(latest_file, 'rb') as f:
                                    files = {'audio_file': (os.path.basename(latest_file), f, 'audio/mpeg')}
                                    
                                    # [UPDATED] Include client_id in the POST request data
                                    data = {'client_id': client_id}
                                    
                                    # Send POST request
                                    response = requests.post(NODE_UPLOAD_URL, files=files, data=data)
                                    
                                    if response.status_code == 200:
                                        log_message(f"Upload successful. Node server will notify client {client_id} directly.")
                                        # Note: We do NOT send a WebSocket message here anymore.
                                    else:
                                        log_message(f"Node server upload failed: {response.text}")
                        else:
                            log_message("No generated conversations found on disk.")
                    except Exception as e:
                        log_message(f"Error serving conversation audio: {e}")

            except Exception as e:
                log_message(f"Error parsing JSON message: {e}")

async def transcription_loop(websocket):
    """
    Pulls audio from the queue, transcribes it, and sends results back.
    """
    global CURRENT_VOCAB_CONTEXT # <-- Add this
    log_message("Transcription Loop started.")
    loop = asyncio.get_running_loop()
    
    while True:
        # 1. Get data from queue (now includes context)
        counter, audio_data, client_id, context = await TO_TRANSCRIBE.get()
        if len(audio_data)/SAMPLE_RATE < MIN_AUDIO_SECONDS and counter: continue
        if not client_id:
            log_message(f"[#{counter}] No client_id for audio, skipping transcription.")
            continue
        
        # 3. Run transcription
        # (transcribe_audio will now use the vocab set by change_vocabulary)
        text = await loop.run_in_executor(executor, transcribe_audio, audio_data)
        
        if text:
            # 'context' is now pulled from the queue, no need for .get()
            log_message(f"[#{counter}] Transcription for {client_id} (Context: {context}): {text}")
            # 4. Send transcription back
            await websocket.send(json.dumps({
                "action": "transcription",
                "text": text,
                "client_id": client_id,
                "context": context
            }))
            
            # 3. If "practice" context, send analysis
            if context == "practice":
                analysis = compute_and_compare_analysis(audio_data)
                await websocket.send(json.dumps({
                    "action": "acoustic_analysis",
                    "client_id": client_id,
                    "analysis": analysis
                }))
                log_message(f"Sent acoustic analysis to {client_id}")
        
        TO_TRANSCRIBE.task_done()

# --- Server Health and Connection Logic ---

async def wait_for_server(max_retries=4, wait_seconds=30):
    """Pings the HTTP server to see if it's awake."""
    log_message(f"Checking server at {HEALTH_CHECK_URL}...")
    for attempt in range(1, max_retries + 1):
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(HEALTH_CHECK_URL) as response:
                    log_message(f"Server responded with status: {response.status}")
                    if response.status == 200:
                        return True
        except Exception as e:
            log_message(f"Attempt {attempt} failed to reach server: {e}")

        if attempt < max_retries:
            log_message(f"Retrying in {wait_seconds} seconds...")
            await asyncio.sleep(wait_seconds)
    log_message("Failed to reach server after multiple attempts.")
    return False

async def keep_server_alive():
    """Sends periodic pings to prevent Render.com from spinning down."""
    while True:
        await asyncio.sleep(60 * 5) # Every 5 minutes
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(HEALTH_CHECK_URL) as response:
                    log_message(f"Keep-alive ping status: {response.status}")
        except Exception as e:
            log_message(f"Keep-alive ping failed: {e}")

async def main():
    if not await wait_for_server():
        return # Abort if server unreachable

    log_message(f"Connecting to WebSocket at {SERVER_URI}")
    async with websockets.connect(SERVER_URI, ping_interval=20, ping_timeout=20) as websocket:
        log_message("Connected to server")
        
        # Register as a transcriber
        await websocket.send(json.dumps({
            "action": "register_client",
            "role": "transcriber"
        }))

        # Load the vocabularies
        load_content_files()

        # Run listener, transcriber, and keep-alive concurrently
        await asyncio.gather(
            websocket_listener(websocket),
            transcription_loop(websocket),
            keep_server_alive()
        )

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log_message("Client stopped manually.")