import json
import os
import re
import openai
from gtts import gTTS
from pydub import AudioSegment
from pydub.effects import speedup
from datetime import datetime

# --- Configuration ---
# Ensure you have these folders created or the script will make them
BASE_DIR = os.getcwd()
AUDIO_DIR = os.path.join(BASE_DIR, "clients", "<ClientName>", "artificial_conversations")
PROMPTS_DIR = os.path.join(BASE_DIR, "clients", "<ClientName>", "prompts")
API_KEY_PATH = os.path.join(BASE_DIR, "knowledge_base", "secret_knowledge", "openai_api_key.txt")

def load_api_key():
    """
    Loads API key with verbose error handling to debug path issues.
    """
    print(f"--- Loading API Key ---")
    print(f"Looking at path: {API_KEY_PATH}")
    
    key = ""
    try:
        with open(API_KEY_PATH, 'r') as f:
            key = f.read().strip()
            print("Key found in file.")
    except FileNotFoundError:
        print(f"File not found at {API_KEY_PATH}. Checking environment variable 'OPENAI_API_KEY'...")
        key = os.environ.get("OPENAI_API_KEY", "").strip()

    if not key:
        # This prevents the obscure 'Illegal header value' error
        raise ValueError(
            f"\nCRITICAL ERROR: API Key is empty or missing.\n"
            f"1. Check if file exists: {API_KEY_PATH}\n"
            f"2. Or set environment variable OPENAI_API_KEY\n"
        )
    
    return key

def make_robotic(audio_segment):
    """
    Aggressive robotic filter:
    1. Pitch down and slow down (Deep/Slow)
    2. Metallic Comb Filter (overlay with short delays)
    3. Glitch/Stutter effect
    """
    # 1. Lower and Slower (Resampling technique)
    # By playing the samples back at a lower rate, we drop pitch and speed simultaneously
    slow_factor = 0.8 # 80% speed
    new_sample_rate = int(audio_segment.frame_rate * slow_factor)
    
    # _spawn creates a new segment with the original raw data but modified metadata
    processed_audio = audio_segment._spawn(audio_segment.raw_data, overrides={'frame_rate': new_sample_rate})
    # set_frame_rate converts it back to standard rate so it's compatible with other segments
    processed_audio = processed_audio.set_frame_rate(audio_segment.frame_rate)

    # 2. Less Harmonic / Metallic (Comb Filter)
    # Overlaying with very short delays (2-10ms) creates phase cancellation giving a metallic ring
    processed_audio = processed_audio.overlay(processed_audio, position=4)
    
    # 3. Glitchier (Stutter & Distortion)
    # Slice audio into small chunks
    chunk_len = 40 # ms
    chunks = [processed_audio[i:i+chunk_len] for i in range(0, len(processed_audio), chunk_len)]
    
    glitched_audio = AudioSegment.empty()
    for i, chunk in enumerate(chunks):
        # Add some gain to induce mild clipping/distortion
        chunk = chunk + 2 
        
        glitched_audio += chunk
        
        # Stutter effect: Repeat every 6th chunk
        if i > 0 and i % 6 == 0:
            glitched_audio += chunk

    return glitched_audio

def format_and_generate_script(content_prompt, prompt_type, client, client_name):
    """
    Generates the text script using OpenAI.
    """
    prompt_file = os.path.join(PROMPTS_DIR.replace("<ClientName>",client_name), f"{prompt_type}.json")
    
    if not os.path.exists(prompt_file):
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")

    header_data = json.load(open(prompt_file))
    
    # specific keys based on user's structure
    form_prompt = header_data.get("form_prompt", [])
    character_a = header_data.get("characterA", "Speaker A")
    character_b = header_data.get("characterB", "Speaker B")
    greeting = header_data.get("greeting", "")
    bait = header_data.get("bait", "")

    # 1. Clean form prompt - Replace placeholders
    cleaned_prompt_lines = []
    for line in form_prompt:
        temp_line = line
        for key, val in header_data.items():
            if isinstance(val, str) and key in temp_line:
                temp_line = temp_line.replace(f"{{{key}}}", val).replace(key, val)
        cleaned_prompt_lines.append(temp_line)

    # 2. Construct the full prompt
    lines = [cleaned_prompt_lines[0], content_prompt] + cleaned_prompt_lines[1:] + ["\n"] + greeting + bait
    full_prompt = "\n".join(lines)

    print("--- Prepared prompt ---")

    print(full_prompt)

    print(f"--- Generating Script for {character_a} and {character_b} ---")

    # 3. Call OpenAI
    response = client.chat.completions.create(
        model="gpt-4o-mini", 
        messages=[
            {"role": "system", "content": "You are a scriptwriter."},
            {"role": "user", "content": full_prompt}
        ]
    )
    
    new_script_content = response.choices[0].message.content

    # Combine greeting and new content
    final_script = "\n".join(greeting + [new_script_content])
    
    return final_script, character_a, character_b

def generate(content_prompt, prompt_type,client_name):
    # Load key first to fail early if missing
    api_key = load_api_key()
    client = openai.OpenAI(api_key=api_key)
    local_audio_dir = AUDIO_DIR.replace("<ClientName>",client_name)

    # 1. Generate Text
    script_text, char_a_name, char_b_name = format_and_generate_script(content_prompt, prompt_type, client, client_name)
    
    print("\n--- Generated Script ---")
    print(script_text)
    print("------------------------\n")

    # 2. Parse Script line by line
    pattern = re.compile(r"^([^:]+):\s*(.+)$")
    
    conversation_audio = AudioSegment.empty()
    silence = AudioSegment.silent(duration=500) 
    long_silence = AudioSegment.silent(duration=8000) 
    
    # New: Tracking variables for metadata
    char_a_metadata = []
    current_timeline_ms = 0

    os.makedirs(os.path.join(local_audio_dir, "temp"), exist_ok=True)

    lines = script_text.splitlines()
    
    print("--- Generating Audio ---")

    for i, line in enumerate(lines):
        if not line.strip(): continue

        match = pattern.match(line)
        if match:
            speaker = match.group(1).strip()
            text = match.group(2).strip()
            
            if not text or text.startswith("("): continue

            print(f"Processing line {i}: {speaker}")

            lang = 'cs' 
            
            try:
                tts = gTTS(text=text, lang=lang, slow=False)
                temp_path = os.path.join(local_audio_dir, "temp", f"line_{i}.mp3")
                tts.save(temp_path)
                
                segment = AudioSegment.from_mp3(temp_path)
                
                is_robot_scene = (prompt_type == "artificial_conversation")
                
                if is_robot_scene and speaker == char_b_name:
                    segment = make_robotic(segment)
                
                # --- Calculate Durations ---
                speech_duration = len(segment)
                
                # Determine which silence to use based on original logic
                # (Assuming char_a uses long_silence because they are != char_b_name)
                current_silence_segment = long_silence if speaker != char_b_name else silence
                silence_duration = len(current_silence_segment)

                # --- Record Metadata for Character A ---
                if speaker == char_a_name:
                    # The silence starts immediately after this speech segment ends
                    silence_start_time = current_timeline_ms + speech_duration
                    silence_end_time = silence_start_time + silence_duration
                    
                    char_a_metadata.append({
                        "line_index": i,
                        "text": text,
                        "silence_start_ms": silence_start_time,
                        "silence_end_ms": silence_end_time
                    })

                # --- Update Audio and Timeline ---
                conversation_audio += segment
                conversation_audio += current_silence_segment
                
                # Increment timeline by total length of this turn (speech + silence)
                current_timeline_ms += (speech_duration + silence_duration)

            except Exception as e:
                print(f"Error generating audio for line {i}: {e}")

    # 5. Export Final Audio and JSON
    now = datetime.now()
    base_filename = f"{prompt_type}_{now.day}_{now.month}_{now.year}_{now.hour}_{now.minute}_{now.second}"
    
    # Save Audio
    output_audio_path = os.path.join(local_audio_dir, f"{base_filename}.mp3")
    conversation_audio.export(output_audio_path, format="mp3")
    
    # Save JSON Metadata
    output_json_path = os.path.join(local_audio_dir, f"{base_filename}.json")
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump({
            "character_a": char_a_name,
            "lines": char_a_metadata
        }, f, ensure_ascii=False, indent=4)
    
    import shutil
    shutil.rmtree(os.path.join(local_audio_dir, "temp"))

    print(f"\nSuccess! Conversation saved to: {output_audio_path}")
    print(f"Metadata saved to: {output_json_path}")

if __name__ == "__main__":
    # Ensure a dummy prompt file exists for testing
    generate("kubánský bar na národní třídě", "artificial_conversation","dev")