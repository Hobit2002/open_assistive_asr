# Open Assistive ASR

This repository provides an open-source framework for assistive Automatic Speech Recognition (ASR) powered by the Whisper Base model. Designed as a full-stack web application (frontend and backend), it facilitates data collection, personalized model training, and real-time usage for people with speech impediments. 

## Contents
- [User Guide](#user-guide)
  - [🗣️ User Interface](#️-user-interface)
    - [1. Data Collection](#1-data-collection)
    - [2. Practicing](#2-practicing)
    - [3. Communication Aid](#3-communication-aid)
  - [🩺 Therapist Interface](#-therapist-interface)
- [Running the System](#running-the-system)
  - [1. Web Server](#1-web-server)
  - [2. Transcription Backend](#2-transcription-backend)
- [Model Training](#model-training)

## User Guide

The application provides two distinct interfaces tailored for specific roles: one for **Users** (clients) and one for **Speech Therapists**. 

### 🗣️ User Interface

Designed for individuals with speech impediments, this interface offers three core features:

![Image: Main User Screen](documentation/img/main_user_screen.png)

#### 1. Data Collection
This module gathers audio data to help fine-tune the user's personalized model. It supports two modes:
* **Reading Mode:** The user presses a button and reads a displayed line of text.

![Image: Reading Mode](documentation/img/reading_mode.png)

* **Conversational Mode:** The user listens to a streamed conversation between two characters and repeats the sentences spoken by a designated character.

![Image: Artificial Conversations Mode](documentation/img/artificial_conversations_mode.png)

#### 2. Practicing
Users can view practice utterances assigned by their speech therapist. They can record themselves repeating the phrases, and real-time transcription feedback will appear below the prompt.

![Image: Practicing Mode](documentation/img/practicing_mode.png)

#### 3. Communication Aid
Users can toggle the microphone button to start speaking, and real-time transcriptions will appear inside the button interface. If the transcription is inaccurate, users can manually type their intended message in the text box below.


![Image: Communication Aid](documentation/img/communication_aid.png)

---

### 🩺 Therapist Interface

This interface provides speech therapists with tools to manage their clients' progress and generate training data:

![Image: Main Therapist Screen](documentation/img/main_therapist_screen.png)

* **Manage Practice Utterances:** Therapists can input specific phrases for their clients to practice.

![Image: Add Utterances](documentation/img/add_utterances.png)

* **Generate Conversation Topics:** Therapists can set a specific topic, and the system will automatically generate an artificial conversation around it. This conversation is then stored and used in the user's Data Collection module.

![Image: Generate Conversations](documentation/img/generate_conversations.png)

* **Reading Texts (Coming Soon):** We are currently developing support for therapists to input custom reading texts directly through this interface.

## Running the System

First, clone this repository to your local machine.

### 1. Web Server
Ensure you have Node installed, then install the dependencies and start the server in an environment with internet access:
```bash
npm install
node server.js
```

### 2. Transcription Backend
**Prerequisite:** Ensure your environment supports CUDA for GPU acceleration.

1. Activate the Conda environment using the provided YAML file:
   ```bash
   conda env create -f environment.yml
   conda activate assistive_asr
   ```
2. Ensure the Whisper Base model is downloaded and located in your desired path (`/artifacts/checkpoint`). Specify its exact path in the `MODEL_PATH` variable in `whisper_client/transcriber.py`.
4. Open `whisper_client/client.py` and set the `SERVER_DOMAIN` variable.
5. Create a file `knowledge_base/secret_knowledge/openai_api_key.txt` and put there your OpenAI API key.
6. Run the client:
   ```bash
   python whisper_client/client.py
   ```

## Model Training

To make the model more robust, we highly recommend pre-training it using an approach similar to the one described in the [TracheoSpeech_ASR repository](https://github.com/Hobit2002/TracheoSpeech_ASR).

**Steps for Fine-Tuning:**
1. Navigate to the specific client's folder inside the `clients` directory.
2. Create a subfolder named `fine_tuning`.
3. Copy the audio recordings you intend to use for training from the `recordings/audio` subfolder into your new `fine_tuning` folder.
4. *Optional:* Adjust the training hyperparameters in `fine_tuning/whisper_config.py`.
5. Start the training process. *(Note: Ensure you have GPU acceleration and several gigabytes of free storage available for this step).*
   ```bash
   python fine_tuning/train_whisper.py {client_name}
   ```
The newly trained model will be saved to the `artifacts/checkpoint` directory.

> ⚠️ **IMPORTANT LIMITATION:**
> **While the system supports managing multiple users, it currently cannot handle running several personalized models for different people simultaneously. We are aware of this limitation and are committed to resolving it as our active user base grows.**
