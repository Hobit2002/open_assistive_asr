const express = require('express');
const http = require('http');
const WebSocket = require('ws');
const { v4: uuidv4 } = require('uuid');
const path = require('path');
const fs = require('fs');
const { error } = require('console');
const url = require('url'); 
const multer = require('multer'); // Required for file uploads

const app = express();
const server = http.createServer(app);
const wss = new WebSocket.Server({ server });

// --- Configuration ---
const domain = process.env.RENDER_EXTERNAL_HOSTNAME || "localhost:3000";
const httpProtocol = process.env.RENDER_EXTERNAL_HOSTNAME ? "https" : "http";
const PORT = process.env.PORT || 3000;

// --- File Upload Configuration (Multer) ---
// Ensure uploads directory exists
const uploadDir = path.join(__dirname, 'uploads');
if (!fs.existsSync(uploadDir)) {
    fs.mkdirSync(uploadDir);
}

const storage = multer.diskStorage({
    destination: function (req, file, cb) {
        cb(null, uploadDir);
    },
    filename: function (req, file, cb) {
        // Use timestamp + original name to avoid collisions
        const uniqueSuffix = Date.now() + '-' + Math.round(Math.random() * 1E9);
        // clean the original name of weird characters just in case
        const safeName = file.originalname.replace(/[^a-zA-Z0-9.-]/g, '_');
        cb(null, uniqueSuffix + '-' + safeName);
    }
});

const upload = multer({ storage: storage });

// --- Static File Serving ---
app.use(express.static(path.join(__dirname)));
// Explicitly serve uploads if not caught by root static (though root static usually catches it)
app.use('/uploads', express.static(path.join(__dirname, 'uploads')));

// --- Routes ---

app.get('/', (req, res) => {
    res.sendFile(path.join(__dirname, 'pages/index.html'));
});

app.get('/therapist*', (req, res) => {
    res.sendFile(path.join(__dirname, 'pages/therapist_client.html'));
});

app.get('*', (req, res) => {
    res.sendFile(path.join(__dirname, 'pages/index.html'));
});

// ---- WebSocket Logic Storage ----
// Defined early so the route can access it
const clients = new Map(); 
const transcribers = new Set();
const therapists = new Map(); 

// [UPDATED] API Endpoint for Python Client to upload audio
// Now notifies the specific WebSocket client directly
app.post('/upload_audio', upload.single('audio_file'), (req, res) => {
    if (!req.file) {
        return res.status(400).send('No file uploaded.');
    }

    console.log(`File uploaded: ${req.file.filename}`);
    const fileUrl = `/uploads/${req.file.filename}`;

    // 1. Extract Client ID from the POST body
    const clientId = req.body.client_id;

    if (clientId) {
        // 2. Find the corresponding WS connection
        const clientWs = clients.get(clientId);

        // 3. Send 'audio_file' to that ws connection
        if (clientWs && clientWs.readyState === WebSocket.OPEN) {
            console.log(`Notifying client ${clientId} directly via WebSocket.`);
            clientWs.send(JSON.stringify({
                action: 'audio_file',
                url: fileUrl
            }));
        } else {
            console.log(`Client ${clientId} not found or not connected.`);
        }
    } else {
        console.log("No client_id provided in upload request.");
    }

    res.json({ 
        message: 'File uploaded and client notified (if connected)',
        url: fileUrl 
    });
});

// ---- WebSocket Logic ----

const session_id = uuidv4(); 

console.log(`Server starting on port ${PORT}...`);

wss.on('connection', (ws) => {
    ws.id = uuidv4();
    ws.role = null;
    console.log(`New connection, ID: ${ws.id}`);

    ws.on('message', (data, isBinary) => {
        try {
            if (!isBinary) {
                const msg = JSON.parse(data.toString());
                
                // --- Role Registration ---
                if (msg.action === 'register_client') {
                    ws.role = msg.role;
                    if (ws.role === "client") {
                        console.log(`Client (web app) connected: ${ws.id}`);
                        clients.set(ws.id, ws);
                        ws.send(JSON.stringify({ action: 'session_id', id: ws.id }));

                    } else if (ws.role === "transcriber") {
                        console.log("Transcriber (Python) connected");
                        transcribers.add(ws);

                    } else if (ws.role === "therapist") {
                        console.log(`Therapist (admin) connected: ${ws.id}`);
                        therapists.set(ws.id, ws);
                        ws.send(JSON.stringify({ action: 'session_id', id: ws.id })); 
                    }
                }

                // --- Messages from Transcriber (Python) ---
                else if (ws.role === 'transcriber') {
                    const targetClient = clients.get(msg.client_id);
                    
                    if (msg.action === 'therapist_response') {
                        const targetTherapist = therapists.get(msg.therapist_id);
                        if (targetTherapist && targetTherapist.readyState === WebSocket.OPEN) {
                            targetTherapist.send(JSON.stringify({ 
                                type: msg.type, 
                                message: msg.message || null 
                            }));
                        }
                    }

                    else if (targetClient && targetClient.readyState === WebSocket.OPEN) {
                        // Forwarding messages to Client
                        // Note: 'audio_file' is now handled by the POST request logic above, 
                        // but we keep this for generic message forwarding safety.
                        if (['transcription', 'script_line', 'acoustic_analysis', 'word_alternatives', 'tts_audio', 'practice_phrase', 'training_text_line'].includes(msg.action)) {
                            if (typeof data === 'object' && !Buffer.isBuffer(data)) {
                                // It's already an object, we must stringify it back to JSON
                                targetClient.send(JSON.stringify(msg));
                            } else {
                                // It's a Buffer or String (raw), safe to pass through
                                targetClient.send(data.toString());
                            }
                        }
                    }
                }

                // --- Messages from Client (Web App) ---
                else if (ws.role === 'client') {
                    const availableTranscriber = Array.from(transcribers).find(t => t.readyState === WebSocket.OPEN);
                    
                    // Add client_id to all messages
                    msg.client_id = ws.id; 

                    if (!availableTranscriber) {
                        console.log("No transcriber available to handle client message.");
                        return;
                    }

                    if (['audio_play_started','request_word_alternatives','request_tts','log','select_vocabulary','clear_cumulators','load_practice_phrase','load_training_text','save_the_audio','set_client_name'].includes(msg.action)) {
                        availableTranscriber.send(JSON.stringify(msg));
                    }
                    else if (msg.action === 'practice_feedback') {
                        console.log(`Client ${ws.id} feedback: ${msg.status}`);
                    }
                    // [NEW] Routing for Audio Load Request
                    else if (msg.action === 'load_conversation_audio') {
                        console.log(`Client ${ws.id} requesting conversation audio.`);
                        availableTranscriber.send(JSON.stringify({ 
                            action: "load_conversation_audio", 
                            client_id: msg.client_id 
                        }));
                    }
                }
                
                // --- Messages from Therapist (Admin) ---
                else if (ws.role === 'therapist') {
                    const availableTranscriber = Array.from(transcribers).find(t => t.readyState === WebSocket.OPEN);

                    if (['add_practice_words','add_conversation_topic','set_client_name'].includes(msg.action)) {
                        if (availableTranscriber) {
                            msg.therapist_id = ws.id; 
                            availableTranscriber.send(JSON.stringify(msg));
                        } else {
                            ws.send(JSON.stringify({ type: 'error', message: 'No transcriber available.' }));
                        }
                    }
                }

            } else {
                // --- Binary Audio Data ---
                if (ws.role === 'client') {
                    const availableTranscriber = Array.from(transcribers).find(t => t.readyState === WebSocket.OPEN);
                    if (availableTranscriber) {
                        availableTranscriber.send(JSON.stringify({ action: "client_id", client_id: ws.id }));
                        availableTranscriber.send(data);
                    }
                }
            }
        } catch (err) {
            console.error("Error processing message:", err);
        }
    });

    ws.on('close', () => {
        console.log(`Connection closed: ${ws.id} (Role: ${ws.role})`);
        if (ws.role === 'client') clients.delete(ws.id);
        if (ws.role === 'transcriber') transcribers.delete(ws);
        if (ws.role === 'therapist') therapists.delete(ws.id);
    });

    setTimeout(() => {
        if (!ws.role) ws.close();
    }, 5000);
});

server.listen(PORT, () => {
    console.log(`HTTP/WebSocket server listening on ${httpProtocol}://${domain}`);
});