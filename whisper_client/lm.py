import torch, whisper
import torch.nn.functional as F
import torch.nn as nn

EMBED_DIM = 256
HIDDEN_DIM = 512
NUM_LAYERS = 6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

options = whisper.DecodingOptions(language="cs", without_timestamps=True)
tokenizer = whisper.tokenizer.get_tokenizer(True, language="cs", task=options.task)
VOCAB_SIZE = tokenizer.encoding.n_vocab

class LmLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_dim, vocab_size)
        
    def forward(self, input_ids, hidden_state=None):
        embedded = self.embedding(input_ids)
        lstm_out, hidden = self.lstm(embedded, hidden_state)
        # Reshape output for linear layer: (Batch * Seq_Len, Hidden_Dim)
        logits = self.linear(lstm_out.reshape(-1, lstm_out.size(-1)))
        return logits, hidden

def get_model(embed_dim = EMBED_DIM, hidden_dim = HIDDEN_DIM, num_layers = NUM_LAYERS, device = DEVICE, vocab_size = VOCAB_SIZE):
    model = LmLSTM(vocab_size, embed_dim, hidden_dim, num_layers)
    model.to(device)
    return model

def get_reshaped_logits(flat_logits: torch.Tensor, original_input_shape: torch.Size) -> torch.Tensor:
    """
    Reshapes the flattened LSTM output logits back into the sequence format.
    
    Args:
        flat_logits (torch.Tensor): The flattened logits tensor from the Linear layer 
                                    with shape (Batch * Seq_Length, Output_Dim).
        original_input_shape (torch.Size): The size of the original input_ids tensor, 
                                           e.g., torch.Size([batch_size, seq_length]).
                                           
    Returns:
        torch.Tensor: The logits tensor reshaped to (Batch, Seq_Length, Output_Dim).
    """
    batch_size, seq_length = original_input_shape
    output_dim = flat_logits.size(-1) # This is vocab_size

    # The inverse operation of the flattening:
    # (Batch * Seq_Length, Output_Dim) -> (Batch, Seq_Length, Output_Dim)
    reshaped_logits = flat_logits.reshape(batch_size, seq_length, output_dim)
    
    return reshaped_logits