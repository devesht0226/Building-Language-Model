import os
import torch
import torch.nn as nn
from lm_system.tokenizer import WhitespaceTokenizer
from simple_rnn import SimpleRNN, one_hot  # Assuming simple_rnn.py contains your RNN

# === Load dataset text ===
def load_dataset_text(folder_path):
    text = ""
    for filename in os.listdir(folder_path):
        path = os.path.join(folder_path, filename)
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                text += f.read() + " "
    return text.strip()

# === Prepare input-target token sequences ===
def prepare_sequences(tokenizer, text, seq_len):
    encoded = tokenizer(text)
    input_ids = encoded["input_ids"].squeeze(0)
    sequences = []

    for i in range(len(input_ids) - seq_len):
        input_seq = input_ids[i : i + seq_len]
        target_seq = input_ids[i + 1 : i + seq_len + 1]
        sequences.append((input_seq, target_seq))

    return sequences

# === Train loop ===
def train(model, sequences, vocab_size, epochs=5, lr=0.005):
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        total_loss = 0.0
        for input_seq, target_seq in sequences:
            hidden = model.init_hidden()
            optimizer.zero_grad()
            loss = 0.0

            for t in range(len(input_seq)):
                x = one_hot(input_seq[t].item(), vocab_size)
                y = target_seq[t].unsqueeze(0)
                out, hidden = model(x, hidden)
                loss += loss_fn(out, y)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

# === Main ===
if __name__ == "__main__":
    # Dataset and tokenizer
    dataset_path = "lm_system/material/datasets/dev"
    tokenizer = WhitespaceTokenizer(trained_tok_name="whitespace-dev-50000")
    vocab_size = len(tokenizer.vocab)

    # Hyperparameters
    seq_len = 10
    hidden_size = 128
    epochs = 5
    lr = 0.005

    # Load and tokenize data
    print("Loading and tokenizing dataset...")
    text = load_dataset_text(dataset_path)
    sequences = prepare_sequences(tokenizer, text, seq_len)

    # Model init
    model = SimpleRNN(vocab_size, hidden_size, vocab_size)

    print(f"Training on {len(sequences)} sequences...")
    train(model, sequences, vocab_size, epochs=epochs, lr=lr)
