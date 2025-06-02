import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from lm_system.tokenizer import Tokenizer
from lm_system.dataset import Dataset
import lm_system.settings as cfg
import json
import os


class LanguageModelingDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_name, tokenizer, seq_len=6):
        self.seq_len = seq_len
        self.tokenizer = tokenizer
        base_dataset = Dataset.get(dataset_name)

        token_ids = []
        for document in base_dataset:
            encoded = tokenizer(document)["input_ids"]
            if encoded.dim() > 1:
                encoded = encoded.squeeze(0)
            token_ids.extend(encoded.tolist())

        if len(token_ids) <= seq_len:
            raise ValueError("Dataset too small for given sequence length.")
        self.data = token_ids

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_len]
        y = self.data[idx + 1:idx + self.seq_len + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class CustomRNNModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, hidden_dim=128, num_layers=1, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn_layers = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)

        for i in range(num_layers):
            input_dim = embedding_dim if i == 0 else hidden_dim
            self.rnn_layers.append(nn.Linear(input_dim + hidden_dim, hidden_dim))

        self.output_layer = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        emb = self.embedding(x).to(x.device)
        batch_size, seq_len, _ = emb.size()

        if hidden is None:
            hidden = [torch.zeros(batch_size, self.rnn_layers[0].out_features, device=emb.device)
                      for _ in self.rnn_layers]

        outputs = []
        for t in range(seq_len):
            inp = emb[:, t, :]
            new_hidden = []
            for i, rnn in enumerate(self.rnn_layers):
                inp_combined = torch.cat([inp, hidden[i]], dim=1)
                h_t = torch.tanh(rnn(inp_combined))
                h_t = self.dropout(h_t)
                new_hidden.append(h_t)
                inp = h_t
            hidden = new_hidden
            outputs.append(h_t.unsqueeze(1))

        out = torch.cat(outputs, dim=1)
        logits = self.output_layer(out)
        return logits, hidden


class Trainer:
    def __init__(self, model, dataloader, optimizer, criterion, device):
        self.model = model
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device

    def train(self, epochs=3):
        self.model.to(self.device)
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for x, y in self.dataloader:
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                self.optimizer.zero_grad()
                logits, _ = self.model(x)
                loss = self.criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            avg = total_loss / len(self.dataloader)
            print(f"[Epoch {epoch + 1}] Loss: {avg:.4f}")


class TextGenerator:
    def __init__(self, model, tokenizer, device="cpu"):
        self.model = model.eval().to(device)
        self.tokenizer = tokenizer
        self.device = device

    def top_k_sampling(self, logits, top_k=10, temperature=1.0):
        logits = logits / temperature
        top_k = min(top_k, logits.size(-1))
        top_logits, top_indices = torch.topk(logits, top_k)
        probs = torch.softmax(top_logits, dim=-1)
        sampled_index = torch.multinomial(probs, 1).item()
        return top_indices[sampled_index].item()

    def generate(self, seed_tokens, max_tokens=50, temperature=1.0, top_k=10):
        unk_id = self.tokenizer.token_to_id.get("[UNK]", 0)
        ids = [self.tokenizer.token_to_id.get(tok, unk_id) for tok in seed_tokens]
        input_ids = torch.tensor([ids], dtype=torch.long).to(self.device)
        hidden = None
        result = seed_tokens.copy()

        with torch.no_grad():
            for _ in range(max_tokens):
                logits, hidden = self.model(input_ids, hidden)
                last_logits = logits[:, -1, :].squeeze(0)
                next_token_id = self.top_k_sampling(last_logits, top_k=top_k, temperature=temperature)
                next_token = self.tokenizer.id_to_token.get(next_token_id, "[UNK]")
                result.append(next_token)
                input_ids = torch.tensor([[next_token_id]], dtype=torch.long).to(self.device)
                if next_token == "[END]":
                    break
        return " ".join(result)


def save_config(config, path="config.json"):
    with open(path, "w") as f:
        json.dump(config, f, indent=4)
    print(f"\n✅ Model config saved to {path}")


def main():
    tokenizer_name = "whitespace-shakespeare-50000"
    dataset_name = "shakespeare"
    seq_len = 20
    batch_size = 64
    learning_rate = 0.001
    epochs = 3

    from lm_system.tokenizer import WhitespaceTokenizer
    tokenizer = WhitespaceTokenizer(trained_tok_name=tokenizer_name)

    dataset = LanguageModelingDataset(dataset_name=dataset_name, tokenizer=tokenizer, seq_len=seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

    vocab_size = len(tokenizer.token_to_id)
    embedding_dim = 64
    hidden_dim = 128
    num_layers = 1
    dropout = 0.3

    model = CustomRNNModel(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    trainer = Trainer(model, dataloader, optimizer, criterion, device)
    trainer.train(epochs=epochs)

    # Save model config
    save_config({
        "vocab_size": vocab_size,
        "embedding_dim": embedding_dim,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout
    })

    generator = TextGenerator(model, tokenizer, device)

    # === Only Prompt from User ===
    prompt = input("Enter your prompt (space-separated tokens): ").strip().split()

    # Fixed temperature and top_k
    temperature = 1.0
    top_k = 10

    print("\nGenerated Text:\n", generator.generate(prompt, max_tokens=50, temperature=temperature, top_k=top_k))


if __name__ == "__main__":
    main()
