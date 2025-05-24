import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from lm_system.tokenizer import Tokenizer
from lm_system.dataset import Dataset  


class LanguageModelingDataset(torch.utils.data.Dataset):
    """
    Wraps tokenized documents from Dataset.get(<name>)
    and returns (x, y) training samples for language modeling.
    """
    def __init__(self, dataset_name, tokenizer, seq_len=20):
        self.seq_len = seq_len
        self.tokenizer = tokenizer

        # Get base dataset (e.g., "dev", "harry-potter", etc.)
        base_dataset = Dataset.get(dataset_name)

        # Collect and tokenize all text
        token_ids = []
        for document in base_dataset:
            encoded = tokenizer(document)["input_ids"]
            if encoded.dim() > 1:
                encoded = encoded.squeeze(0)  # Handle tokenizer returning [1, N] shape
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
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn_layers = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)

        for i in range(num_layers):
            input_dim = embedding_dim if i == 0 else hidden_dim
            self.rnn_layers.append(nn.Linear(input_dim + hidden_dim, hidden_dim))

        self.output_layer = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        emb = self.embedding(x)  # (batch, seq_len, embed_dim)
        batch_size, seq_len, _ = emb.size()

        if hidden is None:
            hidden = [torch.zeros(batch_size, self.rnn_layers[0].out_features, device=emb.device) for _ in self.rnn_layers]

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

        out = torch.cat(outputs, dim=1)  # (batch, seq_len, hidden_dim)
        logits = self.output_layer(out)  # (batch, seq_len, vocab_size)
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
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                logits, _ = self.model(x)
                loss = self.criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            avg = total_loss / len(self.dataloader)
            print(f"[Epoch {epoch+1}] Loss: {avg:.4f}")


class TextGenerator:
    def __init__(self, model, tokenizer, device="cpu"):
        self.model = model.eval().to(device)
        self.tokenizer = tokenizer
        self.device = device

    def generate(self, seed_tokens, max_tokens=50):
        unk_id = self.tokenizer.token_to_id.get("[UNK]", 0)
        ids = [self.tokenizer.token_to_id.get(tok, unk_id) for tok in seed_tokens]
        input_ids = torch.tensor([ids], dtype=torch.long).to(self.device)
        hidden = None
        result = seed_tokens.copy()

        with torch.no_grad():  
            for _ in range(max_tokens):
                logits, hidden = self.model(input_ids, hidden)
                next_token_id = torch.argmax(logits[:, -1, :], dim=-1).item()
                next_token = self.tokenizer.id_to_token.get(next_token_id, "[UNK]")
                result.append(next_token)
                input_ids = torch.tensor([[next_token_id]], dtype=torch.long).to(self.device)
                if next_token == "[END]":
                    break
        return " ".join(result)


# === MAIN ===
def main():
    from lm_system.tokenizer import Tokenizer
    from lm_system.dataset import Dataset

    # Load tokenizer and dataset
    tokenizer = Tokenizer.get("whitespace-dev-50000")
    dataset = LanguageModelingDataset(dataset_name="dev", tokenizer=tokenizer, seq_len=20)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    # Setup model and trainer
    vocab_size = len(tokenizer.vocab)
    model = CustomRNNModel(vocab_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    trainer = Trainer(model, dataloader, optimizer, criterion, device)
    trainer.train(epochs=3)

    # Generate text
    generator = TextGenerator(model, tokenizer, device)
    print(generator.generate(["The", "weather", "is"], max_tokens=50))


if __name__ == "__main__":
    main()
