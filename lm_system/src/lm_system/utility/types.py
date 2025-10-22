from enum import Enum

SpecialTokens = Enum('SpecialTokens', [
    ('UNK', "[UNK]"),
    ('BOS', "[BOS]"),
    ('EOS', "[EOS]"),
    ('SEP', "[SEP]"),
    ('PAD', "[PAD]"),
    ])
