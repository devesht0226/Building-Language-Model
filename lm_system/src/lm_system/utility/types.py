from enum import Enum
import re

EPSILON = 1e-10

SpecialTokens = Enum('SpecialTokens', [
    ('UNK', "[UNK]"),
    ('BOS', "[BOS]"),
    ('EOS', "[EOS]"),
    ('SEP', "[SEP]"),
    ('PAD', "[PAD]"),
    ('EMO', "[EMO]"),  # Emoticons, Emojis, Kaomojis
    ('REF', "[REF]"),  # Refernces, like usernames or email addresses
    ])

re_special_tokens = re.compile(r'\[UNK\]|\[EOS\]|\[BOS\]|\[SEP\]|\[PAD\]|\[EMO\]|\[REF\]')
