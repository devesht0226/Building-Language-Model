# Tokenization

## Initial Research 

- https://webis.de/lecturenotes.html#unit-en-text-preprocessing
- https://huggingface.co/docs/transformers/en/tokenizer_summary
- Whitespace
- Rule-based
- Byte-Pair https://arxiv.org/abs/1508.07909
- WordPiece https://static.googleusercontent.com/media/research.google.com/ja//pubs/archive/37842.pdf
- Unigram https://arxiv.org/pdf/1804.10959
- SentencePiece: https://arxiv.org/pdf/1808.06226v1

## Libraries

## TODOs until Summaery

-[x] Whitespace tokenizer
    -[ ] make configurable
    -[ ] check and report which configurations are available
    -[ ] train some whitespace tokenizers with different parameters

-[ ] Improved Whitespace with RegEx (source?)

-[ ] BytePair (subword based)
-[ ] BytePair (byte/character based)
-[ ] WordPiece

## TODOs after Summaery

-[ ] Unigram
-[ ] SentencePiece

## Resources

- PennrTreeBank - https://www.nltk.org/_modules/nltk/tokenize/treebank.html#TreebankWordTokenizer