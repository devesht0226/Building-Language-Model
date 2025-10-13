# Week 15

### NOTES

- CephFS HowTo: https://kb.webis.de/services/ceph/cephfs-usage.html
- Project storage: `<ceph-mount>/storage/data-in-progress/data-teaching/projects/project-lm-ss25`

### TODOs

- Setup Lab PC for small model training (Matti)
- Initial Research (10 minute presentations). See `./documentation` for notes
    - Datasets and Preprocessing (Hevin Gül Diken)
    - Tokenization (Aditya)
    - Models (Muhammed Asker)
    - Refinements (Shubham )
    - Decoding (Apoorva)

# Week 16

### NOTES

Preprocessing libraries: 
- https://pypi.org/project/clean-text/
- https://pypi.org/project/Resiliparse/
- Libraries for specific datasets (wikipedia)?
- Preprocessed versions of datasets?

- Copy file from ceph to local pc:

    ```
    scp -r <university-username>@ssh.webis.de:/mnt/ceph/storage/data-in-progress/data-teaching/projects/project-lm-ss25/datasets/dev /local/path/    
    ```

### TODOs

- Dataset: Gutenberg ready to use for training + implement text loading interface
-[x] Implement whitespace tokenizer
- LM interface (train + forward)
-[x] Implement naive 2-gram lm
-[x] Decoder interface (what all decoders take and all LMs output) + tests. Keep in mind: combinations of decorder and multiple output options (Beam Search) 

# Week 17

### NOTES

libraries to look at for rule tokenization:
- nltk
- textblob

### TODOs

- Dataset: Gutenberg ready to use for training + implement text loading interface
-[x] define pipeline and common interface for decoder + lm output
-[x] decoder: combine scoring and sampling
-[x] train dev whitespace tokenizers with different voc sizes and load them
- whitespace tokenizer training tests
- rule-based tokenizer
- Make ngram model configurable (same as tokenizer)
-[x] generalize bi to n gram with parameters

# Week 18

### NOTES

- Do not commit data to git repositories ever
- Work with paths: https://docs.python.org/3/library/pathlib.html
- logging: https://docs.python.org/3/library/logging.html
- logging https://github.com/explosion/wasabi
- config saving: https://pyyaml.org/wiki/PyYAMLDocumentation
- Docstrings: https://sphinx-rtd-tutorial.readthedocs.io/en/latest/docstrings.html

libraries to look at for rule tokenization:
- nltk
- textblob


### TODOs

- Dataset: Gutenberg ready to use for training + implement text loading interface
-[x] use logging framework instead of print (to also write logs to file)
-[x] change all pathing to pathlib
-[x] tokenizer configuration and loading
-[x] whitespace tokenizer training tests
-[] rule-based tokenizer
-[x] decoding: implement, look at TODOs
-[] Make ngram model configurable (same as tokenizer)

# Week 19

- Skipped because Matti was not there.

# Week 20

- Asker, Hevin, and Shubham excused

### NOTES

### TODOs

- [ ] Dataset: Gutenberg ready to use for training + implement text loading interface (see week 16)
- rule-based tokenizer (see week 18)
- [x] fix pipeline: move stuff to classes that are responsible (see TODO, talk to each other!)
- [x] Make ngram model configurable (same as tokenizer)
- [x] Contrastive Search decoding

# Week 21

### NOTES

### TODOs

- Dataset: Gutenberg preprocessing/loading
-[x] Dataset: English Wikipedia (started)
- rule-based tokenizer: check what nltk/textblob/spacy english tokenizers do - create a list of rules/steps (for example: split before ', don't split after . if the there number before and after)
- BytePair: Read Paper/Slides, determine parameters (needed/optional)
-[] FF neural network language model
-[] RNN 

# Week 22

### NOTES

- Absent: Aditya (excused), Apoorva (excused)
- Slurm user guide: https://kb.webis.de/services/slurm/user-guide.html#slurm-user-guide
    - See the template for an sbatch script in this repo
- building the docker container -> see lm_system/README.md
- bash scripting:
    - https://www.w3schools.com/bash/bash_script.php
    - https://ysap.sh/episodes
    - https://style.ysap.sh/

### TODOs

- [] Dataset: Gutenberg preprocessing/loading
- [x] Dataset: English Wikipedia (continued)
- [x] rule-based tokenizer: check what nltk/textblob/spacy english tokenizers do - create a list of rules/steps (for example: split before ', don't split after . if the there number before and after) (see week 21)
- [x] BytePair: Read Paper/Slides, determine parameters (needed/optional) (see week 21)
- [x] FF neural network language model
- [] RNN - integrate + deploy on slurm

# Week 23

### NOTES

- Absent: Hevin (excused), Apoorva (excused)
- https://regex101.com/ - test regular expressions
- https://www.nltk.org/api/nltk.tokenize.html
- Rules to look out for:
    - personal data (email, phone) -> remove or replace with special token
    - emoticons:  :)  ~(o.o)~
    - unicode stuff, emojis - U+1F601 replace them [slightly-smiling-face]
        or leave them

### TODOs

- Dataset: Gutenberg preprocessing
-[x] Dataset: Scale English Wikipedia processing (continued) -> maybe remove "see also, references, citations, further reading, external links"
-[x] rule-based tokenizer: check what nltk/textblob/spacy english tokenizers do (continue, see week 21)
-[x] BytePair: finalize (see TODO), train some tokenizers to inspect the vocabulary aso. 
-[x] FF neural network language model - see TODOs. Include in generation pipeline and generate some text + train larger ones on slurm
-[x] RNN - integrate (see how ffnn does it) + deploy on slurm


# Week 24

- Skipped because Matti was not there


# Week 25

### NOTES

- Absent: Shubham (excused)
- https://docs.python.org/3/library/mmap.html


### TODOs

- Dataset: Gutenberg preprocessing
- Good-Turing: initial research (how it works, how to implement for n-gram LMs)
-[x] rule-based tokenizer: splitting punctuation
-[x] BytePair: fix errors, character or byte based BPE?
- FFNN, RNN - training on slurm
- ngram models - efficiency with large datasets? - what and how are the data saved. memory complexity while smoothing? keep large n-gram database in memory. What to do when we cant keep thin in main memory -> memorymap?


# Week 26

### NOTES

- Absent: Hevin (excused), Asker (excused)


### TODOs

- Dataset: Gutenberg preprocessing
- Good-Turing: initial research (how it works, how to implement for n-gram LMs)
- FFNN, RNN - training on slurm
- ngram models - train some models of different sizes, time and memory tests


# Week 27

### NOTES

- Absent: Apoova


### TODOs

-[x] prioritize demo for summaery
-[x] get website to run without help
-[x] make sure all stuff that can be selecte on the website runs w/o errors
-[ ] check generation speed - use numpy/torch when possible
-[ ] start and end tokens
-[x] train more configurations so we have variance to show


# Week 28

-[x] OLN


# Week 29 and 30 - Break for Exams


# Week 31

- Absent: Hevin

### TODOs
- check generation speed - use numpy/torch when possible. Check why it's slow (loading, generation loop, ...)
- start and end tokens
- Good-Turin smoothing
- n-gram smoothing/backoff as selectable parameter
- memory/n-gram storage speed test

# Week 32

- Absent: Hevin, Shubham, Asker
- no further contributions: Apoorva, Aditya

### TODOs 
- check generation speed - use numpy/torch when possible. Check why it's slow (loading, generation loop, ...)
- n-gram smoothing/backoff as selectable parameter
- memory-map storage backend
- memory/n-gram storage speed test
- Good-Turin smoothing
- do generation token-wise - change api to return tokens individually (or in small batch) to have the "model is typing" metaphor
- start and end tokens


# Week 33-35
- Absent: Matti


### TODOs 
-[x] check generation speed - use numpy/torch when possible. Check why it's slow (loading, generation loop, ...)
- n-gram smoothing/backoff as selectable parameter
-[x] memory-map storage backend
- memory/n-gram storage speed test
- Good-Turin smoothing
- do generation token-wise - change api to return tokens individually (or in small batch) to have the "model is typing" metaphor
- start and end tokens


# Week 36
- Absent: Asker, Hevin, Aditya?

### TODOs 
-[ ] check generation speed - use numpy/torch when possible. Check why it's slow (loading, generation loop, ...)
-[ ] n-gram smoothing/backoff as selectable parameter
-[ ] memory/n-gram storage speed test + unit tests
-[ ] Good-Turin smoothing
-[ ] do generation token-wise - change api to return tokens individually (or in small batch) to have the "model is typing" metaphor
-[ ] start and end tokens


# Week 37
- Absent: Aditya, Hevin

### TODOs 
-[x] check generation speed - use numpy/torch when possible. Check why it's slow (loading, generation loop, ...)
-n-gram smoothing/backoff as selectable parameter
-[x] memory/n-gram storage speed test + unit tests
-Good-Turin smoothing
-[ ] do generation token-wise - change api to return tokens individually (or in small batch) to have the "model is typing" metaphor
-[ ] start and end tokens


# Week 38
- Absent: Apoorva, Aditya, Hevin

### TODOs 
- memory/n-gram storage unit tests, check storage size, train 20GB model
-[ ] n-gram smoothing/backoff as selectable parameter
-[ ] Good-Turin smoothing
-[ ] do generation token-wise - change api to return tokens individually (or in small batch) to have the "model is typing" metaphor

# Week 39
- Absent: Apoorva, Aditya, Asker

### TODOs 
-[ ] memory/n-gram storage unit tests, check storage size, train 20GB model
-[ ] n-gram smoothing/backoff as selectable parameter
-[ ] Good-Turin smoothing
-[x] do generation token-wise - change api to return tokens individually (or in small batch) to have the "model is typing" metaphor


# Ideas for next project

-[ ] Performance benchmarking and visualization
-[ ] Reduce model load time?