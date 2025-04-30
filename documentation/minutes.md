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
- define pipeline and common interface for decoder + lm output
- decoder: combine scoring and sampling
- train dev whitespace tokenizers with different voc sizes and load them
- whitespace tokenizer training tests
- rule-based tokenizer
- Make ngram model configurable (same as tokenizer)
- generalize bi to n gram with parameters