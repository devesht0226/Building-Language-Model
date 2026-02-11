# Week 43

### Project Goals (for now)

-[ ] Local (dev) setup
-[ ] Deploy server and website on kubernetes
-[ ] Train models with 10+ GB
-[ ] Performance benchmarking and visualization
-[ ] Test coverage and analytics
    - https://github.com/pytest-dev/pytest-cov
    - https://github.com/nedbat/coveragepy
-[ ] Reduce model load time
-[ ] Implement transformers

### NOTES

- CephFS HowTo: https://kb.webis.de/services/ceph/cephfs-usage.html
- VPN How To: https://kb.webis.de/services/openvpn/index.html
- Authentication Server for VPN: https://auth.webis.de/
- Project storage: `<ceph-mount>/storage/data-in-progress/data-teaching/projects/project-lm-ss25`
- Poetry: https://python-poetry.org/docs/
- Discord Invite: https://discord.gg/RmWYHZXD
- Copy file from ceph to local pc:

    ```
    scp -r <university-username>@ssh.webis.de:/mnt/ceph/storage/data-in-progress/data-teaching/projects/project-lm-ss25/datasets/dev /local/path/    
    ```

- https://en.wikipedia.org/wiki/Component_diagram

### TODOs

-[x] Setup Git and clone the repository
-[x] poetry and run the software
-[x] VPN and SSH
-[x] Connect to Lab PC
-[x] Discord

# Week 44

### NOTES

Absences: Ali Hyder

### TODOs 
- [x] Run the server, do requests via command line
- [ ] Presentation datasets and preprocessing: Overview over the implementation, status of the tests
- [ ] Presentation data loading and model training: Overview over the implementation, status of the tests
- [x] Presentation tokenizers: Overview over the implementation, status of the tests
- [x] Presentation API and generation (excluding decoding): Overview over the implementation, status of the tests
- [ ] Presentation decoding: Overview over the implementation, status of the tests


# Week 45

### NOTES


### TODOs 
- [ ] Run the training script, train a tokenizer and a model
- [x] Presentation datasets and preprocessing: Overview over the implementation, status of the tests
- [x] Presentation data loading and model training: Overview over the implementation, status of the tests
- [x] Presentation decoding: Overview over the implementation, status of the tests


# Week 46

### NOTES


### TODOs 
- [x] Run the training script, train a tokenizer and a model
- [ ] Setup: minimal examples
- [ ] Performance Profiling
- [ ] Datasets: Store preprocessed datasets
- [ ] Datasets: Only use Streaming Dataset
- [ ] Datasets: Load large datasets in chunks
- [ ] Tokenizers: Implement WordPiece


# Week 47

### NOTES

Absent: Ali Hyder (not excused)

### TODOs 
- [x] Setup: minimal examples -> extract, make pull request
- [x] Performance Profiling -> make sure implementation works
- [x] Datasets: Store preprocessed datasets -> just store preprocessed versions, add to dataset child class
- [ ] Datasets: Only use Streaming Dataset (make the dataset child classes into torch.Datasets)
- [ ] Datasets: Load large datasets in chunks
- [ ] Tokenizers: Implement WordPiece


# Week 48

### NOTES

Absent: Satya, Ramprabhu

### TODOs 
- [ ] Performance Profiling -> implement the make profiling script, implement cli generation, test which output format is useful, try bigger dataset, try bytepair and model training
- [ ] Datasets: Store preprocessed datasets, preprocessing specific to dataset, save as chunks (i.e. paragraphs with minimal length)
- [ ] Datasets: Only use Streaming Dataset (make the dataset child classes into torch.Datasets)
- [ ] Datasets: Load large datasets in chunks
- [ ] Tokenizers: Implement WordPiece


# Week 49

### NOTES

### TODOs 
- [x] Performance Profiling -> implement the make profiling script, implement cli generation, test which output format is useful, try bigger dataset, try bytepair and model training
- [x] Datasets: Store preprocessed datasets, preprocessing specific to dataset, save as chunks (i.e. paragraphs with minimal length)
- [x] Datasets: Only use Streaming Dataset (make the dataset child classes into torch.Datasets)
- [x] Datasets: Load large datasets in chunks
- [x] Tokenizers: Implement WordPiece


# Week 50

### NOTES

Absent: Ali

### TODOs 
- [x] Performance Profiling: investigate memory issues. Maybe a different profiler is a good idea for CPU only tasks?
- [x] Datasets: Store preprocessed datasets: paragraph length, one paragraph per line 
- [x] Datasets: Streaming Dataset: truncation and padding as parameters. If truncation is set, crop the prefix (input_sequence) to the provided length
- [ ] Datasets: Load large datasets in chunks
- [ ] Tokenizers: Implement WordPiece -> merge rules, check frequency of tokens in the vocabulary

# Week 51


### NOTES

### TODOs 
- [ ] Performance Profiling: compare profiles. Find the memory lead with the mmap implementation.
- [ ] Datasets: Store preprocessed datasets: paragraph length requirements. Preprocess wikipedia. 
- [ ] Tokenizers: Implement WordPiece -> merge rules, check frequency of tokens in the vocabulary
- [ ] Datasets: Streaming Dataset: the streaming dataset should yield the training pairs (prefix, target) instead of a text segment.


# Week 2

### NOTES

Absent: Ramprabhu Ravichandran

### TODOs 
- [ ] Performance Profiling: Find the memory leak with the mmap implementation in isolation, investigate hash function collisions.
- [ ] Datasets: Store preprocessed datasets: Preprocess wikipedia and gutenberg. Fix sentence boundary splitting 
- [ ] Tokenizers: Implement WordPiece -> merge rules, check frequency of tokens in the vocabulary
- [ ] Datasets: Streaming Dataset: the streaming dataset should yield the training pairs (prefix, target) instead of a text segment.


# Week 3

### NOTES

Absent: Ali
- https://aclanthology.org/P18-1007.pdf

### TODOs 
- [x] Performance Profiling: Find the memory leak with the mmap implementation in isolation, investigate hash function collisions.
- [x] Datasets: Download FineWiki from Huggingface. How to generate newlines? Guttenberg preprocessing. Consider scraping a more recent copy, see https://www.gutenberg.org/policy/robot_access.html https://www.scrapy.org/
- [ ] Tokenizers: Tests, Training on large dataset, unigram
- [ ] Datasets: Streaming Dataset: the streaming dataset should yield the training pairs (prefix, target) instead of a text segment.


# Week 4

### NOTES
Possible alternatives for current mmap implementation. 
- https://redis.io/docs/latest/develop/clients/redis-py/connect/
- https://arrow.apache.org/docs/python/index.html
- https://github.com/allenai/oocmap
- Google for alternatives

### TODOs 
- [x] NgramLM using Storage. Should work like a python dictionary.
- [x] Tokenizers: Tests, Training on large dataset, unigram
- [ ] Datasets: Guttenberg and Finewiki preprocessing. Try to train some models on the preprocessed data. 
- [ ] Datasets: Test cases, look into RNN implementation


# Week 5

Absent: Ali, Devesh

### NOTES

### TODOs 
- [x] NgramLM using Storage. Test Cases.
- [x] Tokenizers: Larger Datasets. Tests
- [ ] Datasets: Copy Gutenberg and finewiki raw files to ceph project repository. Prepare to show the differences between preprocessed and raw text. Try to train some models on the preprocessed data. 
- [ ] Datasets: Test cases, look into RNN implementation


# Week 6

### NOTES
Absent: Ali, Satya, Devesh 

### TODOs 
- [ ] NgramLM using Storage -> Train model with a large dataset (20GB +)
- [ ] Datasets Test cases -> Remove redundancy, more minimal tests. Think of a more realistic test dataset: different n-gram counts from 1. EOS and BOS special tokens. 
- [ ] Adapt Ngram tests to the FFNN
- [ ] Revise StreamingDataset implementation


# Week 7

### NOTES

### TODOs 
- [ ] Finalize and merge all of the individual codes to main. 
- [x] NgramLM using Storage -> Train model with a large dataset (20GB +)
- [ ] Datasets Test cases -> Remove redundancy, more minimal tests. Think of a more realistic test dataset: different n-gram counts from 1. EOS and BOS special tokens. 
- [ ] Adapt Ngram tests to the FFNN
- [ ] Revise StreamingDataset implementation