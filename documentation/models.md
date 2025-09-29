# Models

## Initial Research 

- https://webis.de/lecturenotes.html#part-language-models
- https://webis.de/lecturenotes.html#part-neural-networks
- https://webis.de/lecturenotes.html#part-deep-learning
- n-gram LMs
- FFNN
- RNN
- LSTM
- Transformer (small/large/decoder-only/encoder-decoder)

## Libraries



## TODO until Summaery

-[ ] ngram
-[ ] train configurations:
    - bigram (dev, hp, ...), trigram
-[ ] FFNN
-[ ] RNN/LSTM (small)
-[ ] LSTM (bigger?)


## TODO after Summaery

-[ ] gpt2?


## Model Training
1. Introduction & Objective

This document serves as a step-by-step guide to setting up and training language models using the infrastructure at Webis (e.g., CEPh, Docker, SLURM, Pyxis). It's meant to help new students or researchers understand how all components fit together and how to avoid common pitfalls during development and training.

Goal: Train a Neural Network based model using a custom dataset (e.g., Wikipedia or Harry Potter) inside a Docker container, orchestrated by SLURM jobs, using CEPh-mounted data.

2. How Everything Is Connected
Component	Role	Examples from this project
Docker	Portable environment containing all dependencies for training	asker88/rnn-lm-final:latest
Pyxis	SLURM plugin to run Docker containers in the cluster	Used in all srun commands
CEPh	Shared storage used for datasets, logs, and results	/mnt/ceph/storage/data-in-progress/...
SLURM	Job scheduler to run training or tokenizer scripts on GPUs	sbatch run_rnn_train.sh
Tokenizer	Prepares token IDs from raw text before model training	whitespace-wikipedia-50000

3. Docker: Why & What It Should Contain
Why Docker?

Ensures consistent environment across machines
Contains all dependencies (Python version, Torch, numpy, etc.)
Avoids local system issues

What the Docker Image Should Contain

Python 3.10

Required libraries:

pip install torch==2.1.2 click pyyaml numpy<2

Your full project code inside /mnt/project

Example Dockerfile (simplified)
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y python3.10 python3-pip &&     ln -sf /usr/bin/python3.10 /usr/bin/python &&     pip install --no-cache-dir torch==2.1.2 click pyyaml numpy<2

ENV PYTHONPATH=/mnt/project/lm_system/src

Note: ENV PYTHONPATH=/mnt/project/lm_system/src is critical. It allows Python to resolve project imports like:

from lm_system.models import RNN

without needing local installation or relative paths.
4. SLURM: Running the Training Job

You do not run Python directly. Instead, you prepare a .sh script and submit it using sbatch.

Example: SLURM Script for RNN
#!/bin/bash
#SBATCH --job-name=rnn-wikipedia-train
#SBATCH --output=logs/slurm-rnn-wiki-%j.log
#SBATCH --partition=gammaweb
#SBATCH --gres=gpu:3g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00

export PYTHONPATH=/mnt/project/lm_system/src

srun --container-image=asker88/rnn-lm-final:latest      --container-mounts=/mnt/ceph/storage/data-in-progress/data-teaching/projects/project-lm-ss25:/mnt/project      python /mnt/project/lm_system/src/lm_system/models/cli.py rnn train         --dataset wikipedia         --tokenizer whitespace-wikipedia-50000         --hidden-dim 128         --rnn-type gru         --num-layers 1         --seq-length 20         --epochs 3

Submit with:
sbatch run_rnn_train.sh


Training at Scale – Memory, GPU, and Stability
1. Start Small: Why You Should Always Begin With Tiny Data

Avoid frustration, waste, and crashes by first confirming your code works on a minimal dataset.

Why This Matters

You may discover import errors, missing files, broken SLURM directives, or config issues.

These bugs surface in the first few seconds, saving you hours of wasted GPU time.

What To Try:

Run training on a small dataset like:

--dataset harry-potter
--tokenizer whitespace-harry-potter-2000
--epochs 1

Check if:

Logs are generated
Model starts training
Loss decreases even slightly
Output directory is created
Real Example:

You once lost a long training run because the logging system crashed after many hours. A simple print() with malformed text caused the job to fail. This could’ve been avoided with a dry run using a small file.

 2. Large Dataset Streaming & Chunking: How 20GB+ Data is Handled

When working with huge datasets like Wikipedia (20GB+), loading the entire thing into RAM will cause the system to crash or get OOM killed.
Your Code Handles This Using:

Chunking logic: splits the dataset into chunks (e.g., 100 docs per batch)
Each chunk is tokenized and processed independently
Batches are streamed to the model one at a time

But It's Still Not Enough If:

You use an excessively large batch size
You keep too many tensors on GPU
You allow logging or debugging to store massive objects in memory

3. OOM Kills — What They Mean and What Causes Them

OOM = Out Of Memory. It can be caused by:
Cause	Explanation
Too large batch_size	Model tries to load too much data at once
seq_length too high	Every token sequence is longer, increases tensor size
Logging tensors	Printing large tensors inside the training loop
Dataset not chunked	Trying to load entire corpus at once
Bugs in loop	E.g., no detach() on tensor in loss function → memory leak

Symptoms:

Log ends with:
slurmstepd: error: Detected 1 oom_kill event

No model or config file saved
SLURM log shows no loss printed or loss is always 0.0

4. Choosing the Right GPU: Your Use Case
You’ve Tried:
GPU	VRAM	Description	Status
gpu:2g.10gb	~10GB	Quarter A100	Crashed
gpu:3g.20gb	~20GB	Half A100	Worked
gpu:ampere	40GB	Full A100	Worked,used for large datasets
gpu:hopper	95GB	Full H100	Not recommended for now

Best Option: gpu:3g.20gb

🛠 5. SLURM Tips for Memory Safety

Here are best practices to avoid OOMs and ensure stability:
Tip	Command / Strategy
Monitor GPU usage	watch -n 5 nvidia-smi (in another SSH tab)
Check job logs live	tail -f logs/slurm-<job_id>.log
Track job queue	squeue -u your_username
 Use checkpointing	Save model after every N epochs or steps
 Set realistic time	Don’t over-request (cluster may queue forever)
SLURM memory safety	--mem=64G, --gres=gpu:3g.20gb:1
 Log smarter	Only log every 100 or 500 steps, not every batch
Avoid print() in loops	Use logger.info() instead to prevent stdout flood
