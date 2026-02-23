.PHONY: help build publish run clean help profile-server profile-tokenizer profile-model-training profile-generate

VERSION=0.0.1
OUTPUT=output
PYTHON_MODULE=lm_system
TRAIN_SCRIPT=src/lm_system/train.py
BASE_PATH=..
# BASE_PATH_ABS should point to lm_system directory (parent of profiling/)
# Calculate it relative to the Makefile location
MAKEFILE_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
BASE_PATH_ABS := $(abspath $(MAKEFILE_DIR)/$(BASE_PATH))

# Profiler selection: scalene, pyinstrument, or combined (default: scalene)
PROFILER ?= scalene

# Storage backend for ngram model training profiling (lmdb or mmap)
STORAGE_TYPE ?= lmdb

# Scalene options (can be overridden via environment or settings.yaml)
SCALENE_OPTS=--cpu --gpu --memory --reduced-profile --cpu-percent-threshold 0.1 --malloc-threshold 10

# PyInstrument options (can be overridden via environment)
PYINSTRUMENT_RENDERER=html


$(OUTPUT):
	mkdir -p $(OUTPUT)

# Helper function to validate PROFILER parameter
define validate_profiler
	@if [ "$(PROFILER)" != "scalene" ] && [ "$(PROFILER)" != "pyinstrument" ] && [ "$(PROFILER)" != "combined" ]; then \
		echo "Error: PROFILER must be one of: scalene, pyinstrument, combined"; \
		echo "Current value: $(PROFILER)"; \
		exit 1; \
	fi
endef

# Helper function to get component name from MODEL_TYPE
define get_component_name
	$(if $(filter $(MODEL_TYPE),ngram ffnn rnn),$(shell echo $(MODEL_TYPE) | tr '[:lower:]' '[:upper:]'),$(COMPONENT))
endef


help:
	@echo "Available profiling targets:"
	@echo "  make profile-server              - Profile FastAPI server"
	@echo "  make profile-tokenizer           - Profile tokenizer training"
	@echo "  make profile-model-training      - Profile model training (ngram, ffnn, rnn)"
	@echo "  make profile-generate            - Profile text generation"
	@echo ""
	@echo "Profiler Selection (PROFILER parameter):"
	@echo "  PROFILER=scalene       - Use Scalene profiler (default)"
	@echo "  PROFILER=pyinstrument  - Use PyInstrument profiler"
	@echo "  PROFILER=combined      - Use both profilers (generates 2 separate reports)"
	@echo ""
	@echo "Examples:"
	@echo "  make profile-server"
	@echo "  make profile-server PROFILER=pyinstrument"
	@echo "  make profile-server PROFILER=combined"
	@echo "  make profile-tokenizer DATASET=loremipsum NAME=whitespace"
	@echo "  make profile-tokenizer DATASET=loremipsum NAME=whitespace PROFILER=pyinstrument"
	@echo "  make profile-tokenizer DATASET=loremipsum NAME=whitespace PROFILER=combined"
	@echo "  make profile-model-training MODEL_TYPE=ngram DATASET=loremipsum TOKENIZER=whitespace-loremipsum-439 N=2"
	@echo "  make profile-model-training MODEL_TYPE=ffnn DATASET=loremipsum TOKENIZER=whitespace-loremipsum-439 CONTEXT_SIZE=3 PROFILER=combined"
	@echo "  make profile-generate MODEL_NAME=ngram-2 PROMPT=\"Hello world\" PROFILER=combined"
	@echo ""
	@echo "Reports are saved to: $(OUTPUT)/"
	@echo "Naming convention: {ProfilerName}_{Component}_{timestamp}.html"

# Profiling the FastAPI server
# Note: For PROFILER=combined, server profiling runs Scalene only (servers run continuously).
# Run PyInstrument separately if needed: make profile-server PROFILER=pyinstrument
profile-server: $(OUTPUT)
	$(validate_profiler)
	@TIMESTAMP=$$(date +"%Y%m%d%H%M%S"); \
	COMPONENT="Server"; \
	if [ "$(PROFILER)" = "scalene" ] || [ "$(PROFILER)" = "combined" ]; then \
		if [ "$(PROFILER)" = "combined" ]; then \
			echo "[Profiling] Note: For server profiling with combined profilers, Scalene will run first."; \
			echo "[Profiling] After stopping Scalene (Ctrl+C), run PyInstrument separately:"; \
			echo "[Profiling]   make profile-server PROFILER=pyinstrument"; \
			echo ""; \
		fi; \
		echo "[Profiling] Starting FastAPI server with Scalene..."; \
		echo "[Profiling] Report will be saved to: profiling/$(OUTPUT)/Scalene_$${COMPONENT}_$${TIMESTAMP}.html"; \
		echo "[Profiling] Press Ctrl+C to stop the server and generate the report."; \
		cd $(BASE_PATH_ABS) && poetry run scalene $(SCALENE_OPTS) \
		--html \
			--outfile profiling/$(OUTPUT)/Scalene_$${COMPONENT}_$${TIMESTAMP}.html \
		--profile-exclude generated \
		--profile-exclude datasets \
		--profile-exclude resources \
		--profile-exclude logs \
			-m uvicorn $(PYTHON_MODULE).main:app --host 0.0.0.0 --port 8080; \
	elif [ "$(PROFILER)" = "pyinstrument" ]; then \
		echo "[Profiling] Starting FastAPI server with PyInstrument..."; \
		echo "[Profiling] Report will be saved to: profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html"; \
		echo "[Profiling] Press Ctrl+C to stop the server and generate the report."; \
		cd $(BASE_PATH_ABS) && poetry run python -m pyinstrument \
			--renderer $(PYINSTRUMENT_RENDERER) \
			--outfile profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html \
			-m uvicorn $(PYTHON_MODULE).main:app --host 0.0.0.0 --port 8080; \
	fi

# Profiling tokenizer training
# Usage: make profile-tokenizer DATASET=loremipsum NAME=whitespace
profile-tokenizer: $(OUTPUT)
	$(validate_profiler)
	@if [ -z "$(DATASET)" ] || [ -z "$(NAME)" ]; then \
		echo "Error: DATASET and NAME are required"; \
		echo "Usage: make profile-tokenizer DATASET=loremipsum NAME=whitespace [PROFILER=scalene|pyinstrument|combined]"; \
		exit 1; \
	fi
	@TIMESTAMP=$$(date +"%Y%m%d%H%M%S"); \
	COMPONENT="Tokenizer"; \
	if [ "$(PROFILER)" = "scalene" ] || [ "$(PROFILER)" = "combined" ]; then \
		echo "[Profiling] Profiling tokenizer training with Scalene..."; \
		cd $(BASE_PATH_ABS) && poetry run scalene $(SCALENE_OPTS) \
			--html \
			--outfile profiling/$(OUTPUT)/Scalene_$${COMPONENT}_$${TIMESTAMP}.html \
			--profile-exclude generated \
			--profile-exclude datasets \
			--profile-exclude resources \
			--profile-exclude logs \
			$(TRAIN_SCRIPT) tokenizers train --dataset $(DATASET) $(NAME); \
		if [ "$(PROFILER)" = "combined" ]; then \
			echo "[Profiling] Profiling tokenizer training with PyInstrument..."; \
			cd $(BASE_PATH_ABS) && poetry run python -m pyinstrument \
				--renderer $(PYINSTRUMENT_RENDERER) \
				--outfile profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html \
				$(TRAIN_SCRIPT) tokenizers train --dataset $(DATASET) $(NAME); \
			echo "[Profiling] Combined profiling completed. Reports:"; \
			echo "  Scalene: profiling/$(OUTPUT)/Scalene_$${COMPONENT}_$${TIMESTAMP}.html"; \
			echo "  PyInstrument: profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html"; \
		fi; \
	elif [ "$(PROFILER)" = "pyinstrument" ]; then \
		echo "[Profiling] Profiling tokenizer training with PyInstrument..."; \
		echo "[Profiling] Report will be saved to: profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html"; \
		cd $(BASE_PATH_ABS) && poetry run python -m pyinstrument \
			--renderer $(PYINSTRUMENT_RENDERER) \
			--outfile profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html \
			$(TRAIN_SCRIPT) tokenizers train --dataset $(DATASET) $(NAME); \
	fi

# Unified model training profiling
# Usage examples:
#   make profile-model-training MODEL_TYPE=ngram DATASET=loremipsum TOKENIZER=whitespace-loremipsum-439 N=2
#   make profile-model-training MODEL_TYPE=ffnn DATASET=loremipsum TOKENIZER=whitespace-loremipsum-439 CONTEXT_SIZE=3
#   make profile-model-training MODEL_TYPE=rnn DATASET=loremipsum TOKENIZER=whitespace-loremipsum-439
profile-model-training: $(OUTPUT)
	$(validate_profiler)
	@if [ -z "$(MODEL_TYPE)" ]; then \
		echo "Error: MODEL_TYPE is required (ngram, ffnn, or rnn)"; \
		echo "Usage examples:"; \
		echo "  make profile-model-training MODEL_TYPE=ngram DATASET=loremipsum TOKENIZER=whitespace-loremipsum-439 N=2"; \
		echo "  make profile-model-training MODEL_TYPE=ffnn DATASET=loremipsum TOKENIZER=whitespace-loremipsum-439 CONTEXT_SIZE=3"; \
		echo "  make profile-model-training MODEL_TYPE=rnn DATASET=loremipsum TOKENIZER=whitespace-loremipsum-439"; \
		exit 1; \
	fi; \
	TIMESTAMP=$$(date +"%Y%m%d%H%M%S"); \
	COMPONENT=""; \
	if [ "$(MODEL_TYPE)" = "ngram" ]; then \
		if [ -z "$(DATASET)" ] || [ -z "$(TOKENIZER)" ] || [ -z "$(N)" ]; then \
			echo "Error: For ngram, DATASET, TOKENIZER, and N are required"; \
			echo "Example: make profile-model-training MODEL_TYPE=ngram DATASET=loremipsum TOKENIZER=whitespace-loremipsum-439 N=2"; \
			exit 1; \
		fi; \
		COMPONENT="Ngram"; \
		if [ "$(PROFILER)" = "scalene" ] || [ "$(PROFILER)" = "combined" ]; then \
			echo "[Profiling] Profiling ngram model training with Scalene..."; \
			cd $(BASE_PATH_ABS) && poetry run scalene $(SCALENE_OPTS) \
			--html \
				--outfile profiling/$(OUTPUT)/Scalene_$${COMPONENT}_$${TIMESTAMP}.html \
			--profile-exclude generated \
			--profile-exclude datasets \
			--profile-exclude resources \
			--profile-exclude logs \
			$(TRAIN_SCRIPT) models ngram \
			--dataset $(DATASET) \
			--tokenizer $(TOKENIZER) \
			--n $(N) \
			--storage-type $(STORAGE_TYPE); \
			if [ "$(PROFILER)" = "combined" ]; then \
				echo "[Profiling] Profiling ngram model training with PyInstrument..."; \
				cd $(BASE_PATH_ABS) && poetry run python -m pyinstrument \
					--renderer $(PYINSTRUMENT_RENDERER) \
					--outfile profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html \
					$(TRAIN_SCRIPT) models ngram \
					--dataset $(DATASET) \
					--tokenizer $(TOKENIZER) \
					--n $(N) \
					--storage-type $(STORAGE_TYPE); \
				echo "[Profiling] Combined profiling completed. Reports:"; \
				echo "  Scalene: profiling/$(OUTPUT)/Scalene_$${COMPONENT}_$${TIMESTAMP}.html"; \
				echo "  PyInstrument: profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html"; \
			fi; \
		elif [ "$(PROFILER)" = "pyinstrument" ]; then \
			echo "[Profiling] Profiling ngram model training with PyInstrument..."; \
			cd $(BASE_PATH_ABS) && poetry run python -m pyinstrument \
				--renderer $(PYINSTRUMENT_RENDERER) \
				--outfile profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html \
				$(TRAIN_SCRIPT) models ngram \
				--dataset $(DATASET) \
				--tokenizer $(TOKENIZER) \
				--n $(N) \
				--storage-type $(STORAGE_TYPE); \
		fi \
	elif [ "$(MODEL_TYPE)" = "ffnn" ]; then \
		if [ -z "$(DATASET)" ] || [ -z "$(TOKENIZER)" ] || [ -z "$(CONTEXT_SIZE)" ]; then \
			echo "Error: For ffnn, DATASET, TOKENIZER, and CONTEXT_SIZE are required"; \
			echo "Usage: make profile-model-training MODEL_TYPE=ffnn DATASET=loremipsum TOKENIZER=whitespace-loremipsum-439 CONTEXT_SIZE=3"; \
			exit 1; \
		fi; \
		COMPONENT="FFNN"; \
		if [ "$(PROFILER)" = "scalene" ] || [ "$(PROFILER)" = "combined" ]; then \
			echo "[Profiling] Profiling FFNN model training with Scalene..."; \
			cd $(BASE_PATH_ABS) && poetry run scalene $(SCALENE_OPTS) \
			--html \
				--outfile profiling/$(OUTPUT)/Scalene_$${COMPONENT}_$${TIMESTAMP}.html \
			--profile-exclude generated \
			--profile-exclude datasets \
			--profile-exclude resources \
			--profile-exclude logs \
			$(TRAIN_SCRIPT) models ffnn \
			--dataset $(DATASET) \
			--tokenizer $(TOKENIZER) \
			--context-size $(CONTEXT_SIZE) \
			--activation tanh \
			--checkpoint-interval 1; \
			if [ "$(PROFILER)" = "combined" ]; then \
				echo "[Profiling] Profiling FFNN model training with PyInstrument..."; \
				cd $(BASE_PATH_ABS) && poetry run python -m pyinstrument \
					--renderer $(PYINSTRUMENT_RENDERER) \
					--outfile profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html \
					$(TRAIN_SCRIPT) models ffnn \
					--dataset $(DATASET) \
					--tokenizer $(TOKENIZER) \
					--context-size $(CONTEXT_SIZE) \
					--activation tanh \
					--checkpoint-interval 1; \
				echo "[Profiling] Combined profiling completed. Reports:"; \
				echo "  Scalene: profiling/$(OUTPUT)/Scalene_$${COMPONENT}_$${TIMESTAMP}.html"; \
				echo "  PyInstrument: profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html"; \
			fi; \
		elif [ "$(PROFILER)" = "pyinstrument" ]; then \
			echo "[Profiling] Profiling FFNN model training with PyInstrument..."; \
			cd $(BASE_PATH_ABS) && poetry run python -m pyinstrument \
				--renderer $(PYINSTRUMENT_RENDERER) \
				--outfile profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html \
				$(TRAIN_SCRIPT) models ffnn \
				--dataset $(DATASET) \
				--tokenizer $(TOKENIZER) \
				--context-size $(CONTEXT_SIZE) \
				--activation tanh \
				--checkpoint-interval 1; \
		fi \
	elif [ "$(MODEL_TYPE)" = "rnn" ]; then \
		if [ -z "$(DATASET)" ] || [ -z "$(TOKENIZER)" ]; then \
			echo "Error: For rnn, DATASET and TOKENIZER are required"; \
			echo "Usage: make profile-model-training MODEL_TYPE=rnn DATASET=loremipsum TOKENIZER=whitespace-loremipsum-439"; \
			exit 1; \
		fi; \
		COMPONENT="RNN"; \
		if [ "$(PROFILER)" = "scalene" ] || [ "$(PROFILER)" = "combined" ]; then \
			echo "[Profiling] Profiling RNN model training with Scalene..."; \
			cd $(BASE_PATH_ABS) && poetry run scalene $(SCALENE_OPTS) \
			--html \
				--outfile profiling/$(OUTPUT)/Scalene_$${COMPONENT}_$${TIMESTAMP}.html \
			--profile-exclude generated \
			--profile-exclude datasets \
			--profile-exclude resources \
			--profile-exclude logs \
			$(TRAIN_SCRIPT) models rnn \
			--dataset $(DATASET) \
			--tokenizer $(TOKENIZER) \
			--hidden-dim 256 \
			--rnn-type gru \
			--num-layers 1 \
			--seq-length 20 \
			--epochs 5 \
			--checkpoint-interval 1; \
			if [ "$(PROFILER)" = "combined" ]; then \
				echo "[Profiling] Profiling RNN model training with PyInstrument..."; \
				cd $(BASE_PATH_ABS) && poetry run python -m pyinstrument \
					--renderer $(PYINSTRUMENT_RENDERER) \
					--outfile profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html \
					$(TRAIN_SCRIPT) models rnn \
					--dataset $(DATASET) \
					--tokenizer $(TOKENIZER) \
					--hidden-dim 256 \
					--rnn-type gru \
					--num-layers 1 \
					--seq-length 20 \
					--epochs 5 \
					--checkpoint-interval 1; \
				echo "[Profiling] Combined profiling completed. Reports:"; \
				echo "  Scalene: profiling/$(OUTPUT)/Scalene_$${COMPONENT}_$${TIMESTAMP}.html"; \
				echo "  PyInstrument: profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html"; \
			fi; \
		elif [ "$(PROFILER)" = "pyinstrument" ]; then \
			echo "[Profiling] Profiling RNN model training with PyInstrument..."; \
			cd $(BASE_PATH_ABS) && poetry run python -m pyinstrument \
				--renderer $(PYINSTRUMENT_RENDERER) \
				--outfile profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html \
				$(TRAIN_SCRIPT) models rnn \
				--dataset $(DATASET) \
				--tokenizer $(TOKENIZER) \
				--hidden-dim 256 \
				--rnn-type gru \
				--num-layers 1 \
				--seq-length 20 \
					--epochs 5 \
					--checkpoint-interval 1; \
		fi \
	else \
		echo "Error: Invalid MODEL_TYPE. Must be one of: ngram, ffnn, rnn"; \
		exit 1; \
	fi

# Profile text generation
# Usage: make profile-generate MODEL_NAME=ngram-2 PROMPT="Hello world"
profile-generate: $(OUTPUT)
	$(validate_profiler)
	@if [ -z "$(MODEL_NAME)" ] || [ -z "$(PROMPT)" ]; then \
		echo "Error: MODEL_NAME and PROMPT are required"; \
		echo "Usage: make profile-generate MODEL_NAME=ngram-2 PROMPT=\"Hello world\" [PROFILER=scalene|pyinstrument|combined]"; \
		exit 1; \
	fi
	@TIMESTAMP=$$(date +"%Y%m%d%H%M%S"); \
	COMPONENT="Generate"; \
	if [ "$(PROFILER)" = "scalene" ] || [ "$(PROFILER)" = "combined" ]; then \
		echo "[Profiling] Profiling text generation with Scalene..."; \
		cd $(BASE_PATH_ABS) && poetry run scalene $(SCALENE_OPTS) \
		--html \
			--outfile profiling/$(OUTPUT)/Scalene_$${COMPONENT}_$${TIMESTAMP}.html \
		--profile-exclude generated \
		--profile-exclude datasets \
		--profile-exclude resources \
		--profile-exclude logs \
		$(TRAIN_SCRIPT) profile $(MODEL_NAME) "$(PROMPT)" \
		--max-length 20 \
			--strategy greedy; \
		if [ "$(PROFILER)" = "combined" ]; then \
			echo "[Profiling] Profiling text generation with PyInstrument..."; \
			cd $(BASE_PATH_ABS) && poetry run python -m pyinstrument \
				--renderer $(PYINSTRUMENT_RENDERER) \
				--outfile profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html \
				$(TRAIN_SCRIPT) profile $(MODEL_NAME) "$(PROMPT)" \
				--max-length 20 \
				--strategy greedy; \
			echo "[Profiling] Combined profiling completed. Reports:"; \
			echo "  Scalene: profiling/$(OUTPUT)/Scalene_$${COMPONENT}_$${TIMESTAMP}.html"; \
			echo "  PyInstrument: profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html"; \
		fi; \
	elif [ "$(PROFILER)" = "pyinstrument" ]; then \
		echo "[Profiling] Profiling text generation with PyInstrument..."; \
		cd $(BASE_PATH_ABS) && poetry run python -m pyinstrument \
			--renderer $(PYINSTRUMENT_RENDERER) \
			--outfile profiling/$(OUTPUT)/PyInstrument_$${COMPONENT}_$${TIMESTAMP}.html \
			$(TRAIN_SCRIPT) profile $(MODEL_NAME) "$(PROMPT)" \
			--max-length 20 \
			--strategy greedy; \
	fi
