# Shortcuts for the commands described in README.md. Run `make` for a list.

SHELL := bash
.DEFAULT_GOAL := help
.DELETE_ON_ERROR:

# Settings, override on the command line: make run MODEL=110M PROMPT="Once upon a time"
# MODEL (15M, 42M or 110M) defaults to what the README uses for each target.
MODEL       ?=
TEMPERATURE ?= 0.8
TOP_P       ?= 0.9
STEPS       ?= 256
SEED        ?=
PROMPT      ?= In that little town
C_RUN       ?= ./run
LLAMA2_C    ?= ../llama2.c

RUN_MODEL   := $(or $(MODEL),15M)
REPRO_MODEL := $(or $(MODEL),42M)
BENCH_MODEL := $(or $(MODEL),110M)
FIXED_SEED  := $(or $(SEED),123)

MODELS    := 15M 42M 110M
MODEL_URL := https://huggingface.co/karpathy/tinyllamas/resolve/main

# GNU time gives the detailed report; otherwise use the bash keyword.
TIME := $(if $(wildcard /usr/bin/time),/usr/bin/time -v,time -p)

# Passed through the environment so that quotes in the prompt are safe.
export PROMPT

# $(call llama2,model,seed)
llama2 = cabal run -v1 -- llama2 --model-file data/stories$(1).bin \
	--temperature $(TEMPERATURE) --top-p $(TOP_P) --steps $(STEPS) $(if $(2),--seed $(2)) -- "$$PROMPT"

.PHONY: help
help: ## Show this help
	@awk -F ':.*## ' '/^[a-z0-9-]+:.*## / {printf "  %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo
	@echo '  Settings: MODEL=15M|42M|110M TEMPERATURE TOP_P STEPS SEED PROMPT C_RUN LLAMA2_C'
	@echo '  Example:  make run MODEL=110M PROMPT="Once upon a time"'

.PHONY: build
build: ## Build the Haskell executable
	cabal build

.PHONY: clean
clean: ## Remove build output (keeps downloaded models)
	cabal clean

.PHONY: model
model: data/stories$(RUN_MODEL).bin ## Download one model (default 15M)

.PHONY: models
models: $(MODELS:%=data/stories%.bin) ## Download all models (about 670 MB)

$(MODELS:%=data/stories%.bin): data/stories%.bin:
	wget -O $@.part $(MODEL_URL)/$(@F)
	mv $@.part $@

.PHONY: run
run: data/stories$(RUN_MODEL).bin ## Generate a story (default 15M)
	$(call llama2,$(RUN_MODEL),$(SEED))

.PHONY: reproduce
reproduce: data/stories$(REPRO_MODEL).bin ## Generate a story with a fixed seed (default 42M, seed 123)
	$(call llama2,$(REPRO_MODEL),$(FIXED_SEED))

.PHONY: bench
bench: bench-c bench-haskell ## Time the C version, then the Haskell one

.PHONY: compare
compare: build $(MODELS:%=data/stories%.bin) ## Compare with C builds, like for like (LLAMA2_C=/path/to/llama2.c clone)
	@test -f "$(LLAMA2_C)/run.c" || { echo "$(LLAMA2_C)/run.c not found: clone https://github.com/karpathy/llama2.c and set LLAMA2_C to its path" >&2; exit 1; }
	python3 bench/compare.py --llama2c "$(LLAMA2_C)" --haskell "$$(cabal list-bin llama2)" $(COMPARE_ARGS)

.PHONY: bench-haskell
bench-haskell: build data/stories$(BENCH_MODEL).bin ## Time the Haskell version (default 110M, seed 123)
	$(TIME) $(call llama2,$(BENCH_MODEL),$(FIXED_SEED))

.PHONY: bench-c
bench-c: data/stories$(BENCH_MODEL).bin ## Time the C version (default 110M, seed 123)
	@test -x "$(C_RUN)" || { echo "$(C_RUN) not found: build it from https://github.com/karpathy/llama2.c, or set C_RUN=/path/to/run" >&2; exit 1; }
	$(TIME) $(C_RUN) data/stories$(BENCH_MODEL).bin -z data/tokenizer.bin \
		-t $(TEMPERATURE) -p $(TOP_P) -n $(STEPS) -s $(FIXED_SEED) -i "$$PROMPT"
