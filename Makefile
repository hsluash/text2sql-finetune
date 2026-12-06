CONFIG ?= configs/train.yaml

.PHONY: fewshot analysis significance rescore install install-dev lint format test baseline train finetuned report plot env modelcard

install:            ## Runtime + training dependencies (use on Colab / GPU machine)
	pip install -e ".[train]"

install-dev:        ## Lightweight dev setup: logic tests only, no GPU libraries
	pip install -e ".[dev]"

lint:
	ruff check src tests
	ruff format --check src tests

format:
	ruff format src tests

test:
	pytest -q

baseline:           ## Evaluate the untouched base model on the held-out test set
	python -m text2sql.evaluate --config $(CONFIG) --tag base

fewshot:            ## Stronger baseline: base model + K worked examples. Usage: make fewshot [K=3]
	python -m text2sql.evaluate --config $(CONFIG) --tag fewshot --few-shot $(or $(K),3)

train:              ## Fine-tune. Usage: make train HUB=user/repo [RESUME=1]
	python -m text2sql.train --config $(CONFIG) $(if $(HUB),--hub-model-id $(HUB),) $(if $(RESUME),--resume,)

finetuned:          ## Evaluate the fine-tuned adapter. Usage: make finetuned ADAPTER=user/repo
	python -m text2sql.evaluate --config $(CONFIG) --tag finetuned --adapter $(ADAPTER)

rescore:            ## Re-score saved predictions with the current scorer (no GPU)
	python -m text2sql.rescore

report:             ## Build results/RESULTS.md from the two metric files
	python -m text2sql.report

plot:               ## Loss curves + base-vs-finetuned chart (PNGs in results/)
	python -m text2sql.plot

analysis:           ## Schema-style breakdown + failure categories -> results/ERROR_ANALYSIS.md (no GPU)
	python -m text2sql.analysis

significance:       ## Paired significance test of the base -> fine-tuned gain (no GPU)
	python -m text2sql.significance

env:                ## Record library / GPU versions to results/environment.txt
	python -m text2sql.envinfo

modelcard:          ## Build results/MODEL_CARD.md. Usage: make modelcard HUB=user/repo [PUSH=1]
	python -m text2sql.modelcard --config $(CONFIG) --hub-id $(HUB) $(if $(PUSH),--push,)
