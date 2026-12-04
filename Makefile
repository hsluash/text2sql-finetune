CONFIG ?= configs/train.yaml

.PHONY: install install-dev lint test baseline train finetuned report

install:            ## Runtime + training dependencies (use on Colab / GPU machine)
	pip install -e ".[train]"

install-dev:        ## Lightweight dev setup: logic tests only, no GPU libraries
	pip install -e ".[dev]"

lint:
	ruff check src tests

test:
	pytest -q

baseline:           ## Evaluate the untouched base model on the held-out test set
	python -m text2sql.evaluate --config $(CONFIG) --tag base

train:              ## Fine-tune (add RESUME=1 to continue from the Hub checkpoint)
	python -m text2sql.train --config $(CONFIG) $(if $(RESUME),--resume,)

finetuned:          ## Evaluate the fine-tuned adapter. Usage: make finetuned ADAPTER=user/repo
	python -m text2sql.evaluate --config $(CONFIG) --tag finetuned --adapter $(ADAPTER)

report:             ## Build results/RESULTS.md from the two metric files
	python -m text2sql.report
