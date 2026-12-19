.PHONY: setup prepare train test figures static
setup:
	bash scripts/setup_server.sh
prepare:
	bash scripts/prepare_data.sh $(DOMAINS)
train:
	bash scripts/train.sh math
test:
	bash -c 'source scripts/common.sh && python -m pytest -q'
figures:
	bash scripts/generate_paper_results.sh
static:
	python scripts/static_check.py
