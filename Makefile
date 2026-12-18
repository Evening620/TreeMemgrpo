.PHONY: setup prepare train test figures static
setup:
	bash scripts/setup_server.sh
prepare:
	bash scripts/prepare_data.sh
train:
	bash scripts/train.sh math
test:
	python -m pytest -q
figures:
	bash scripts/generate_paper_results.sh
static:
	python -m compileall -q treemem experiments tests
	for file in scripts/*.sh; do bash -n "$$file" || exit 1; done
