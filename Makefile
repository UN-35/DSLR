PYTHON ?= .venv/bin/python
SYSTEM_PYTHON ?= python3

.PHONY: help install cli-check test check clean

help:
	@printf '%s\n' 'Available targets:'
	@printf '%s\n' '  install   Install declared Python dependencies'
	@printf '%s\n' '  cli-check Run --help for all mandatory root scripts'
	@printf '%s\n' '  test      Run unittest discovery'
	@printf '%s\n' '  check     Run cli-check and test'
	@printf '%s\n' '  clean     Remove generated Python cache files'

install:
	$(SYSTEM_PYTHON) -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

cli-check:
	$(PYTHON) describe.py --help
	$(PYTHON) histogram.py --help
	$(PYTHON) scatter_plot.py --help
	$(PYTHON) pair_plot.py --help
	$(PYTHON) logreg_train.py --help
	$(PYTHON) logreg_predict.py --help

test:
	$(PYTHON) -m unittest discover -s tests -v

check: cli-check test

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
