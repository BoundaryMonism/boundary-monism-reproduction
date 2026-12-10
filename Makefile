PY ?= python

.PHONY: check check-quick test test-full fetch figures

check:
	$(PY) -m bmcrit.check

check-quick:
	$(PY) -m bmcrit.check --quick

test:
	$(PY) -m pytest -q tests

test-full:
	BMCRIT_FULL=1 $(PY) -m pytest -q tests

fetch:
	$(PY) -m bmcrit.herce.fetch

figures:
	$(PY) -m bmcrit.figures criterion
	$(PY) -m bmcrit.figures self_record
