PY ?= python

.PHONY: check test test-full fetch

check:
	$(PY) -m bmcrit.check

test:
	$(PY) -m pytest -q tests

test-full:
	BMCRIT_FULL=1 $(PY) -m pytest -q tests

fetch:
	$(PY) -m bmcrit.herce.fetch
