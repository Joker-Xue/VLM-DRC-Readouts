PY ?= python3

.PHONY: reproduce data test numbers figures check clean

reproduce: test numbers figures check

data:
	@for f in experiments/results/corrected_debate_*/per_region.json.gz; do \
		gunzip -k -f "$$f"; \
	done

test:
	PYTHONPATH=. $(PY) -m pytest -q experiments/tests/test_audited_debate.py experiments/tests/test_audited_debate_cuda.py

numbers:
	PYTHONPATH=. $(PY) paper/todaes/make_numbers.py

figures:
	PYTHONPATH=. $(PY) paper/todaes/make_figures.py

check: numbers figures
	PYTHONPATH=. $(PY) paper/todaes/check_numbers.py --self-test
	$(PY) scripts/check_reproduction.py

clean:
	rm -rf paper/todaes/manuscript/numbers.tex paper/todaes/manuscript/figures experiments/results/corrected_debate_*/per_region.json
