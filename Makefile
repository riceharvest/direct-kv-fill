PY ?= python3

.PHONY: numbers figures test paper all
all: numbers figures

# data_release/results_*.json -> data_release/verified_numbers.json (every number quoted in the paper)
numbers:
	$(PY) scripts/build_numbers.py

# data_release/ -> paper/figs/fig1..fig7 (pdf + png)
figures: numbers
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_fig5_inkling.py
	$(PY) scripts/make_fig6_aion.py
	$(PY) scripts/make_fig7_theory_adversarial.py

test:
	$(PY) tests/test_fit_and_run.py

paper:
	cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
