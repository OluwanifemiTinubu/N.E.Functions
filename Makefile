PYTHON ?= python3

TEX = monograph.tex
PDF = monograph.pdf

all: $(PDF)

$(PDF): $(TEX)
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX)
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX)

# The three gates CI enforces, in one command.  Accuracy is deterministic and is what
# gets gated; the timings bench.py prints are for tracking only.
gates: validation accuracy packaging

validation:
	$(PYTHON) src/special_math/run_validation.py

accuracy:
	$(PYTHON) src/special_math/bench.py --check --quick

# Installs the distribution into a throwaway venv (which is also how this works on a
# PEP 668 machine) and imports every shipped module from outside the checkout.
# --system-site-packages and --no-deps keep this offline: only this distribution is
# installed into the venv, and numpy comes from the interpreter that made it.
packaging:
	rm -rf .gates
	$(PYTHON) -m venv --system-site-packages .gates/venv
	.gates/venv/bin/python -m pip install --quiet --no-deps --no-build-isolation .
	cd $(CURDIR)/.gates && $(CURDIR)/.gates/venv/bin/python $(CURDIR)/tools/import_all.py
	rm -rf .gates

clean:
	rm -f *.aux *.log *.toc *.out

distclean: clean
	rm -f $(PDF)

.PHONY: all gates validation accuracy packaging clean distclean
