TEX = monograph.tex
PDF = monograph.pdf

all: $(PDF)

$(PDF): $(TEX)
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX)
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX)

clean:
	rm -f *.aux *.log *.toc *.out

distclean: clean
	rm -f $(PDF)
