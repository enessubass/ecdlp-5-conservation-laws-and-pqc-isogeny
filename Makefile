.PHONY: pdf clean

TECTONIC := $(shell if [ -x /opt/homebrew/bin/tectonic ]; then echo /opt/homebrew/bin/tectonic; else echo tectonic; fi)

pdf:
	cd paper && $(TECTONIC) paper.tex

clean:
	rm -f paper/*.aux paper/*.bbl paper/*.blg paper/*.log paper/*.out
