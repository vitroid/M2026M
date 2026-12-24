# Keep the uv virtual environment outside Dropbox so each machine has its own environment.
export UV_PROJECT_ENVIRONMENT := $(HOME)/.local/share/venvs/M2026M
PYTHON ?= $(UV_PROJECT_ENVIRONMENT)/bin/python

.PHONY: sync check-env test test-claims bench-m1 bench-m2 bench-m3 bench-m4 audit-phase2b figs pdf pdf-en pdf-ja clean-tex

sync:
	uv sync

check-env:
	$(PYTHON) -c "import sys, numpy, scipy, matplotlib, yaml, vdwp, channel_f; print(sys.executable); print('numpy:', numpy.__version__, 'scipy:', scipy.__version__, 'vdwp.cage:', hasattr(vdwp, 'cage'))"

test:
	$(PYTHON) -m unittest discover -s tests -v

test-claims:
	PYTHONPATH=. $(PYTHON) -m unittest tests/test_claims.py tests/test_m3_phase_diagram.py -v

bench-m1:
	PYTHONPATH=. $(PYTHON) scripts/bench_1d_validation.py

bench-m2:
	PYTHONPATH=. $(PYTHON) scripts/bench_ice17_h2.py

bench-m3:
	PYTHONPATH=. $(PYTHON) scripts/generate_eos_table.py && PYTHONPATH=. $(PYTHON) scripts/compute_h2_275k_ladders.py && PYTHONPATH=. $(PYTHON) scripts/compute_px_275K.py

bench-m4:
	PYTHONPATH=. $(PYTHON) scripts/generate_eos_250_300K.py && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. $(PYTHON) scripts/compute_h2_250_300K.py && PYTHONPATH=. $(PYTHON) scripts/compute_ptx_250_300K.py

audit-phase2b:
	PYTHONPATH=. $(PYTHON) scripts/audit_phase2b.py

figs:
	PYTHONPATH=. $(PYTHON) scripts/compute_px_275K.py && PYTHONPATH=. $(PYTHON) scripts/compute_ptx_250_300K.py

pdf: pdf-en pdf-ja

pdf-en:
	cd manuscript && latexmk -pdf -bibtex -interaction=nonstopmode M2026M.tex

pdf-ja:
	cd manuscript && latexmk -lualatex -bibtex -interaction=nonstopmode M2026M-ja.tex

clean-tex:
	cd manuscript && latexmk -c M2026M.tex M2026M-ja.tex
