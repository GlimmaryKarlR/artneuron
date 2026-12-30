PYTHON ?= python3
PIP ?= $(PYTHON) -m pip
BACKEND ?= hash

.PHONY: help install install-dev demo validate viz faces test docker-clean

help:
	@echo "ArtNueron quick commands (BACKEND=hash|gpt2, default hash):"
	@echo "  make install       pip install -e ."
	@echo "  make install-dev   pip install -e '.[dev]'"
	@echo "  make demo          offline smoke test (synthetic frames)"
	@echo "  make validate      geometry, retraction, and address-sweep checks"
	@echo "  make viz           render dual torus GIF (dual_tori_motion.gif)"
	@echo "  make faces         render 3D CSV face-tori GIF (face_tori_alignment.gif)"
	@echo "  make test          install check + demo + geometry validation"

install:
	$(PIP) install -e .

install-dev:
	$(PIP) install -e ".[dev]"

demo:
	$(PYTHON) artneuron_robot.py demo --backend $(BACKEND) --steps 20

validate:
	$(PYTHON) validate_geometry.py

viz:
	$(PYTHON) -c "import tmem_dual as td; b=td.build_demo_brain(embedding_backend='$(BACKEND)'); td.animate_dual_tori(b, frames=48, save_gif='dual_tori_motion.gif', show_window=False)"

faces:
	$(PYTHON) artneuron_robot.py viz-faces --a-act 25.01 --backend $(BACKEND) --out face_tori_alignment.gif

test: validate demo
