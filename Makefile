# wasnn -- common tasks. Run `make help` for the list.
#
#   make build          compile every C++ target into ./build (cmake, Release)
#   make stage          copy the published networks/screenings from data/ into the workspaces under runs/
#   make smoke          evaluate one shipped network per task with the binaries you just built (no training)
#
# Variables:  BUILD_TYPE=Release|Debug   PYTHON=python3   VENV=.venv   SG_VENV=runs/sg/.venv   JOBS=$(nproc)
SHELL := /bin/bash
.DEFAULT_GOAL := help

BUILD_TYPE ?= Release
PYTHON     ?= python3
VENV       ?= .venv
SG_VENV    ?= runs/sg/.venv
JOBS       ?= $(shell nproc 2>/dev/null || echo 4)

.PHONY: help submodule build debug odin test smoke check stage venv venv-optional venv-sg sg-envs sg-test \
        clean distclean clean-runs

help:  ## list the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  %-16s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

# ----------------------------------------------------------------------------------------------------- C++
submodule:  ## fetch third_party/rl-tools (pinned git submodule)
	git submodule update --init third_party/rl-tools

build:  ## compile snn/, wann_snn/ and wann_ann/ (binaries land in ./build)
	JOBS=$(JOBS) ./build.sh $(BUILD_TYPE)

debug:  ## same as build, in Debug mode
	$(MAKE) build BUILD_TYPE=Debug

odin:  ## also build the ODIN hardware backend (only meaningful on the ZCU104/PYNQ board)
	CMAKE_ARGS="-DWASNN_ODIN_HW=ON" $(MAKE) build

test: build  ## C++ unit tests (ctest). Known pre-existing failure: snn_tests "FS: sin adaptación significativa de frecuencia"
	ctest --test-dir build --output-on-failure -j$(JOBS)

# ------------------------------------------------------------------------------------------------ run / check
stage:  ## copy data/ (networks, screenings, training logs) into runs/<component>/
	$(PYTHON) stage_data.py

smoke: build stage  ## evaluate one shipped network per task (1 seed, 1 episode, 6 weights) -- evaluation only, no training
	@echo "== wann_snn: Racing Car";  ./run_in.sh wann_snn ./build/wann_eval_weights_car \
	    -f log/full_p3_car_ttfs_first_spike_discrete/rank00_seed00_best.out -d p/car_snn.json \
	    -p screening_full/car_ttfs_first_spike_discrete/p3_configs/rank00_seed00.json --seeds 0 --nreps 1
	@echo "== wann_snn: Mountain Car"; ./run_in.sh wann_snn ./build/wann_eval_weights_disc_mc \
	    -f log/full_p3_disc_mc_small_rate_argmax_discrete/rank01_seed06_best.out -d p/disc_mc_snn.json \
	    -p screening_full/disc_mc_small_rate_argmax_discrete/p3_configs/rank01_seed06.json --seeds 0 --nreps 1
	@echo "== wann_ann: Racing Car";  ./run_in.sh wann_ann ./build/ann_car_eval_weights \
	    -f log/full_p3_car/rank02_seed00_best.out -d p/car_ann.json \
	    -p screening_full/car/p3_configs/rank02_seed00.json --seeds 0 --nreps 1

check: test smoke  ## unit tests + smoke evaluation

# ------------------------------------------------------------------------------------------------ Python envs
venv:  ## create the Python env (VENV, default .venv) with the dependencies of wann_snn/, wann_ann/ and snn/ scripts
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt

venv-optional: venv  ## add the optional extras (pyvis, torch) to the VENV env
	$(VENV)/bin/pip install -r requirements-optional.txt

venv-sg:  ## create the sg/ env (SG_VENV, default runs/sg/.venv) with its dependencies (PyTorch: large download)
	$(PYTHON) -m venv $(SG_VENV)
	$(SG_VENV)/bin/pip install --upgrade pip
	$(SG_VENV)/bin/pip install -r sg/requirements.txt
	$(SG_VENV)/bin/pip install -e sg --no-deps

sg-envs:  ## build the RLTools environment module of sg/ (needs venv-sg)
	PYTHON=$(abspath $(SG_VENV))/bin/python bash sg/scripts/build_envs.sh

sg-test:  ## sg/ unit tests (they include a few tiny PPO smoke runs; needs venv-sg and sg-envs)
	. $(SG_VENV)/bin/activate && bash -c 'source sg/scripts/workspace.sh && python -m pytest tests -q'

# ------------------------------------------------------------------------------------------------ cleaning
clean:  ## remove the build directories (build/, build_sg/, build_odin/)
	rm -rf build build_sg build_odin

distclean: clean  ## clean + remove the compiled sg/ environment module
	rm -f sg/sgrl/_rlt_envs*.so

clean-runs:  ## DELETE runs/ (all workspaces: training logs, screenings, results). Needs CONFIRM=yes
	@[ "$(CONFIRM)" = "yes" ] || { echo "runs/ holds your training and evaluation results; run: make clean-runs CONFIRM=yes"; exit 1; }
	rm -rf runs
