PYTHON ?= python3
CLUSTER ?= localhost-oidc-grycap
MODEL ?=
RESUME ?=
KEEP_SERVICES ?=

.DEFAULT_GOAL := help
.PHONY: help test test-unit

help:
	@printf '%s\n' 'make test                        Live test of every model in tests/models.json' \
	  'make test MODEL=<id>             Live test of one model' \
	  'make test CLUSTER=<profile>       Use another configured OSCAR cluster' \
	  'make test MODEL=<id> RESUME=<service>  Reuse a test-owned service' \
	  'make test KEEP_SERVICES=1          Retain services for all models' \
	  'make test-unit                   Run unit tests without touching a cluster'

test:
	$(PYTHON) tools/test_models.py --cluster "$(CLUSTER)" $(if $(strip $(MODEL)),--model "$(MODEL)") $(if $(strip $(RESUME)),--resume "$(RESUME)") $(if $(strip $(KEEP_SERVICES)),--keep-services)

test-unit:
	$(PYTHON) -m unittest discover -s tests -p 'test_*.py' -v
