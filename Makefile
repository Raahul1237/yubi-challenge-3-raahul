PY ?= python3

.PHONY: run app test mutate docker clean random sweep tune multi gen2

run:
	PYTHONPATH=src $(PY) -m mmagent demo --out out

app:
	PYTHONPATH=src $(PY) -m mmagent app --open

random:
	PYTHONPATH=src $(PY) -m mmagent random

sweep:
	PYTHONPATH=src $(PY) -m mmagent sweep

gen2:
	PYTHONPATH=src $(PY) -m mmagent gen2

tune:
	PYTHONPATH=src $(PY) -m mmagent tune

multi:
	PYTHONPATH=src $(PY) -m mmagent multi

test:
	PYTHONPATH=src $(PY) -m unittest discover -s tests -v

mutate:
	PYTHONPATH=src $(PY) tests/mutation_check.py

docker:
	docker build -t mmagent .
	docker run --rm -v "$(CURDIR)/out:/app/out" mmagent

clean:
	rm -rf out
