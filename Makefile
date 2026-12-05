PY ?= python3

.PHONY: run app test mutate docker clean

run:
	PYTHONPATH=src $(PY) -m mmagent demo --out out

app:
	PYTHONPATH=src $(PY) -m mmagent app --open

test:
	PYTHONPATH=src $(PY) -m unittest discover -s tests -v

mutate:
	PYTHONPATH=src $(PY) tests/mutation_check.py

docker:
	docker build -t mmagent .
	docker run --rm -v "$(CURDIR)/out:/app/out" mmagent

clean:
	rm -rf out
