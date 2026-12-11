.PHONY: setup data run test
setup:
	python -m pip install -r requirements.txt
data:
	python -m src.data
run:
	python -m src.run
test:
	python -m pytest -q
