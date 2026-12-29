PY := python
SPLIT := test

.PHONY: all data eda train rank score ablations report test api image

all: data eda train rank score ablations report

data:
	$(PY) -m src.registry
	$(PY) -m src.abstracts
	$(PY) -m src.sentences
	$(PY) -m src.splits
	$(PY) -m src.pairs

eda:
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace EDA/eda.ipynb

train:
	$(PY) -m src.train

rank:
	$(PY) -m src.ranking --system lexical --split $(SPLIT)
	$(PY) -m src.ranking --system pretrained --split $(SPLIT)
	$(PY) -m src.ranking --system model --split $(SPLIT)

score:
	$(PY) -m evaluation.eval --split $(SPLIT)
	$(PY) -m evaluation.significance --split $(SPLIT)

ablations:
	$(PY) -m ablations.studies

report:
	$(PY) -m evaluation.report --split $(SPLIT)

test:
	$(PY) -m pytest tests -q

api:
	$(PY) -m uvicorn api.main:app --port 8000

image:
	docker build -t outcome-alignment .
