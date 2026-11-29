PYTHON ?= python

.PHONY: data eda train evaluate app test

data:
	$(PYTHON) -m src.generate_data

eda:
	$(PYTHON) -m src.eda

train:
	$(PYTHON) -m src.train

evaluate:
	$(PYTHON) -m src.evaluate

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py

test:
	$(PYTHON) -m pytest
