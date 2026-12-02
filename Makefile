# 笔记在 content/，站点配置和主题在 web/
VENV ?= .venv
PY   := $(VENV)/bin/python
CFG  := web/mkdocs.yml

.PHONY: install serve build clean

install:
	python3 -m venv $(VENV)
	$(PY) -m pip install -r web/requirements.txt

serve:
	$(PY) -m mkdocs serve -f $(CFG)

build:
	$(PY) -m mkdocs build --strict -f $(CFG)

clean:
	rm -rf web/site
