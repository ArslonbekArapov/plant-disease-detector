.PHONY: install data splits train evaluate serve test lint docker

install:
	pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
	pip install -r requirements-dev.txt && pip install -e .

weights:
	mkdir -p weights && curl -L -o weights/mobilenetv3_large_100_ra-f55367f5.pth \
	  https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/mobilenetv3_large_100_ra-f55367f5.pth

data:
	python scripts/download_data.py --per-class 250 --out data

splits:
	python scripts/make_splits.py

train:
	python -m plantdx.train --config configs/train.yaml

evaluate:
	python -m plantdx.evaluate --model models/best.pt

serve:
	uvicorn plantdx.api:app --host 0.0.0.0 --port 8000

test:
	pytest -q

lint:
	ruff check src tests scripts && ruff format --check src tests scripts

docker:
	docker build -t plant-disease-detector .
