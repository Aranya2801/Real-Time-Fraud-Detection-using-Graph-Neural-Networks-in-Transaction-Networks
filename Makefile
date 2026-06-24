# Fraud Detection GNN — Master Makefile
.PHONY: help install dev demo test train deploy clean docs

PYTHON    := python3
PIP       := pip
NPM       := npm
DOCKER    := docker-compose -f infra/docker/docker-compose.yml
KUBECTL   := kubectl -n fraud-detection

# ─────────────────────────────────────────────────────────────────────────────
help:
	@echo "╔══════════════════════════════════════════════════════════════╗"
	@echo "║   Real-Time Fraud Detection GNN — Available Commands         ║"
	@echo "╠══════════════════════════════════════════════════════════════╣"
	@echo "║  make install     Install all dependencies                   ║"
	@echo "║  make dev         Start development stack (Docker)           ║"
	@echo "║  make demo        Full demo: data + train + dashboard        ║"
	@echo "║  make test        Run all tests                              ║"
	@echo "║  make train       Train all GNN models                       ║"
	@echo "║  make benchmark   Run model benchmarks                       ║"
	@echo "║  make deploy      Deploy to Kubernetes                       ║"
	@echo "║  make clean       Clean generated artifacts                  ║"
	@echo "║  make docs        Build documentation                        ║"
	@echo "╚══════════════════════════════════════════════════════════════╝"

# ─── Installation ────────────────────────────────────────────────────────────
install:
	@echo "Installing Python dependencies..."
	$(PIP) install -r backend/requirements.txt
	$(PIP) install -r ml/requirements.txt
	$(PIP) install -r ai_copilot/requirements.txt
	@echo "Installing PyTorch Geometric..."
	$(PIP) install torch==2.2.0+cpu -f https://download.pytorch.org/whl/torch_stable.html
	$(PIP) install torch_geometric
	@echo "Installing frontend dependencies..."
	cd frontend && $(NPM) install
	@echo "✅ All dependencies installed"

install-gpu:
	@echo "Installing GPU dependencies (CUDA 12.1)..."
	$(PIP) install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu121
	$(PIP) install torch_geometric torch_scatter torch_sparse torch_cluster
	@echo "✅ GPU dependencies installed"

# ─── Development ─────────────────────────────────────────────────────────────
dev:
	@echo "Starting development stack..."
	$(DOCKER) up -d
	@echo "Waiting for services..."
	@sleep 15
	@echo "✅ Services ready:"
	@echo "   Dashboard:  http://localhost:3000"
	@echo "   API:        http://localhost:8000/docs"
	@echo "   MLflow:     http://localhost:5000"
	@echo "   Grafana:    http://localhost:3001"
	@echo "   Kafka UI:   http://localhost:8080"

dev-stop:
	$(DOCKER) down

dev-logs:
	$(DOCKER) logs -f backend

# ─── Demo ────────────────────────────────────────────────────────────────────
demo: dev datasets-synthetic
	@echo "Training demo model..."
	$(PYTHON) ml/training/train_tgn.py \
		--config ml/experiments/demo_config.yaml \
		--epochs 5
	@echo "Starting transaction stream..."
	$(PYTHON) streaming/kafka/create_topics.py
	$(PYTHON) streaming/kafka/transaction_producer.py --rate 100 --duration 3600 &
	@echo ""
	@echo "🚀 Demo is running!"
	@echo "   Open: http://localhost:3000"

# ─── Datasets ────────────────────────────────────────────────────────────────
datasets: datasets-synthetic datasets-elliptic

datasets-synthetic:
	@echo "Generating synthetic fraud dataset..."
	$(PYTHON) datasets/synthetic/generate.py \
		--users 10000 \
		--transactions 500000 \
		--fraud-rate 0.02 \
		--fraud-rings 20
	@echo "✅ Synthetic dataset ready"

datasets-elliptic:
	@echo "Downloading Elliptic Bitcoin Dataset..."
	$(PYTHON) datasets/elliptic/preprocess.py || \
		echo "⚠️  Elliptic dataset requires Kaggle auth. Using synthetic data."

datasets-all:
	$(PYTHON) datasets/download_all.py

# ─── Training ────────────────────────────────────────────────────────────────
train: train-tgn train-graphsage train-gat train-gcn

train-tgn:
	$(PYTHON) ml/training/train_tgn.py \
		--config ml/experiments/tgn_config.yaml

train-graphsage:
	$(PYTHON) ml/training/train_graphsage.py \
		--config ml/experiments/graphsage_config.yaml

train-gat:
	$(PYTHON) ml/training/train_gat.py \
		--config ml/experiments/gat_config.yaml

train-gcn:
	$(PYTHON) ml/training/train_gcn.py \
		--config ml/experiments/gcn_config.yaml

benchmark:
	@echo "Running model benchmarks..."
	$(PYTHON) ml/evaluation/benchmark.py \
		--output docs/research/benchmark_results.md
	@echo "✅ Benchmark complete: docs/research/benchmark_results.md"

# ─── Testing ─────────────────────────────────────────────────────────────────
test: test-unit test-integration

test-unit:
	pytest tests/unit/ -v --cov=backend --cov=ml --cov-report=term-missing

test-integration:
	pytest tests/integration/ -v

test-ml:
	pytest tests/unit/test_gnn_models.py -v

test-load:
	locust -f tests/load/locustfile.py --host http://localhost:8000 --headless \
		--users 100 --spawn-rate 10 --run-time 60s

test-all:
	pytest tests/ -v --cov=backend --cov=ml --cov-report=html
	@echo "Coverage report: htmlcov/index.html"

lint:
	ruff check backend/ ml/ ai_copilot/ streaming/
	black --check backend/ ml/ ai_copilot/
	cd frontend && npm run lint

format:
	black backend/ ml/ ai_copilot/ streaming/
	isort backend/ ml/ ai_copilot/
	cd frontend && npm run lint -- --fix

# ─── Deployment ──────────────────────────────────────────────────────────────
docker-build:
	docker build -t fraud-detection/backend:latest \
		-f infra/docker/Dockerfile.backend .
	docker build -t fraud-detection/frontend:latest \
		-f infra/docker/Dockerfile.frontend frontend/
	docker build -t fraud-detection/copilot:latest \
		-f infra/docker/Dockerfile.copilot .

deploy:
	@echo "Deploying to Kubernetes..."
	$(KUBECTL) apply -f infra/kubernetes/manifests/namespace.yaml
	$(KUBECTL) apply -f infra/kubernetes/manifests/secrets.yaml
	$(KUBECTL) apply -f infra/kubernetes/manifests/
	$(KUBECTL) rollout status deployment/fraud-backend

deploy-helm:
	helm upgrade --install fraud-detection \
		infra/kubernetes/helm/fraud-detection/ \
		--namespace fraud-detection \
		--create-namespace \
		-f infra/kubernetes/helm/values-production.yaml

rollback:
	$(KUBECTL) rollout undo deployment/fraud-backend

status:
	$(KUBECTL) get pods
	$(KUBECTL) get svc

# ─── Utilities ───────────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	rm -rf .pytest_cache htmlcov .coverage
	rm -rf frontend/.next frontend/node_modules
	@echo "✅ Cleaned"

clean-models:
	rm -rf models/checkpoints/
	@echo "⚠️  Model checkpoints deleted"

docs:
	@echo "Documentation available at docs/"
	@echo "  Setup:        docs/setup/getting_started.md"
	@echo "  Architecture: docs/architecture/system_architecture.md"
	@echo "  MLOps:        docs/mlops/mlops_guide.md"
	@echo "  Security:     docs/security/security_guide.md"
	@echo "  Research:     docs/research/literature_review.md"

mlflow-ui:
	mlflow ui --port 5000

kafka-topics:
	$(PYTHON) streaming/kafka/create_topics.py

stream-start:
	$(PYTHON) streaming/kafka/transaction_producer.py --rate 500 &
	@echo "✅ Transaction stream started (500 TPS)"

copilot:
	uvicorn ai_copilot.main:app --reload --port 8001

.DEFAULT_GOAL := help
