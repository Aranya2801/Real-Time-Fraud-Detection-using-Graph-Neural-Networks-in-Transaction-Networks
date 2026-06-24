# Contributing to Real-Time Fraud Detection GNN

Thank you for your interest in contributing! This document outlines the contribution process.

## Development Setup

```bash
git clone https://github.com/yourusername/Real-Time-Fraud-Detection-GNN.git
cd Real-Time-Fraud-Detection-GNN
git checkout -b feature/your-feature-name
make install
```

## Code Standards

### Python
- **Formatter**: Black (line length 100)
- **Linter**: Ruff
- **Type hints**: Required for all public functions
- **Docstrings**: Google-style for all public classes/functions
- **Tests**: pytest with ≥80% coverage for new features

```bash
make format   # Auto-format
make lint     # Check linting
make test     # Run tests
```

### Frontend (TypeScript)
- **Strict TypeScript**: Required
- **Components**: Functional components with React hooks
- **Styles**: Tailwind CSS only (no inline styles)
- **Testing**: Vitest + Testing Library for components

### GNN Models
- All new models must extend the base interface: `forward() → (logits, embeddings)`
- Include benchmark comparison vs. existing models
- Add unit tests in `tests/unit/test_gnn_models.py`
- Document architecture and paper references

## Pull Request Process

1. Fork the repository
2. Create a feature branch from `main`
3. Implement changes with tests
4. Run `make test` — all tests must pass
5. Run `make lint` — no linting errors
6. Update documentation if applicable
7. Submit PR with the PR template completed

## Reporting Issues

Use GitHub Issues with the appropriate template:
- **Bug Report**: For bugs and unexpected behavior
- **Feature Request**: For new features and enhancements

## Research Contributions

For new GNN architectures or fraud detection methods:
1. Add paper reference to `docs/research/literature_review.md`
2. Implement in `ml/models/`
3. Add to benchmark in `ml/evaluation/benchmark.py`
4. Include comparison table in PR description

## License

By contributing, you agree that your contributions will be licensed under Apache 2.0.
