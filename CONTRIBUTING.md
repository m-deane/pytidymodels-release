# Contributing to py-tidymodels

Thank you for your interest in contributing to py-tidymodels! This document provides guidelines and instructions for contributing.

## Getting Started

### Development Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/m-deane/py-tidymodels2.git
   cd py-tidymodels2
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install in development mode**
   ```bash
   pip install -e ".[dev]"
   ```

4. **Verify installation**
   ```bash
   pytest tests/test_hardhat/ -v
   ```

## Making Changes

### Code Style

- **Formatting**: We use `black` for code formatting with line length 100
- **Linting**: We use `flake8` for linting
- **Type hints**: Encouraged for public APIs
- **Docstrings**: Use Google-style docstrings

```bash
# Format code
black py_*/ tests/

# Check linting
flake8 py_*/

# Type checking
mypy py_*/
```

### Naming Conventions

- **Variables/functions**: `snake_case`
- **Classes**: `PascalCase`
- **Constants**: `SCREAMING_SNAKE_CASE`
- **Private members**: `_leading_underscore`

### Testing

All changes should include tests. Run the test suite before submitting:

```bash
# Run all tests
pytest tests/ -v

# Run specific package tests
pytest tests/test_parsnip/ -v

# Run with coverage
pytest tests/ --cov=py_parsnip --cov-report=html
```

## Types of Contributions

### Bug Reports

Please include:
- Python version
- Operating system
- Minimal reproducible example
- Expected vs actual behavior
- Full error traceback

### Feature Requests

Please include:
- Use case description
- Proposed API (if applicable)
- Reference to R tidymodels equivalent (if applicable)

### Pull Requests

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Make your changes**
4. **Add tests**
5. **Run the test suite**
6. **Submit a pull request**

#### PR Checklist

- [ ] Tests pass locally
- [ ] New code has tests
- [ ] Code follows style guidelines
- [ ] Docstrings added for new functions/classes
- [ ] CHANGELOG.md updated (for significant changes)

## Project Structure

```
py-tidymodels/
├── py_hardhat/      # Data preprocessing (mold/forge)
├── py_parsnip/      # Model interface
├── py_recipes/      # Feature engineering
├── py_workflows/    # Pipeline composition
├── py_rsample/      # Resampling/CV
├── py_yardstick/    # Model metrics
├── py_tune/         # Hyperparameter tuning
├── py_workflowsets/ # Multi-model comparison
├── py_visualize/    # Visualizations
├── py_stacks/       # Model ensembling
├── py_bayes/        # Bayesian modeling
├── py_interpret/    # SHAP interpretability
├── py_backtest/     # Vintage backtesting
├── py_mlflow/       # MLflow integration
├── py_story/        # Model storytelling
└── tests/           # Test suite
```

## Adding New Features

### Adding a New Model

1. Create model specification in `py_parsnip/models/`
2. Create engine implementation in `py_parsnip/engines/`
3. Register engine with decorator
4. Add tests in `tests/test_parsnip/`
5. Update `py_parsnip/__init__.py` exports

### Adding a New Recipe Step

1. Create step class in `py_recipes/steps/`
2. Inherit from appropriate base class
3. Implement `prep()` and `bake()` methods
4. Add tests in `tests/test_recipes/`
5. Update `py_recipes/__init__.py` exports

### Adding a New Metric

1. Add function to `py_yardstick/metrics.py`
2. Return standardized DataFrame with columns: `metric`, `value`
3. Add tests in `tests/test_yardstick/`
4. Update `py_yardstick/__init__.py` exports

## Documentation

- API documentation: Add docstrings to all public functions/classes
- User guides: Add to `docs/user_guide/`
- Examples: Add Jupyter notebooks to `examples/`

## Questions?

- Open an issue for questions
- Check existing issues and discussions first

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
