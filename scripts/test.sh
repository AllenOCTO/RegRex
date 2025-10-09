#!/bin/bash
set -e

echo "Running tests..."
uv run pytest tests/ -v

echo ""
echo "Running tests with coverage..."
uv run pytest tests/ -v --cov=enhancerdesigner --cov-report=term-missing --cov-report=html

echo ""
echo "Coverage report generated in htmlcov/index.html"
