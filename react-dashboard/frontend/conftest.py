"""
Pytest configuration for React Dashboard E2E tests
"""
import pytest


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args):
    """Configure browser context with large viewport"""
    return {
        **browser_context_args,
        "viewport": {"width": 1920, "height": 1080},
    }


@pytest.fixture(scope="session")
def base_url():
    """Set base URL for tests"""
    return "http://localhost:3000"
