"""Pytest markers for TV4's separately runnable test stages."""


def pytest_configure(config):
    config.addinivalue_line("markers", "stage_data: TV4 input, features, and splits")
    config.addinivalue_line("markers", "stage_train: TV4 baselines and model fitting")
    config.addinivalue_line("markers", "stage_select: TV4 selection and holdout authorization")
    config.addinivalue_line("markers", "stage_artifact: TV4 bundle and inference contract")
