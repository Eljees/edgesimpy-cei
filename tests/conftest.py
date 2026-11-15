import json
import os
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("EDGESIMPY_CEI_DATA", HERE / "data"))


@pytest.fixture(scope="session")
def sample2():
    with open(DATA / "sample_dataset2.json", encoding="utf-8") as fh:
        return json.load(fh)
