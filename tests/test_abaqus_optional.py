import os

import pytest


@pytest.mark.abaqus
def test_abaqus_command_is_configured():
    if "MECHCUBE_ABAQUS_COMMAND" not in os.environ:
        pytest.skip("Abaqus is proprietary and is not required for normal CI")
    assert os.environ["MECHCUBE_ABAQUS_COMMAND"].strip()

