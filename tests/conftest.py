import pytest
import torch

import diffsqp

DEVICES = ["cpu"] + (
    ["cuda"] if diffsqp.has_cuda and torch.cuda.is_available() else []
)


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param
