"""B2D_BACKBONE_CHUNK (ad_agent_base.chunked_forward / chunk_backbone) — no torch needed.

The backbone is replaced by a per-image function on numpy arrays (like a ResNet in eval mode:
each output row depends only on its input image), so chunking must give exactly the same output.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
os.environ.setdefault("AD_CONTROL_ROOT", REPO)
for p in (os.path.join(REPO, "closedloop", "team_code"), os.path.join(REPO, "Bench2DriveZoo", "team_code")):
    if p not in sys.path:
        sys.path.insert(0, p)
_UPSTREAM_COPY = os.path.join(HERE, "_upstream")
if not os.path.isfile(os.path.join(REPO, "Bench2DriveZoo", "team_code", "pid_controller.py")) \
        and _UPSTREAM_COPY not in sys.path:
    sys.path.append(_UPSTREAM_COPY)

import ad_agent_base as base  # noqa: E402

X = np.arange(6 * 3 * 4 * 5, dtype=float).reshape(6, 3, 4, 5)   # 6 cameras


def per_image_levels(x):
    """Two 'feature levels', each computed image by image (no mixing across the batch)."""
    calls.append(x.shape[0])
    return (x.mean(axis=(2, 3)) * 2.0, x[:, :, ::2, ::2] + x.sum(axis=(1, 2, 3))[:, None, None, None])


calls = []


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 10])
def test_chunked_equals_full(k):
    full = per_image_levels(X)
    calls.clear()
    got = base.chunked_forward(per_image_levels, k)(X)
    assert type(got) is tuple and len(got) == len(full)
    for a, b in zip(got, full):
        np.testing.assert_array_equal(a, b)
    expected = [X.shape[0]] if k >= X.shape[0] else [min(k, X.shape[0] - i) for i in range(0, X.shape[0], k)]
    assert calls == expected


def test_containers_dict_list_tensor():
    f_dict = lambda x: {"c3": x * 2, "c4": x + 1}  # noqa: E731
    got = base.chunked_forward(f_dict, 2)(X)
    np.testing.assert_array_equal(got["c3"], X * 2)
    np.testing.assert_array_equal(got["c4"], X + 1)
    f_list = lambda x: [x - 1]  # noqa: E731
    got = base.chunked_forward(f_list, 4)(X)
    assert isinstance(got, list)
    np.testing.assert_array_equal(got[0], X - 1)
    got = base.chunked_forward(lambda x: x * 3, 5)(X)
    np.testing.assert_array_equal(got, X * 3)


def test_off_is_passthrough():
    f = lambda x: ("same", x.shape[0])  # noqa: E731  (not array-like: must not be chunked)
    assert base.chunked_forward(f, 0)(X) == ("same", 6)


class _Backbone:
    def __init__(self, training):
        self.training = training
        self.forward = per_image_levels


class _Model:
    def __init__(self, training=False):
        self.img_backbone = _Backbone(training)


def test_chunk_backbone_applies_only_in_eval_mode():
    assert base.chunk_backbone(None, 2) is False
    assert base.chunk_backbone(_Model(), 0) is False
    with pytest.raises(RuntimeError, match="eval mode"):
        base.chunk_backbone(_Model(training=True), 2)
    m = _Model()
    m.img_backbone.forward = per_image_levels
    assert base.chunk_backbone(m, 2) is True
    calls.clear()
    m.img_backbone.forward(X)
    assert calls == [2, 2, 2]
