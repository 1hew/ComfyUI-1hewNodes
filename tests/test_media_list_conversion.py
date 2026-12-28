"""Image List Append and Batch/Mask Batch to List list-in/list-out behaviour."""

import asyncio

import torch

from _comfy_stub import install

install()

from _node_loader import load_node

APPEND = load_node(
    "image_list_append_under_test", "nodes/batch/image_list_append.py"
).ImageListAppend
IMAGE_SPLIT = load_node(
    "image_batch_to_list_under_test", "nodes/conversion/image_batch_to_list.py"
).ImageBatchToList
MASK_SPLIT = load_node(
    "mask_batch_to_list_under_test", "nodes/conversion/mask_batch_to_list.py"
).MaskBatchToList


def _t(*shape):
    return torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(shape)


def test_list_nodes_schemas():
    schema = APPEND.define_schema()
    assert schema["is_input_list"] is True
    assert schema["accept_all_inputs"] is True
    assert schema["outputs"][0]["is_output_list"] is True

    for node in (IMAGE_SPLIT, MASK_SPLIT):
        schema = node.define_schema()
        assert schema["is_input_list"] is True
        assert schema["outputs"][0]["is_output_list"] is True


def test_append_flattens_lists_in_port_order_and_drops_none():
    a, b, c, d = (_t(1, 2, 2, 3) + i for i in range(4))
    out = asyncio.run(
        APPEND.execute(image_1=[a, None, [b]], image_2=c, image_3=None, image_4=[d])
    )[0]
    assert len(out) == 4
    assert all(torch.equal(x, y) for x, y in zip(out, (a, b, c, d)))


def test_append_single_tensor_and_empty_inputs():
    a = _t(1, 2, 2, 3)
    assert APPEND_ITEMS(APPEND.execute, image_1=a) == [a]
    assert APPEND_ITEMS(APPEND.execute, image_1=[]) == []
    assert APPEND_ITEMS(APPEND.execute, image_2=None) == []


def APPEND_ITEMS(execute, **kwargs):
    return asyncio.run(execute(**kwargs))[0]


def test_image_batch_to_list_splits_tensor_and_list_inputs():
    batch = _t(3, 2, 2, 3)
    out = asyncio.run(IMAGE_SPLIT.execute(image_batch=batch))[0]
    assert len(out) == 3
    assert all(item.shape == (1, 2, 2, 3) for item in out)
    assert torch.equal(torch.cat(out, dim=0), batch)

    first, second = _t(2, 2, 3, 3), _t(1, 3, 2, 3)
    out = asyncio.run(IMAGE_SPLIT.execute(image_batch=[first, [second]]))[0]
    assert len(out) == 3
    assert torch.equal(out[0], first[0:1]) and torch.equal(out[2], second[0:1])


def test_batch_to_list_handles_empty_inputs():
    for value in (None, [], torch.zeros((0, 8, 8, 3))):
        assert asyncio.run(IMAGE_SPLIT.execute(image_batch=value))[0] == []
    for value in (None, [], torch.zeros((0, 8, 8))):
        assert asyncio.run(MASK_SPLIT.execute(mask_batch=value))[0] == []


def test_mask_batch_to_list_splits_tensor_and_list_inputs():
    batch = _t(2, 4, 4)
    out = asyncio.run(MASK_SPLIT.execute(mask_batch=[batch]))[0]
    assert len(out) == 2
    assert all(item.shape == (1, 4, 4) for item in out)
    assert torch.equal(torch.cat(out, dim=0), batch)
