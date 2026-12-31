# SPDX-FileCopyrightText: 2026 ExecuTorch Hailo contributors
# SPDX-License-Identifier: MIT

"""HEF metadata reader, runnable inside a stand-alone HailoRT Python environment."""

import json
import sys


def inspect(path):
    from hailo_platform import HEF, FormatOrder, FormatType

    network = HEF(str(path))
    if len(network.get_network_group_names()) != 1:
        raise ValueError("Expected a single HEF network group")
    inputs = network.get_input_vstream_infos()
    streams = network.get_output_vstream_infos()
    orders = {s.format.order for s in [*inputs, *streams]}
    if (
        inputs
        and streams
        and FormatOrder.FCR in orders
        and orders <= {FormatOrder.FCR, FormatOrder.NHWC}
    ):

        def port(s):
            return {"name": s.name, "shape": (1, *s.shape)}

        # Preserve the sorted output order specified in the HEF.
        by_name = {s.name: s for s in streams}
        return {
            "fcr_inputs": [port(s) for s in sorted(inputs, key=lambda s: s.name)],
            "outputs": [port(by_name[name]) for name in network.get_sorted_output_names()],
        }
    if len(inputs) != 1 or inputs[0].format.order != FormatOrder.NHWC:
        raise ValueError("Expected one NHWC image stream or named FCR streams")
    h, w, c = inputs[0].shape
    outputs = []
    for s in streams:
        if s.format.order == FormatOrder.NC:
            shape = (1, *s.shape)
        elif s.format.order == FormatOrder.NHWC:
            height, width, channels = s.shape
            shape = (1, channels, height, width)
        elif len(streams) == 1 and s.format.order == FormatOrder.HAILO_NMS_BY_CLASS:
            outputs = {
                "name": s.name,
                "classes": s.nms_shape.number_of_classes,
                "limit": s.nms_shape.max_bboxes_per_class,
            }
            break
        else:
            raise ValueError(f"Unsupported HEF output {s.name} ({s.format.order})")
        outputs.append({"name": s.name, "shape": shape})
    return {
        "input_name": inputs[0].name,
        "image": (1, c, h, w),
        "outputs": outputs,
        "all_uint8": all(s.format.type == FormatType.UINT8 for s in [*inputs, *streams]),
    }


if __name__ == "__main__":
    print(json.dumps(inspect(sys.argv[1])))
