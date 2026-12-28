from comfy_api.latest import io


class MaskBatchToList(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_MaskBatchToList",
            display_name="Mask Batch to List",
            category="1hewNodes/conversion",
            is_input_list=True,
            inputs=[
                io.Mask.Input("mask_batch"),
            ],
            outputs=[
                io.Mask.Output(display_name="mask_list", is_output_list=True),
            ],
        )

    @classmethod
    def _iter_batches(cls, value):
        if isinstance(value, (list, tuple)):
            for item in value:
                yield from cls._iter_batches(item)
        elif value is not None:
            yield value

    @classmethod
    async def execute(cls, mask_batch=None) -> io.NodeOutput:
        mask_list = []
        for batch in cls._iter_batches(mask_batch):
            frames = getattr(batch, "shape", (0,))[0]
            mask_list.extend(batch[i : i + 1] for i in range(frames))
        return io.NodeOutput(mask_list)

