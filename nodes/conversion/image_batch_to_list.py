from comfy_api.latest import io


class ImageBatchToList(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_ImageBatchToList",
            display_name="Image Batch to List",
            category="1hewNodes/conversion",
            is_input_list=True,
            inputs=[
                io.Image.Input("image_batch"),
            ],
            outputs=[
                io.Image.Output(display_name="image_list", is_output_list=True),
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
    async def execute(cls, image_batch=None) -> io.NodeOutput:
        image_list = []
        for batch in cls._iter_batches(image_batch):
            frames = getattr(batch, "shape", (0,))[0]
            image_list.extend(batch[i : i + 1] for i in range(frames))
        return io.NodeOutput(image_list)

