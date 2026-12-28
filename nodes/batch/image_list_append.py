from comfy_api.latest import io


class ImageListAppend(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_ImageListAppend",
            display_name="Image List Append",
            category="1hewNodes/batch",
            is_input_list=True,
            accept_all_inputs=True,
            inputs=[
                io.Image.Input("image_1", optional=True),
                io.Image.Input("image_2", optional=True),
            ],
            outputs=[
                io.Image.Output(display_name="image_list", is_output_list=True),
            ],
        )

    @staticmethod
    def _flatten(value, out):
        if isinstance(value, (list, tuple)):
            for item in value:
                ImageListAppend._flatten(item, out)
        elif value is not None:
            out.append(value)

    @classmethod
    async def execute(cls, **kwargs) -> io.NodeOutput:
        ordered = []
        for k in kwargs.keys():
            if k.startswith("image_"):
                suf = k[len("image_") :]
                if suf.isdigit():
                    ordered.append((int(suf), k))
        ordered.sort(key=lambda x: x[0])

        parts = []
        for _, key in ordered:
            cls._flatten(kwargs.get(key), parts)
        return io.NodeOutput(parts)