from __future__ import annotations

from comfy_api.latest import io

from ...utils._list_inputs import flatten_list_input


class VideoToImage(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_VideoToImage",
            display_name="Video to Image",
            category="1hewNodes/conversion",
            is_input_list=True,
            inputs=[
                io.Video.Input("video", optional=True),
            ],
            outputs=[
                io.Image.Output(display_name="image", is_output_list=True),
                io.Audio.Output(display_name="audio", is_output_list=True),
                io.Float.Output(display_name="fps", is_output_list=True),
                io.Int.Output(display_name="frame_count", is_output_list=True),
            ],
        )

    @classmethod
    def _extract(cls, video):
        get_components = getattr(video, "get_components", None)
        if not callable(get_components):
            raise TypeError("video must provide a get_components() method")

        components = get_components()
        if components is None:
            return None, None, 0.0, 0

        images = components.images
        audio = components.audio
        fps = float(components.frame_rate or 0.0)
        frame_count = int(images.shape[0]) if images is not None else 0

        if frame_count == 0:
            return None, audio, 0.0, 0
        return images, audio, fps, frame_count

    @classmethod
    async def execute(cls, video=None) -> io.NodeOutput:
        videos = flatten_list_input(video)
        if not videos:
            return io.NodeOutput([], [], [], [])

        results = [cls._extract(item) for item in videos]
        return io.NodeOutput(
            [item[0] for item in results],
            [item[1] for item in results],
            [item[2] for item in results],
            [item[3] for item in results],
        )
