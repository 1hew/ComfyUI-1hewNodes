from comfy_api.latest import io

from ...utils._list_inputs import flatten_list_input


class AudioDuration(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_AudioDuration",
            display_name="Audio Duration",
            category="1hewNodes/audio",
            is_input_list=True,
            inputs=[io.Audio.Input("audio")],
            outputs=[io.Float.Output(display_name="second", is_output_list=True)],
        )

    @classmethod
    def _duration(cls, audio) -> float:
        if not audio or not isinstance(audio, dict):
            return 0.0
        sr = float(audio.get("sample_rate") or 0)
        wf = audio.get("waveform")
        if sr <= 0 or wf is None:
            return 0.0
        try:
            shp = getattr(wf, "shape", None)
            if not shp or len(shp) < 3:
                return 0.0
            samples = int(shp[2])
            return float(samples) / float(sr)
        except Exception:
            return 0.0

    @classmethod
    async def execute(cls, audio=None) -> io.NodeOutput:
        audios = flatten_list_input(audio)
        return io.NodeOutput([cls._duration(item) for item in audios])