from whowhatbench.text2video_evaluator import filter_supported_call_kwargs


ALL_KWARGS = {
    "prompt": "p",
    "negative_prompt": "n",
    "num_inference_steps": 2,
    "width": 64,
    "height": 64,
    "num_frames": 9,
    "frame_rate": 25,
    "guidance_scale": 3,
    "guidance_rescale": 0,
    "generator": None,
    "max_sequence_length": 256,
}


class _WanLikePipeline:
    def __call__(
        self,
        prompt=None,
        negative_prompt=None,
        height=480,
        width=832,
        num_frames=81,
        num_inference_steps=50,
        guidance_scale=5.0,
        generator=None,
        max_sequence_length=512,
    ):
        pass


class _LTXLikePipeline:
    def __call__(
        self,
        prompt=None,
        negative_prompt=None,
        height=512,
        width=704,
        num_frames=161,
        frame_rate=25,
        num_inference_steps=50,
        guidance_scale=3,
        guidance_rescale=0.0,
        generator=None,
        max_sequence_length=128,
    ):
        pass


class _VarKwargsPipeline:
    def __call__(self, *args, **kwargs):
        pass


def test_drops_unsupported_kwargs_for_wan_like_pipeline():
    filtered = filter_supported_call_kwargs(_WanLikePipeline(), ALL_KWARGS)
    assert "frame_rate" not in filtered
    assert "guidance_rescale" not in filtered
    expected = {k: v for k, v in ALL_KWARGS.items() if k not in ("frame_rate", "guidance_rescale")}
    assert filtered == expected


def test_keeps_all_kwargs_for_ltx_like_pipeline():
    assert filter_supported_call_kwargs(_LTXLikePipeline(), ALL_KWARGS) == ALL_KWARGS


def test_keeps_all_kwargs_for_var_kwargs_pipeline():
    assert filter_supported_call_kwargs(_VarKwargsPipeline(), ALL_KWARGS) == ALL_KWARGS


class _OptimumLikeWanPipeline:
    auto_model_class = _WanLikePipeline

    def __call__(self, *args, **kwargs):
        pass


def test_uses_wrapped_pipeline_signature_for_optimum_like_pipeline():
    filtered = filter_supported_call_kwargs(_OptimumLikeWanPipeline(), ALL_KWARGS)
    assert filtered == filter_supported_call_kwargs(_WanLikePipeline(), ALL_KWARGS)
