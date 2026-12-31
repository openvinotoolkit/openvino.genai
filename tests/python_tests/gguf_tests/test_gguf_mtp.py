# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Exercise GGUF MTP conversion and pipeline constraints without downloading weights."""

import sys

import numpy as np
import pytest
from gguf import GGUFValueType, GGUFWriter

import openvino as ov
import openvino_genai as genai


VOCAB_SIZE = 512
EOS_TOKEN_ID = 2


def add_tokenizer(writer):
    tokens = ["<unk>", "<s>", "</s>", "<pad>", "\u2581", "a", "b", "c"]
    tokens += [f"<0x{i:02X}>" for i in range(256)]
    tokens += [f"unused{i}" for i in range(VOCAB_SIZE - len(tokens))]
    writer.add_tokenizer_model("llama")
    writer.add_token_list(tokens)
    writer.add_token_scores([0.0] * len(tokens))
    writer.add_token_types([2, 3, 3, 3] + [1] * 4 + [6] * 256 + [4] * (VOCAB_SIZE - 264))
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(EOS_TOKEN_ID)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    writer.add_add_space_prefix(False)
    writer.add_chat_template(
        "{% for message in messages %}{{ message['role'] }} {{ message['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )


def write_qwen35_gguf(path, mtp=True):
    writer = GGUFWriter(path, "qwen35")
    for key, value in {
        "block_count": 3,
        "embedding_length": 16,
        "context_length": 256,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "rope.dimension_count": 4,
        "nextn_predict_layers": int(mtp),
        "full_attention_interval": 2,
        "ssm.conv_kernel": 4,
        "ssm.state_size": 4,
        "ssm.group_count": 1,
        "ssm.time_step_rank": 2,
        "ssm.inner_size": 8,
    }.items():
        writer.add_uint32("qwen35." + key, value)
    writer.add_float32("qwen35.attention.layer_norm_rms_epsilon", 1e-5)
    if mtp:
        writer.add_int32("general.sampling.top_k", 20)
        writer.add_float32("general.sampling.top_p", 0.95)
        writer.add_float32("general.sampling.temp", 0.6)
    writer.add_array("qwen35.rope.dimension_sections", [1, 1, 0, 0])
    add_tokenizer(writer)

    rng = np.random.default_rng(42)

    def weight(name, shape, norm=False):
        data = rng.normal(1.0 if norm else 0.0, 0.1, shape).astype(np.float32)
        writer.add_tensor(name, data)

    weight("token_embd.weight", (512, 16))
    weight("output.weight", (512, 16))
    weight("output_norm.weight", (16,), True)
    for layer in range(3):
        prefix = f"blk.{layer}."
        for name in ("attn_norm", "ffn_norm"):
            weight(prefix + name + ".weight", (16,), True)
        # Every second target layer is full attention; the NextN block is always attention.
        if (layer + 1) % 2 and not (mtp and layer == 2):
            # Gated delta net: conv channels are q, k (group_count * state_size each) and v (inner_size).
            weight(prefix + "attn_qkv.weight", (16, 16))
            weight(prefix + "attn_gate.weight", (8, 16))
            weight(prefix + "ssm_conv1d.weight", (16, 4))
            weight(prefix + "ssm_dt.bias", (2,))
            writer.add_tensor(prefix + "ssm_a", -rng.uniform(0.5, 1.5, 2).astype(np.float32))
            weight(prefix + "ssm_beta.weight", (2, 16))
            weight(prefix + "ssm_alpha.weight", (2, 16))
            weight(prefix + "ssm_norm.weight", (4,), True)
            weight(prefix + "ssm_out.weight", (16, 8))
        else:
            for name in ("attn_q_norm", "attn_k_norm"):
                weight(prefix + name + ".weight", (4,), True)
            for name, shape in {
                "attn_q": (32, 16),
                "attn_k": (8, 16),
                "attn_v": (8, 16),
                "attn_output": (16, 16),
            }.items():
                weight(prefix + name + ".weight", shape)
        for name, shape in {
            "ffn_gate": (32, 16),
            "ffn_up": (32, 16),
            "ffn_down": (16, 32),
        }.items():
            weight(prefix + name + ".weight", shape)
        if mtp and layer == 2:
            weight(prefix + "nextn.eh_proj.weight", (16, 32))
            for name in ("enorm", "hnorm", "shared_head_norm"):
                weight(prefix + "nextn." + name + ".weight", (16,), True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def write_qwen4exp_gguf(path):
    """Qwen4 layout: hyper-connections, sparse attention with an indexer, MoE, hashed n-gram embeddings
    and one NextN block, following the OpenVINO GGUF frontend test fixtures."""
    arch = "qwen4exp"
    writer = GGUFWriter(path, arch)
    d, head, heads, kv, ff, hc, rank = 16, 16, 4, 2, 16, 4, 4
    state, groups, vheads, kernel = 8, 2, 4, 4
    inner, conv = state * vheads, state * (2 * groups + vheads)
    index_heads, index_dim, ple_kernel, ple_dim = 2, 12, 4, 4
    vocab_sizes = [7, 11, 13, 17]
    recurrent = [True, True, False, True, False]
    layers = len(recurrent)
    for key, value in {
        "context_length": 256,
        "embedding_length": d,
        "block_count": layers,
        "nextn_predict_layers": 1,
        "attention.head_count": heads,
        "attention.head_count_kv": kv,
        "attention.key_length": head,
        "attention.value_length": head,
        "rope.dimension_count": 8,
        "vocab_size": VOCAB_SIZE,
        "ssm.inner_size": inner,
        "ssm.time_step_rank": vheads,
        "ssm.group_count": groups,
        "ssm.state_size": state,
        "ssm.conv_kernel": kernel,
        "full_attention_interval": 4,
        "expert_count": 4,
        "expert_used_count": 2,
        "expert_feed_forward_length": ff,
        "expert_shared_feed_forward_length": ff,
        "hyper_connection.count": hc,
        "hyper_connection.low_rank": rank,
        "attention.indexer.head_count": index_heads,
        "attention.indexer.key_length": index_dim,
        "attention.indexer.top_k": 2,
        "ple.ngram_size": 3,
        "ple.heads_per_ngram": 2,
        "ple.conv_kernel": ple_kernel,
        "ple.eos_token_id": EOS_TOKEN_ID,
        "embedding_length_per_layer_input": ple_dim,
    }.items():
        writer.add_uint32(f"{arch}.{key}", value)
    writer.add_float32(f"{arch}.rope.freq_base", 10000.0)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_array(f"{arch}.rope.dimension_sections", [2, 1, 1, 0])
    writer.add_array(f"{arch}.attention.recurrent_layers", recurrent)
    writer.add_array(f"{arch}.attention.compress_ratios", [0 if r else 2 for r in recurrent])
    writer.add_array(f"{arch}.ple.layers", [1])
    writer.add_key_value(
        f"{arch}.ple.layer_multipliers",
        [23703573157769, 20109073645365, 8052911324071],
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.INT64,
    )
    writer.add_array(f"{arch}.ple.head_offsets", [int(x) for x in np.cumsum([0] + vocab_sizes[:-1])])
    writer.add_array(f"{arch}.ple.head_vocab_sizes", vocab_sizes)
    add_tokenizer(writer)

    rng = np.random.default_rng(20261031)

    def weight(name, shape, norm=False):
        values = rng.uniform(-1, 1, shape).astype(np.float32)
        writer.add_tensor(name, 1 + values * 0.3 if norm else values * 0.2)

    weight("token_embd.weight", (VOCAB_SIZE, d))
    weight("output.weight", (VOCAB_SIZE, d))
    weight("per_layer_token_embd.weight", (sum(vocab_sizes), ple_dim))
    weight("output_hc_norm.weight", (hc * d,), True)
    weight("output_hc_down.weight", (rank, hc * d))
    weight("output_hc_up.weight", (hc * d, rank))
    for layer in range(layers):
        p = f"blk.{layer}."
        for mixer in ("attn", "ffn"):
            weight(p + f"hc_{mixer}_norm.weight", (hc * d,), True)
            weight(p + f"hc_{mixer}_up.weight", (hc * d, rank))
            weight(p + f"hc_{mixer}_down.weight", (rank, hc * d))
            weight(p + f"hc_{mixer}_inject.weight", (hc, hc * d))
        if recurrent[layer]:
            weight(p + "attn_qkv.weight", (conv, d))
            weight(p + "attn_gate.weight", (inner, d))
            for name in ("beta", "alpha"):
                weight(p + f"ssm_{name}.weight", (vheads, d))
            weight(p + "ssm_conv1d.weight", (conv, kernel))
            weight(p + "ssm_dt.bias", (vheads,))
            writer.add_tensor(p + "ssm_a", -rng.uniform(0.5, 1.5, vheads).astype(np.float32))
            weight(p + "ssm_norm.weight", (state,), True)
            weight(p + "ssm_out.weight", (d, inner))
        else:
            for name, width in (("q", 2 * heads * head), ("k", kv * head), ("v", kv * head)):
                weight(p + f"attn_{name}.weight", (width, d))
            for name in ("q", "k"):
                weight(p + f"attn_{name}_norm.weight", (head,), True)
            weight(p + "attn_output.weight", (d, heads * head))
            weight(p + "indexer.q_proj.weight", (index_heads * index_dim, d))
            weight(p + "indexer.k_proj.weight", (index_dim, d))
            for name in ("q", "k"):
                weight(p + f"indexer.{name}_norm.weight", (index_dim,), True)
        if layer == 1:
            weight(p + "ple_key.weight", (hc * d, d))
            weight(p + "ple_value.weight", (d, d))
            for name in ("key", "query", "conv"):
                weight(p + f"ple_norm_{name}.weight", (hc * d,), True)
            weight(p + "ple_conv1d.weight", (hc * d, ple_kernel))
        weight(p + "ffn_gate_inp.weight", (4, d))
        for name in ("gate", "up"):
            weight(p + f"ffn_{name}_exps.weight", (4, ff, d))
        weight(p + "ffn_down_exps.weight", (4, d, ff))
        weight(p + "ffn_gate_inp_shexp.weight", (d,))
        for name, shape in (("gate", (ff, d)), ("up", (ff, d)), ("down", (d, ff))):
            weight(p + f"ffn_{name}_shexp.weight", shape)
        if layer == layers - 1:
            weight(p + "nextn.eh_proj.weight", (d, 2 * d))
            weight(p + "nextn.enorm.weight", (d,), True)
            for name in ("hnorm", "hc_head_norm"):
                weight(p + f"nextn.{name}.weight", (hc * d,), True)
            weight(p + "nextn.hc_head_down.weight", (rank, hc * d))
            weight(p + "nextn.hc_head_up.weight", (hc * d, rank))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


@pytest.fixture(scope="module")
def mtp_gguf(tmp_path_factory):
    return write_qwen35_gguf(tmp_path_factory.mktemp("gguf_mtp") / "model.gguf")


@pytest.fixture(scope="module")
def plain_gguf(tmp_path_factory):
    return write_qwen35_gguf(tmp_path_factory.mktemp("gguf_plain") / "model.gguf", mtp=False)


requires_cpu_pa = pytest.mark.skipif(
    sys.platform == "darwin",
    reason="CVS-194249: CPU PagedAttention requires SVE, unavailable on Apple Silicon",
)

DEVICE_PROPERTIES = dict(INFERENCE_PRECISION_HINT="f32", DYNAMIC_QUANTIZATION_GROUP_SIZE=0, INFERENCE_NUM_THREADS=2)


def make_scheduler():
    scheduler = genai.SchedulerConfig()
    scheduler.max_num_seqs = 1
    scheduler.max_num_batched_tokens = 32
    scheduler.num_kv_blocks = 32
    scheduler.enable_prefix_caching = False
    return scheduler


def mtp_properties(**extra):
    return {"speculative_type": "mtp", **DEVICE_PROPERTIES, **extra}


def test_gguf_mtp_rejects_legacy_reader(mtp_gguf):
    with pytest.raises(RuntimeError, match='requires GGUF_READER="FRONTEND"'):
        genai.ContinuousBatchingPipeline(mtp_gguf, make_scheduler(), "CPU", mtp_properties(GGUF_READER="LEGACY"))


@requires_cpu_pa
def test_gguf_mtp_checkpoint_loads_as_regular_target(mtp_gguf):
    assert genai.LLMPipeline(mtp_gguf, "CPU", GGUF_READER="FRONTEND", **DEVICE_PROPERTIES) is not None


@pytest.mark.parametrize(
    "properties, message",
    [
        (dict(speculative_type="eagle3"), "Unsupported speculative_type"),
        pytest.param(dict(speculative_type="mtp", prompt_lookup=True), "mutually exclusive", marks=requires_cpu_pa),
        (dict(speculative_type="mtp", ATTENTION_BACKEND="SDPA"), "paged attention backend"),
    ],
)
def test_gguf_speculative_type_rejects_invalid_requests(mtp_gguf, properties, message):
    with pytest.raises(RuntimeError, match=message):
        genai.LLMPipeline(mtp_gguf, "CPU", **properties)


def test_gguf_mtp_continuous_batching_rejects_npu(mtp_gguf):
    with pytest.raises(RuntimeError, match="not supported on NPU"):
        genai.ContinuousBatchingPipeline(mtp_gguf, make_scheduler(), "NPU", mtp_properties())


def test_gguf_mtp_validates_model_properties_roles(mtp_gguf):
    properties = mtp_properties(MODEL_PROPERTIES={"text_embeddigns": {"INFERENCE_NUM_THREADS": 1}})
    with pytest.raises(RuntimeError, match="Unknown sub-model role 'text_embeddigns'"):
        genai.ContinuousBatchingPipeline(mtp_gguf, make_scheduler(), "CPU", properties)


def test_gguf_mtp_draft_runs_only_with_its_target(mtp_gguf):
    with pytest.raises(RuntimeError, match="runs only with its own GGUF target"):
        genai.draft_model(mtp_gguf, "CPU")


def test_gguf_mtp_requires_nextn_layers(plain_gguf):
    with pytest.raises(RuntimeError, match="must contain supported MTP layers"):
        genai.ContinuousBatchingPipeline(plain_gguf, make_scheduler(), "CPU", mtp_properties())


def test_gguf_mtp_draft_path_must_name_the_target(mtp_gguf, plain_gguf):
    with pytest.raises(RuntimeError, match="same file"):
        genai.ContinuousBatchingPipeline(
            plain_gguf, make_scheduler(), "CPU", {"draft_model_path": str(mtp_gguf), "GGUF_READER": "FRONTEND"}
        )


def _raise_on_gguf_conversion(_):
    raise RuntimeError("GGUF frontend extension was invoked")


def test_gguf_mtp_forwards_frontend_extensions(mtp_gguf):
    extensions = [ov.frontend.ConversionExtension("GGML_OP_MUL_MAT", _raise_on_gguf_conversion)]
    with pytest.raises(RuntimeError, match="GGUF frontend extension was invoked"):
        genai.ContinuousBatchingPipeline(mtp_gguf, make_scheduler(), "CPU", mtp_properties(extensions=extensions))


def test_gguf_mtp_draft_path_must_exist(mtp_gguf, tmp_path):
    with pytest.raises(RuntimeError, match="same file"):
        genai.LLMPipeline(mtp_gguf, "CPU", draft_model_path=str(tmp_path / "missing.gguf"), GGUF_READER="FRONTEND")


@pytest.fixture(scope="module")
def paired_pipelines(mtp_gguf):
    reader = dict(GGUF_READER="FRONTEND", **DEVICE_PROPERTIES)
    target = genai.ContinuousBatchingPipeline(mtp_gguf, make_scheduler(), "CPU", reader)
    mtp = genai.ContinuousBatchingPipeline(mtp_gguf, make_scheduler(), "CPU", mtp_properties())
    return target, mtp


@requires_cpu_pa
@pytest.mark.parametrize(("prompt", "drafts"), [("a b c", True), ("a", False)])
def test_gguf_mtp_greedy_parity(paired_pipelines, prompt, drafts):
    target, mtp = paired_pipelines
    config = genai.GenerationConfig(max_new_tokens=8, ignore_eos=True, apply_chat_template=False)
    token_count = target.get_tokenizer().encode(prompt, add_special_tokens=False).input_ids.get_size()
    assert (token_count > 1) == drafts

    def generate_ids(pipe):
        handle = pipe.add_request(0, prompt, config)
        while pipe.has_non_finished_requests():
            pipe.step()
        return handle.read_all()[0].generated_ids

    reference = generate_ids(target)
    assert len(reference) == config.max_new_tokens
    assert generate_ids(mtp) == reference
    result = mtp.generate([prompt], [config])[0]
    assert (result.extended_perf_metrics.get_num_draft_tokens() > 0) == drafts


@requires_cpu_pa
@pytest.mark.parametrize("property_name", ["speculative_type", "draft_model_path"])
def test_gguf_mtp_llm_pipeline_greedy_parity(mtp_gguf, property_name):
    config = genai.GenerationConfig(max_new_tokens=8, ignore_eos=True, apply_chat_template=False)
    reference = genai.LLMPipeline(mtp_gguf, "CPU", GGUF_READER="FRONTEND", ATTENTION_BACKEND="PA", **DEVICE_PROPERTIES)
    value = "mtp" if property_name == "speculative_type" else str(mtp_gguf)
    mtp = genai.LLMPipeline(mtp_gguf, "CPU", GGUF_READER="FRONTEND", **{property_name: value}, **DEVICE_PROPERTIES)
    assert mtp.generate("a b c", config) == reference.generate("a b c", config)


@requires_cpu_pa
def test_gguf_mtp_chat_history_with_prefix_caching(mtp_gguf):
    scheduler = make_scheduler()
    scheduler.enable_prefix_caching = True
    target = genai.ContinuousBatchingPipeline(
        mtp_gguf, scheduler, "CPU", dict(GGUF_READER="FRONTEND", **DEVICE_PROPERTIES)
    )
    mtp = genai.ContinuousBatchingPipeline(mtp_gguf, scheduler, "CPU", mtp_properties())
    config = genai.GenerationConfig(max_new_tokens=8, ignore_eos=True)
    history = genai.ChatHistory()
    history.append({"role": "user", "content": "a b c"})
    reference = target.generate([history], generation_config=[config])[0]
    result = mtp.generate([history], generation_config=[config])[0]
    assert result.m_generation_ids == reference.m_generation_ids
    assert result.extended_perf_metrics.get_num_draft_tokens() > 0


@requires_cpu_pa
def test_gguf_mtp_rejects_images(paired_pipelines):
    _, mtp = paired_pipelines
    config = genai.GenerationConfig(max_new_tokens=2, apply_chat_template=False)
    image = ov.Tensor(np.zeros((1, 8, 8, 3), dtype=np.uint8))
    with pytest.raises(RuntimeError, match="does not accept images"):
        mtp.add_request(0, "a", [image], config)


@requires_cpu_pa
def test_gguf_mtp_accepts_disabled_prompt_lookup(mtp_gguf):
    pipe = genai.LLMPipeline(mtp_gguf, "CPU", prompt_lookup=False, **mtp_properties())
    config = genai.GenerationConfig(max_new_tokens=2, ignore_eos=True, apply_chat_template=False)
    assert pipe.generate("a b c", config)


@requires_cpu_pa
def test_gguf_recommended_sampling_is_the_default_config(mtp_gguf, plain_gguf):
    reader = dict(GGUF_READER="FRONTEND", **DEVICE_PROPERTIES)
    configs = [
        genai.LLMPipeline(mtp_gguf, "CPU", **reader).get_generation_config(),
        genai.ContinuousBatchingPipeline(mtp_gguf, make_scheduler(), "CPU", reader).get_config(),
        genai.ContinuousBatchingPipeline(mtp_gguf, make_scheduler(), "CPU", mtp_properties()).get_config(),
    ]
    for config in configs:
        assert config.do_sample
        assert (config.top_k, config.top_p, config.temperature) == (20, pytest.approx(0.95), pytest.approx(0.6))
    assert configs[2].num_assistant_tokens is None
    assert configs[2].eos_token_id == 2
    assert not genai.LLMPipeline(plain_gguf, "CPU", **reader).get_generation_config().do_sample


@requires_cpu_pa
def test_gguf_mtp_llm_pipeline_samples_with_default_prefix_caching(mtp_gguf):
    pipe = genai.LLMPipeline(mtp_gguf, "CPU", **mtp_properties())
    config = pipe.get_generation_config()
    assert config.do_sample
    config.max_new_tokens = 4
    config.apply_chat_template = False
    pipe.set_generation_config(config)
    result = pipe.generate(["a b c"])
    assert result.extended_perf_metrics.get_num_draft_tokens() > 0


@requires_cpu_pa
def test_gguf_mtp_one_token_prompt_needs_no_verification_budget(mtp_gguf):
    scheduler = make_scheduler()
    scheduler.max_num_batched_tokens = 2
    pipe = genai.ContinuousBatchingPipeline(mtp_gguf, scheduler, "CPU", mtp_properties())
    config = genai.GenerationConfig(
        max_new_tokens=4, ignore_eos=True, apply_chat_template=False, num_assistant_tokens=3
    )
    result = pipe.generate(["a"], [config])[0]
    assert len(result.m_generation_ids[0]) > 0


@requires_cpu_pa
def test_gguf_mtp_continuous_batching_attention_backend(mtp_gguf):
    assert genai.ContinuousBatchingPipeline(mtp_gguf, make_scheduler(), "CPU", mtp_properties(ATTENTION_BACKEND="PA"))
    with pytest.raises(RuntimeError, match="paged attention backend"):
        genai.ContinuousBatchingPipeline(mtp_gguf, make_scheduler(), "CPU", mtp_properties(ATTENTION_BACKEND="SDPA"))


QWEN4_DEVICE_PROPERTIES = dict(DEVICE_PROPERTIES, KV_CACHE_PRECISION="f32")


@pytest.fixture(scope="module")
def qwen4_gguf(tmp_path_factory):
    return write_qwen4exp_gguf(tmp_path_factory.mktemp("gguf_qwen4") / "model.gguf")


@pytest.fixture(scope="module")
def qwen4_reference_ids(qwen4_gguf):
    # The stateful pipeline feeds the split n-gram lookup and serves as the reference.
    pipe = genai.LLMPipeline(qwen4_gguf, "CPU", GGUF_READER="FRONTEND", **QWEN4_DEVICE_PROPERTIES)
    prompt_ids = pipe.get_tokenizer().encode("a b c", add_special_tokens=False).input_ids
    config = genai.GenerationConfig(max_new_tokens=8, ignore_eos=True, apply_chat_template=False)
    return prompt_ids, list(pipe.generate(prompt_ids, config).tokens[0])


@requires_cpu_pa
@pytest.mark.parametrize("token_input", [False, True])
def test_gguf_qwen4_mtp_greedy_parity(qwen4_gguf, qwen4_reference_ids, token_input):
    prompt_ids, reference = qwen4_reference_ids
    pipe = genai.ContinuousBatchingPipeline(
        qwen4_gguf, make_scheduler(), "CPU", {"speculative_type": "mtp", **QWEN4_DEVICE_PROPERTIES}
    )
    config = genai.GenerationConfig(
        max_new_tokens=8, ignore_eos=True, apply_chat_template=False, num_assistant_tokens=2
    )
    handle = pipe.add_request(0, prompt_ids if token_input else "a b c", config)
    while pipe.has_non_finished_requests():
        pipe.step()
    assert handle.read_all()[0].generated_ids == reference
    result = pipe.generate(["a b c"], [config])[0]
    assert result.extended_perf_metrics.get_num_draft_tokens() > 0


@requires_cpu_pa
def test_gguf_qwen4_mtp_llm_pipeline(qwen4_gguf, qwen4_reference_ids):
    prompt_ids, reference = qwen4_reference_ids
    pipe = genai.LLMPipeline(qwen4_gguf, "CPU", speculative_type="mtp", **QWEN4_DEVICE_PROPERTIES)
    config = genai.GenerationConfig(max_new_tokens=8, ignore_eos=True, apply_chat_template=False)
    assert list(pipe.generate(prompt_ids, config).tokens[0]) == reference
