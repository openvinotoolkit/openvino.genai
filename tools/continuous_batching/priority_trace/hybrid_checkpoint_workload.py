# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Prefix reuse workloads for hybrid (linear-attention) models such as Qwen3.5.

Runs chat and agent workloads with ContinuousBatchingPipeline and records per request the prompt tokens restored from
the prefix cache, the tokens an ideal cache could restore (the longest common prefix with any context processed
before), the time to first token and, with --check, whether the output equals a run without prefix caching.
Output: JSON for visualize_hybrid_checkpoints.py.
"""

import argparse
import gc
import json
import shutil
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import openvino_genai as ov_genai
from transformers import AutoTokenizer

KV_BLOCK_SIZE = 32  # CPU KV cache block size

WORDS = (
    "repository function module request scheduler cache prefix token block state checkpoint model layer tensor "
    "kernel thread memory buffer pipeline batch decode prefill attention linear hybrid agent tool response file "
    "patch diff build test error trace config option value index table queue stream device latency"
).split()


SCALE = 1.0  # multiplies message lengths (set by --scale)


def text(seed: int, n_words: int) -> str:
    rng = np.random.default_rng(seed)
    return " ".join(rng.choice(WORDS, max(1, int(n_words * SCALE))))


@dataclass
class RequestRecord:
    workload: str
    label: str
    prompt_len: int
    hit: int
    ideal: int
    generated: int
    boundaries: dict = field(default_factory=dict)  # name -> token position inside the prompt
    matches_reference: bool | None = None
    first_mismatch: int = -1
    ttft_ms: float = 0.0


class Runner:
    def __init__(
        self,
        model_dir: Path,
        scheduler: ov_genai.SchedulerConfig,
        max_new_tokens: int,
        check: bool,
        restart: bool = False,
    ):
        self.model_dir = model_dir
        self.scheduler = scheduler
        # With restart, every batch of requests runs on a new pipeline: its device cache starts empty, so a prefix is
        # restored only from the KV cache offload store (SchedulerConfig.cache_offload) that the earlier pipelines wrote.
        self.restart = restart
        self.pipe = ov_genai.ContinuousBatchingPipeline(str(model_dir), scheduler, "CPU")
        self.num_runs = 0
        # Peaks over every pipeline of the run, offload counters summed over them.
        self.stats = {
            "la_peak_pool_blocks": 0,
            "max_cache_usage": 0.0,
            "max_cache_size_in_bytes": 0,
            "offload_kv_blocks_stored": 0,
            "offload_kv_blocks_loaded": 0,
            "offload_la_blocks_stored": 0,
            "offload_la_blocks_loaded": 0,
            "offload_blocks_dropped": 0,
        }
        self.reference = None
        if check:
            ref = ov_genai.SchedulerConfig()
            ref.num_kv_blocks = scheduler.num_kv_blocks
            ref.max_num_batched_tokens = scheduler.max_num_batched_tokens
            ref.dynamic_split_fuse = scheduler.dynamic_split_fuse
            self.reference = ov_genai.ContinuousBatchingPipeline(str(model_dir), ref, "CPU")
        self.ov_tok = self.pipe.get_tokenizer()
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.max_new_tokens = max_new_tokens
        self.next_id = 0
        self.matches: list[bool] = []
        self.ttfts: list[float] = []
        # Every processed context (prompt + generated[:-1]) seen so far, for the ideal-reuse bound.
        self.history: list[list[int]] = []

    def encode(self, s: str) -> list[int]:
        return [int(x) for x in self.ov_tok.encode(s, add_special_tokens=False).input_ids.data[0]]

    def ideal_hit(self, prompt: list[int]) -> int:
        best = 0
        for ctx in self.history:
            n = min(len(ctx), len(prompt) - 1)  # the last prompt token is always computed
            i = 0
            while i < n and ctx[i] == prompt[i]:
                i += 1
            best = max(best, i)
        return best

    def collect_metrics(self):
        """Adds the metrics of the current pipeline to self.stats; call once per pipeline, before it is replaced."""
        m = self.pipe.get_metrics()
        s = self.stats
        s["la_peak_pool_blocks"] = max(s["la_peak_pool_blocks"], m.la_peak_pool_blocks)
        s["max_cache_usage"] = max(s["max_cache_usage"], m.max_cache_usage)
        s["max_cache_size_in_bytes"] = max(s["max_cache_size_in_bytes"], m.cache_size_in_bytes)
        for key in (
            "offload_kv_blocks_stored",
            "offload_kv_blocks_loaded",
            "offload_la_blocks_stored",
            "offload_la_blocks_loaded",
            "offload_blocks_dropped",
        ):
            s[key] += getattr(m, key)

    def run(self, prompts: list[str]):
        """Runs prompts concurrently. Returns (prompt_ids, generated_ids, hit, ideal) per prompt."""
        if self.restart and self.num_runs > 0:
            self.collect_metrics()
            # Closes the store of the old pipeline before the new one opens it.
            del self.pipe
            gc.collect()
            self.pipe = ov_genai.ContinuousBatchingPipeline(str(self.model_dir), self.scheduler, "CPU")
        self.num_runs += 1
        ids = [self.encode(p) for p in prompts]
        ideals = [self.ideal_hit(i) for i in ids]
        cfg = ov_genai.GenerationConfig(
            max_new_tokens=self.max_new_tokens, ignore_eos=True, do_sample=False, apply_chat_template=False
        )
        handles = []
        for p in prompts:
            handles.append(self.pipe.add_request(self.next_id, p, cfg))
            self.next_id += 1
        while self.pipe.has_non_finished_requests():
            self.pipe.step()
        out = []
        for p, p_ids, ideal, h in zip(prompts, ids, ideals, handles):
            gen = list(h.read_all()[0].generated_ids)
            if self.reference is not None:
                ref = self.reference.add_request(self.next_id, p, cfg)
                self.next_id += 1
                while self.reference.has_non_finished_requests():
                    self.reference.step()
                ref_gen = list(ref.read_all()[0].generated_ids)
                # Index of the first differing generated token, -1 when the outputs are equal.
                self.matches.append(next((i for i, (a, b) in enumerate(zip(ref_gen, gen)) if a != b), -1))
            self.history.append(p_ids + gen[:-1])
            metrics = h.get_perf_metrics()
            self.ttfts.append(metrics.get_ttft().mean)
            out.append((p_ids, gen, metrics.get_num_prefix_cache_hit_tokens(), ideal))
        return out

    def render(self, messages, add_generation_prompt=True, enable_thinking=True, tools=None) -> str:
        return self.tok.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            tokenize=False,
        )

    def boundaries(self, messages, enable_thinking=True, tools=None) -> dict:
        """Token positions of message ends inside the rendered prompt (end of system, end of last message)."""
        ids = self.encode(self.render(messages, False, enable_thinking, tools))
        res = {"last_message_end": len(ids)}
        if messages[0]["role"] == "system":
            # The template can't render a system message alone; it ends at the first "<|im_end|>\n".
            res["system_end"] = ids.index(self.tok.convert_tokens_to_ids("<|im_end|>")) + 2
        return res


def chat_exact(r: Runner, turns: int, records: list):
    """Multi-turn chat; the client appends the generated text verbatim (best case for end-of-response checkpoints)."""
    name = "chat_append_generated"
    messages = [{"role": "system", "content": text(1, 250)}, {"role": "user", "content": text(2, 120)}]
    prompt = r.render(messages)
    bnd = r.boundaries(messages)
    for t in range(turns):
        ((p_ids, gen, hit, ideal),) = r.run([prompt])
        records.append(RequestRecord(name, f"turn {t + 1}", len(p_ids), hit, ideal, len(gen), bnd))
        prompt = prompt + r.tok.decode(gen) + f"<|im_end|>\n<|im_start|>user\n{text(10 + t, 120)}<|im_end|>\n"
        bnd = {"last_message_end": len(r.encode(prompt)), "system_end": bnd["system_end"]}
        prompt += "<|im_start|>assistant\n<think>\n"


def chat_template(r: Runner, turns: int, records: list, enable_thinking: bool):
    """Multi-turn chat; the client re-renders the history with the chat template (OpenAI-style API)."""
    name = "chat_template_thinking" if enable_thinking else "chat_template_no_thinking"
    messages = [{"role": "system", "content": text(1, 250)}, {"role": "user", "content": text(2, 120)}]
    for t in range(turns):
        prompt = r.render(messages, enable_thinking=enable_thinking)
        bnd = r.boundaries(messages, enable_thinking=enable_thinking)
        ((p_ids, gen, hit, ideal),) = r.run([prompt])
        records.append(RequestRecord(name, f"turn {t + 1}", len(p_ids), hit, ideal, len(gen), bnd))
        answer = r.tok.decode(gen)
        if enable_thinking:
            # The model's output is reasoning followed by the answer; the template drops the reasoning of past turns.
            answer = answer[: len(answer) // 2] + "\n</think>\n\n" + answer[len(answer) // 2 :]
        messages = messages + [{"role": "assistant", "content": answer}, {"role": "user", "content": text(10 + t, 120)}]


def agent_tool_loop(r: Runner, steps: int, records: list):
    """Coding-agent loop: one user task, then assistant -> tool_response iterations (thinking off)."""
    name = "agent_tool_loop"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        }
    ]
    messages = [{"role": "system", "content": text(1, 250)}, {"role": "user", "content": text(3, 120)}]
    for s in range(steps):
        prompt = r.render(messages, enable_thinking=False, tools=tools)
        bnd = r.boundaries(messages, enable_thinking=False, tools=tools)
        ((p_ids, gen, hit, ideal),) = r.run([prompt])
        records.append(RequestRecord(name, f"step {s + 1}", len(p_ids), hit, ideal, len(gen), bnd))
        messages = messages + [
            {"role": "assistant", "content": r.tok.decode(gen)},
            {"role": "tool", "content": text(20 + s, 200)},
        ]


def shared_system_prompt(r: Runner, n: int, records: list):
    """Service with one long system prompt and tool definitions: a first user, then N users at the same time."""
    name = "shared_system_prompt"
    system = {"role": "system", "content": text(4, 700)}
    first = [system, {"role": "user", "content": text(5, 60)}]
    ((p_ids, gen, hit, ideal),) = r.run([r.render(first)])
    records.append(RequestRecord(name, "user 1", len(p_ids), hit, ideal, len(gen), r.boundaries(first)))
    users = [[system, {"role": "user", "content": text(30 + i, 60)}] for i in range(n)]
    results = r.run([r.render(m) for m in users])
    for i, (m, (p_ids, gen, hit, ideal)) in enumerate(zip(users, results)):
        records.append(RequestRecord(name, f"user {i + 2}", len(p_ids), hit, ideal, len(gen), r.boundaries(m)))


def branch_conversation(r: Runner, n: int, records: list):
    """Conversation of 3 turns, then N branches of it at the same time: the user edits the last message, an agent
    tries several approaches or spawns subagents that share the conversation."""
    name = "branch_conversation"
    messages = [{"role": "system", "content": text(1, 250)}]
    for t in range(3):
        messages.append({"role": "user", "content": text(40 + t, 120)})
        ((p_ids, gen, hit, ideal),) = r.run([r.render(messages)])
        records.append(RequestRecord(name, f"turn {t + 1}", len(p_ids), hit, ideal, len(gen), r.boundaries(messages)))
        messages.append({"role": "assistant", "content": r.tok.decode(gen)})
    branches = [messages + [{"role": "user", "content": text(60 + i, 120)}] for i in range(n)]
    results = r.run([r.render(m) for m in branches])
    for i, (m, (p_ids, gen, hit, ideal)) in enumerate(zip(branches, results)):
        records.append(RequestRecord(name, f"branch {i + 1}", len(p_ids), hit, ideal, len(gen), r.boundaries(m)))


def interleaved_agents(r: Runner, sessions: int, steps: int, records: list):
    """Coding-agent sessions served round-robin: step s of every session, then step s + 1. They share the system prompt
    and the tools; each has its own task. With a device cache that holds fewer contexts than there are sessions, a
    session's context is evicted while the others run (memory pressure)."""
    name = "interleaved_agents"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        }
    ]
    system = {"role": "system", "content": text(1, 250)}
    histories = [[system, {"role": "user", "content": text(100 + i, 120)}] for i in range(sessions)]
    for s in range(steps):
        for i, messages in enumerate(histories):
            prompt = r.render(messages, enable_thinking=False, tools=tools)
            bnd = r.boundaries(messages, enable_thinking=False, tools=tools)
            ((p_ids, gen, hit, ideal),) = r.run([prompt])
            records.append(RequestRecord(name, f"s{i + 1} step {s + 1}", len(p_ids), hit, ideal, len(gen), bnd))
            messages += [
                {"role": "assistant", "content": r.tok.decode(gen)},
                {"role": "tool", "content": text(200 + 10 * i + s, 200)},
            ]


WORKLOADS = {
    "chat_append_generated": lambda r, a, rec: chat_exact(r, a.turns, rec),
    "chat_template_thinking": lambda r, a, rec: chat_template(r, a.turns, rec, True),
    "chat_template_no_thinking": lambda r, a, rec: chat_template(r, a.turns, rec, False),
    "agent_tool_loop": lambda r, a, rec: agent_tool_loop(r, a.turns, rec),
    "shared_system_prompt": lambda r, a, rec: shared_system_prompt(r, 4, rec),
    "branch_conversation": lambda r, a, rec: branch_conversation(r, 3, rec),
    "interleaved_agents": lambda r, a, rec: interleaved_agents(r, a.sessions, a.turns, rec),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--multiplier", type=int, default=None, help="cache_interval_multiplier (None = model default)")
    ap.add_argument(
        "--mode",
        choices=["INTERVAL", "MESSAGE_BOUNDARY"],
        default="INTERVAL",
        help="SchedulerConfig.linear_attention_checkpoint_mode",
    )
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--sessions", type=int, default=5, help="agent sessions of interleaved_agents")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--check", action="store_true", help="compare generated tokens with prefix caching disabled")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies message lengths")
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--workloads", nargs="*")
    ap.add_argument("--num-kv-blocks", type=int, default=512)
    ap.add_argument(
        "--num-la-blocks",
        type=int,
        default=0,
        help="SchedulerConfig.num_linear_attention_blocks; 0 derives it from the KV blocks and the checkpoint interval",
    )
    ap.add_argument(
        "--offload-dir",
        type=Path,
        help="enables SchedulerConfig.cache_offload with a store per workload under this directory, emptied first",
    )
    ap.add_argument("--offload-capacity-gb", type=float, default=16.0)
    ap.add_argument(
        "--offload-write-through",
        action="store_true",
        help="CacheOffloadWritePolicy.WRITE_THROUGH; with ON_EVICT a cache that never fills writes nothing to the store",
    )
    ap.add_argument(
        "--restart",
        action="store_true",
        help="run every batch of requests on a new pipeline, so prefixes come back only from the offload store",
    )
    args = ap.parse_args()
    global SCALE
    SCALE = args.scale

    records: list[RequestRecord] = []
    workload_stats = {}
    for name, fn in WORKLOADS.items():
        if args.workloads and name not in args.workloads:
            continue
        # A fresh pipeline per workload, so workloads don't reuse each other's cache.
        s = ov_genai.SchedulerConfig()
        s.enable_prefix_caching = not args.no_prefix_caching
        s.num_kv_blocks = args.num_kv_blocks
        s.num_linear_attention_blocks = args.num_la_blocks
        s.max_num_batched_tokens = 256
        s.dynamic_split_fuse = True
        s.max_num_seqs = 8
        if args.multiplier is not None:
            s.cache_interval_multiplier = args.multiplier
        if not args.no_prefix_caching:
            s.linear_attention_checkpoint_mode = getattr(ov_genai.LinearAttentionCheckpointMode, args.mode)
        if args.offload_dir is not None:
            store_dir = args.offload_dir / name
            shutil.rmtree(store_dir, ignore_errors=True)
            store_dir.mkdir(parents=True)
            policy = ov_genai.CacheOffloadWritePolicy
            s.cache_offload = ov_genai.CacheOffloadConfig(
                ssd_cache_capacity_gb=args.offload_capacity_gb,
                kv_cache_dir=str(store_dir),
                write_policy=policy.WRITE_THROUGH if args.offload_write_through else policy.ON_EVICT,
            )
        t0 = time.perf_counter()
        runner = Runner(args.model, s, args.max_new_tokens, args.check, args.restart)
        first = len(records)
        fn(runner, args, records)
        for rec, mismatch in zip(records[first:], runner.matches):
            rec.matches_reference = mismatch < 0
            rec.first_mismatch = mismatch
        for rec, ttft in zip(records[first:], runner.ttfts):
            rec.ttft_ms = ttft
        runner.collect_metrics()
        wall = time.perf_counter() - t0
        workload_stats[name] = {"wall_s": round(wall, 1), **runner.stats}
        print(f"{name}: {wall:.1f}s {runner.stats}")

    # In MESSAGE_BOUNDARY mode the multiplier sizes the LA block pool, not the checkpoint positions.
    interval = KV_BLOCK_SIZE * args.multiplier if args.multiplier and args.mode == "INTERVAL" else None
    args.out.write_text(
        json.dumps(
            {
                "label": args.label,
                "mode": None if args.no_prefix_caching else args.mode,
                "interval": interval,
                "la_peak_pool_blocks": {n: st["la_peak_pool_blocks"] for n, st in workload_stats.items()},
                "workload_stats": workload_stats,
                "records": [asdict(r) for r in records],
            },
            indent=1,
        )
    )
    for rec in records:
        print(
            f"{rec.workload:28s} {rec.label:12s} prompt={rec.prompt_len:5d} hit={rec.hit:5d} ideal={rec.ideal:5d}"
            f" match={rec.matches_reference}/{rec.first_mismatch} ttft={rec.ttft_ms:7.1f}ms"
        )
    for name, stats in workload_stats.items():
        print(name, stats)


if __name__ == "__main__":
    main()
