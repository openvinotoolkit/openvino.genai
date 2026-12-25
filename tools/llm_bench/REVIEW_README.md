# llm_bench: common prompt handler and prompt/output identification — reviewer guide

> [!WARNING]
> **Temporary document for reviewers. Delete this file before merging.**
> It describes the PR, not llm_bench itself; user-facing documentation lives in
> [README.md](README.md) and [doc/PROMPT.md](doc/PROMPT.md).

## 1. What is this PR for

Before this PR, every llm_bench task (text generation, chat, VLM, embeddings,
reranking, image/video generation, speech-to-text, text-to-speech,
super-resolution) had its own copy of three pieces of logic:

1. **Prompt loading**: `get_text_prompt`, `get_vlm_prompt`, `get_image_prompt`,
   `get_speech_files`, `get_ldm_image_prompt`, … each read `-p` / `-pf` / `--media`
   slightly differently.
2. **Prompt selection**: a hand-written `--prompt_index` filter in every task.
3. **The benchmark loop**: an `if args["subsequent"]: … else: …` pair of nested
   loops in every task. They had drifted apart. `video_gen` had the flag
   inverted, super-resolution ignored it, and the `--subsequent` branch of
   text_gen and image_gen crashed (missing arguments).

The report also could not say *what* was benchmarked. A CSV row had `prompt_idx`
and a batch-total `input_size`, but nothing describing the prompt (how long the
text was, which image size, how long the audio) or the output.

This PR addresses both problems:

* **One prompt handler and one schedule for all tasks.** `BenchPrompter`
  (`llm_bench_utils/prompt_utils.py`) loads, selects and schedules prompts for
  every task, driven by a declarative per-task table (`_PROMPT_SPECS`).
* **Prompt and output identification.** Every report record gets
  `prompt_repr` and `output_repr`, human-readable size summaries of the input
  and the output. They are also printed in the log.

## 2. Design

```
BenchPrompter(args)            # list of prompts for the task in args["use_case"].task
 ├── BenchPrompt(dict)         # one prompt: "prompt", "media", "mask_image", "video", "audio", ...
 └── BenchChatPrompt(list)     # chat tasks: one conversation = list of BenchPrompt turns

prompter.active_pairs          # [(p_idx, prompt)] after --prompt_index (original indices kept)
prompter.iter_schedule(n)      # yields (num, p_idx, prompt) in --subsequent order, num 0 = warm-up
prompter.get_prefix(num, p)    # "[warm-up][P0]", "[2][P1]", chats: "[warm-up][C0]"
prompt.introduce_in_stdout()   # logs input text, media sources and prompt_repr
prompt.stamp_repr(records, i)  # writes prompt_repr on the records appended since index i
```

Task-specific behavior lives in `_PromptSpec` entries rather than code branches.
A spec defines the CLI/JSONL keys to read, the JSONL parser, which keys are media
paths (resolved against the entry's own prompt file), key renames (speech
`media` → `audio`), the default prompt file, how a chat entry expands into turns
(`--chat_iter`), and per-prompt CLI defaults (`--strength`).

Every task loop now has the same shape:

```python
prompter = BenchPrompter(args)
for num, p_idx, prompt in prompter.iter_schedule(num_iters):
    mem_consumption.update_marker(f"step-{num}-{p_idx}")
    prefix = prompter.get_prefix(num, p_idx)
    prompt.introduce_in_stdout(num, prefix)
    before = len(iter_data_list)
    run_one_generation(prompt, num, p_idx, ...)      # task-specific, unchanged
    prompt.stamp_repr(iter_data_list, before)
```

## 3. Examples

### 3.1 `prompt_repr` / `output_repr` in the report

| Task | `prompt_repr` | `output_repr` |
| --- | --- | --- |
| text generation | `text:7w/9t` | `text:42w/57t` |
| visual language | `text:7w/1234t + image:512x512` | `text:30w/41t` |
| VLM, several images | `text:5w/900t + image:512x512 x3` or `image:512x512\|640x480` | `text:12w/15t` |
| VLM, video | `text:4w/2100t + video:640x480@30f` | `text:20w/26t` |
| reranking | `text:5w/7t + docs:3` | `docs:2` (with `--rerank_top_n 2`) |
| inpainting | `text:6w + image:512x512/35.2%` (mask coverage) | `image:512x512` |
| video generation | `text:9w` | `video:704x480@25f` |
| speech-to-text | `audio:30.0s@16000Hz` | `text:80w/102t` |
| text-to-speech | `text:12w` | `audio:48000sa@24000Hz` |
| super-resolution | `image:128x128` (low-res input) | `image:512x512` |
| a broken model | `text:7w/9t` | `empty` (tokens generated but decode to nothing) |

* `w` = words (punctuation not counted, CJK characters count one each). `t` = tokens
  exactly as the model received them (chat template, special and image tokens included).
* The reprs describe **one** prompt/item. `input_size` / `output_size` remain
  batch totals; see README "Report fields".
* In the CSV, `prompt_repr` and `output_repr` are the **last two columns**, so
  existing positional consumers are not affected.

### 3.2 Log

```
[warm-up][P0] Input text: Describe the image
[warm-up][P0] Input media: image=/data/prompts/img/cat.png
[warm-up][P0] Prompt: text:3w + image:640x427
...
[1][P0] Prompt: text:3w + image:640x427
```

The token count (`/<M>t`) is known only after generation, so it appears in the
report's `prompt_repr` (`text:3w/1290t + image:640x427`) but not in the log line.

Chat (`text_gen_chat`, `visual_text_gen_chat`):

```
[warm-up][C0][P0] Input text: What is OpenVINO?
[warm-up][C0][P1] Input text: And how do I install it?
[warm-up][C0] Prompt: chat:2t[text:3w | text:5w]
```

### 3.3 One iteration order for every task

`-n 2` over prompts `P0`, `P1` (iteration 0 = warm-up):

| | order |
| --- | --- |
| default | `(0,P0) (0,P1) (1,P0) (1,P1) (2,P0) (2,P1)` |
| `--subsequent` | `(0,P0) (1,P0) (2,P0) (0,P1) (1,P1) (2,P1)` |

### 3.4 Prompt files in several directories

```
prompts/a/p.jsonl   {"prompt": "one", "media": "./img/x.png"}  -> prompts/a/img/x.png
prompts/b/p.jsonl   {"prompt": "two", "media": "./img/x.png"}  -> prompts/b/img/x.png
python benchmark.py -m <vlm> -pf prompts/a/p.jsonl prompts/b/p.jsonl
```

Each entry's media is resolved against **its own** prompt file. This was ported
from master #5199 into `BenchPrompter`, and super-resolution, TTS
(`speech_ref_audio`) and speech-to-text get it too.

## 4. Behavior changes compared to master (please review)

Intended:

* **`video_gen`**: the `--subsequent` flag was inverted; it now matches every other task.
* **super-resolution**: it now honors `--subsequent` (without the flag, the order is the same as before).
* **text_gen and image_gen (GenAI) `--subsequent`**: crashed on master (missing
  `tokens_len`/`streaming` and missing `callback`). Both now work.
* **super-resolution input path**: `os.path.join(dir, p.replace("./", ""))`
  turned `../x.png` into `.x.png`. It now uses `resolve_media_file_path` (absolute path, URLs passed through).
* **text-to-speech JSONL**: always parsed with the TTS parser, so per-prompt
  `speech_*` keys are kept even without `--task`.
* **Logs**: new `Input media:` and `Prompt:` lines. Chat input text is printed one line
  per turn instead of a Python list. Check any log scrapers.

Unchanged (verified): `--prompt_index` semantics and original `prompt_idx`,
default prompts, empty-selection behavior per task (raise vs. zero iterations),
batching, metric computation, `--dataset`. The repr work runs **outside** the
measured generation time and memory window.

Known edge cases left as they are:

* `text_gen_chat`: a JSONL mixing scalar and list prompts without `--chat_iter`
  now fails at load time even if `--prompt_index` skips the scalar line.
* With `--chat_iter K`, a VLM turn's image is probed K times (once per copy).

## 5. What was done in the latest update (merge with master + review fixes)

Master `39769c87` was merged into the branch. Twenty-nine upstream llm_bench PRs had landed
since the branch point. Features that lived in the removed `get_*_prompt` functions were
**ported into `BenchPrompter`** so they are not lost:

| master PR | ported as |
| --- | --- |
| #5199 media relative to its own prompt file | `_read_prompt_args` pairs entries with their source file (`with_prompt_files`) |
| #4859 `--dataset` for text_gen / visual_text_gen | dataset branch in `_load_prompts`; PIL images handled in probing and loading |
| #5206 undecodable video, release capture | `make_video_tensor` from master; the video probe also always releases the capture |
| #4740 multimodal speech-to-text | any `UseCaseVLM` routes to the VLM path (was Qwen3-Omni only) |
| #5272, #4248 batch decode timing, speculative decoding metrics | kept in `text_generation.py` |
| #5007, #4929, #4833 CSV chat grouping, latency samples, memory fields | kept in `output_csv.py` |

Review fixes and easy wins added on top:

* CSV: `prompt_repr` / `output_repr` moved to the end of the header (no column shift).
* CSV avg/min/median rows: `output_repr` kept only when all iterations agree; otherwise empty.
* `video_gen` `output_repr` is read from the generated frames, not the CLI width/height/frames
  (a JSONL entry may override them). New helper: `gen_output_data.video_output_repr`.
* `Input media:` log line (paths/URLs) for prompt identification. Master logged
  the media path and the first version of the PR had dropped it.
* Remote audio (`https://…`, e.g. the default speech prompt) is not probed. Before, it gave a warning on every run.
* The empty prompt list error message is the same as on master again (`==Failure prompts is empty ==`).
* Removed `pipeline_utils.launch`, which no longer had callers.
* New tests: per-file media resolution, TTS reference audio, dataset input, PIL images,
  media sources, remote audio, CSV summary `output_repr`, `video_output_repr`.

Verification: `pytest tools/llm_bench/tests` reports **102 passed**. flake8 (`tools/llm_bench/setup.cfg`)
and darker/ruff on the changed lines are clean. No end-to-end benchmark with a real model
was run as part of this update.

## 6. Open points / suggested follow-ups

* **Out of scope**: commit `00a9e681` changes the memory monitor (default `-mc_dir`,
  `continue` in the summary, silent markers after `stop()`). These are valid fixes, but
  they should go in a separate PR.
* **Shared step helper**: the loop body in §2 is repeated in about 8 task files; a
  `BenchPrompter.run_step(...)` would remove it.
* **Empty selection policy**: decide whether all tasks should raise (`require_active()`),
  not only some of them.
* **Pre-existing bug, not fixed here**: `model_utils.py:46` checks `"text2speech"`, but the task
  is named `text_to_speech`, so TTS has no default prompt.
* CI step "Test LLM Benchmark Prompt Handler" runs the whole `tools/llm_bench/tests`
  directory. `test_get_use_case.py` and `test_memory_monitor.py` now run in CI too.

## 7. Where to start reading

1. `llm_bench_utils/prompt_utils.py`: `BenchPrompt`, `BenchChatPrompt`, `_PROMPT_SPECS`, `BenchPrompter`
2. `task/text_generation.py` and `task/visual_language_generation.py`: typical migrated loops
3. `llm_bench_utils/gen_output_data.py`, `llm_bench_utils/output_csv.py`: report fields
4. `tests/test_prompt_utils.py`: executable specification of the handler

---

> [!WARNING]
> **Reminder: remove `tools/llm_bench/REVIEW_README.md` before merging.**
