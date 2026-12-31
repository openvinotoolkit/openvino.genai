# extension_host (GenAI extension host layer)

Host side of `ov::genai::dev::add_extension()` and `ov::genai::dev::GenericPipeline`.

Rules (G1, G3, G14):
- This layer is compiled into libopenvino_genai in every build and has no switch of its own: it is built even when no
  extension library is. A change here is a change of the default build and has to pass `ctest -L OV_EXT` of a default build.
- Everything here is new code. Do not change function bodies of existing pipelines from this directory's PRs.
- Allowed includes: `openvino/**` (public headers, `openvino/genai/extension_sdk/*`, `openvino/genai/dev/*`), `nlohmann`,
  `utils.hpp` (only for `singleton_core()`). Never include `openvino/extension/dev/**` or `openvino/core/extension_abi.h`,
  `*ImplBase`, schedulers or other pipeline internals. Existing code must not include this directory.
- Never reference symbols of an extension library. The only contact is `dlsym("ov_genai_query_extension")` and the pure
  virtual SPI in `openvino/genai/extension_sdk/`.
- Read from a model directory only the top level `task` of `openvino_genai_pipeline.json` (at most 1 MiB). Libraries are
  loaded only by explicit `add_extension()` calls (plus the Runtime extension a GenAI extension declares in its manifest).
  The `ov::genai::extensions(...)` property takes the same path (`utils::extract_extensions_to_core` -> `dev::add_extension`).
- Libraries are loaded with `RTLD_NOW | RTLD_LOCAL` and never unloaded.
- Only the canonical value set crosses the boundary (`canonical_value.hpp`).
