# Sessions and tensors

You can [build a graph in C or C++](#build-a-graph-without-writing-mil) and let the SDK generate the MIL, or [open MIL text you write or already have](#open-a-mil-program). Either way, you get a session that owns one compiled model. Its selected function, called a *procedure*, determines which input and output slots you can access. Opening, evaluating, and closing are synchronous. Use one caller at a time per session, and reuse the session for repeated evaluations of the same model.

## Build a graph without writing MIL

Use `ane::graph` in C++17 or `ane_graph` in C to compose fixed-shape FP16 operations into one procedure. Declare changing data as **inputs** and fixed parameters as **constants**. Only inputs need a write at evaluation time.

```cpp
ane::graph g;
auto x = g.input("x", {1, 2, 3});  // channels, height, width
auto w = g.constant({1, 3, 2}, {1, -1, 2, 1, -1, 2});
auto bias = g.constant({1, 1, 2}, {-2, 1});
g.output("scores", g.relu(g.add(g.matmul(x, w), bias)));

auto s = g.open();
const float input[] = {1, -2, 3, 4, 0, -1};
float scores[4];
s.write(s.tensor_index(ANE_INPUT, "x"), input, 6);
s.evaluate();
s.read(s.tensor_index(ANE_OUTPUT, "scores"), scores, 4);  // [0, 4; 3, 0]
```

The `2×3` input times the `3×2` weight gives a `2×2` matrix. `add` broadcasts the two bias entries across both rows; ReLU clamps negatives to zero. Write a new `x` and call `evaluate()` again to reuse the weights and compiled model. The [complete C++ example](../examples/graph/relu.cpp) runs this graph; the [C example](../examples/graph/add.c) shows graph construction, status checks, and cleanup.

| Operation | Shape rule |
|---|---|
| `input`, `constant`, `constant_f16` | Specify `{channels, height, width}`; batch is always 1. Constants copy dense data immediately. `constant` converts floats to FP16; `constant_f16` preserves the supplied binary16 bits. |
| `matmul(a, b, tx, ty)` | Single-channel matrices. After optional transposition, `M×K` times `K×N` gives `M×N`. Both flags default to `false` in C++. `M × N × K` must not exceed `2^28`. |
| `matmul_by_rows(a, b, rows, tx, ty)` | Same result, but [partition the output rows](#partition-the-output-rows) before passing the result to the next operation. |
| `add`, `mul` | Elementwise. On each of the three axes the extents must match, or one must be 1. The result takes the larger extent. |
| `relu`, `tanh`, `gelu`, `sigmoid` | Elementwise activations that preserve the input shape. `gelu` requests MIL's exact erf mode. |
| `softmax(x, axis)` | Normalize along axis 0 (channels), 1 (height), or 2 (width). Preserves the input shape. |
| `transpose(x, channel_axis, height_axis, width_axis)` | Permute the three storage axes. Each output axis names the input axis it reads; the values must be a permutation of 0, 1, and 2. The implicit unit batch axis is not reordered. |
| `reduce_mean(x, channels, height, width)` | Mean over each axis whose flag is true. At least one flag is required. Reduced axes keep extent 1 because graph tensors always have channel, height, and width axes. |

Use `g.shape(value)` (`ane_graph_shape` in C) to inspect an inferred shape. An incompatible operand, foreign graph handle, or wrong constant length fails **at the call that introduces it**, before compilation. You can reuse a value in several operations and export a computed intermediate alongside the final output. Give each input and output a unique name: 1–63 ASCII letters, digits, or underscores, starting with a letter; `ane_` is reserved for generated symbols.

### Inspect the generated program

`g.build()` (`ane_graph_build` in C) returns an `ane_program` without opening a session or accessing the ANE. `mil` and `bytes` describe the exact text submitted by `g.open()`; `weights` contains one packed MILBlob file if there are constants, and no files otherwise. To print the example’s MIL:

```sh
./build/sdk/ane_relu_cpp --mil
```

A successful build **seals** the graph. The returned program borrows immutable buffers until graph destruction; repeated builds do not invalidate them. A failed build leaves the graph editable. `open()` builds if necessary, then compiles, loads, and verifies the declared ports against the actual interface. A session is independent of the graph after open. Use the **declared** names to resolve slots on a graph-opened session, even when the framework decorates an output name. In C, destroy the builder with `ane_graph_destroy` and close the session separately with `ane_close`.

A graph accepts up to 1,024 values, 32 inputs, and 32 outputs. Each axis is in `1..4096`. Each tensor and all input/output surfaces together are separately limited to 256 MiB; all packed weights together are limited to `2^32 - 1` bytes (4 GiB − 1 byte, a macOS `aned` 32-bit bundle hash length limit); final surface pitches are only known at open. Build requires at least one input and one computed output, and every added value must contribute to an output. A successful build validates the graph, not device support: Apple’s compiler still selects the physical schedule, and may fuse, rewrite, or reject the submitted operations. For operators outside this set, supply MIL directly.

## Open a MIL program

Pass UTF-8 MIL text to `ane_open`, or construct `ane::session` with an `ane_program`. The [C++ addition example](../examples/mil/add.cpp) defines its MIL in a `constexpr char mil[]` and opens the session without weights:

```cpp
ane::session session(ane_program{mil, sizeof(mil) - 1, nullptr, 0});
```

The program has two named inputs, `lhs` and `rhs`, and one output. Run `./build/sdk/ane_add_cpp` to evaluate it.

For a weighted program, pass an array of `ane_weight` entries and set `weight_count`. Each entry supplies a basename, file bytes, and byte count. A weight named `kernel.bin` is referenced from MIL as `@model_path/weights/kernel.bin`. The program and weight buffers need remain valid only until open returns.

| Program input | Accepted form |
|---|---|
| `mil`, `bytes` | UTF-8 MIL text, up to 16 MiB; exclude the terminating NUL. |
| `weights`, `weight_count` | Zero to 32 canonical MILBlob v2 files, up to `2^32 - 1` bytes (4 GiB − 1 byte) total. All MILBlob v2 `BlobDataType` records (IDs 1–17: FP16, FP32, BF16, FP8, signed/unsigned 8/16/32-bit integers, and packed sub-byte Int4/UInt1/UInt2/UInt3/UInt4/UInt6 with valid `padding_bits`) are accepted by preflight; the installed framework determines which types compile. Use `NULL, 0` for no weights. |
| Weight basename | 1–100 ASCII letters, digits, `.`, `_`, or `-`; no leading dot. Names must be unique ignoring case. |

`ane_preflight` checks this input format without opening the model. A successful preflight does not validate MIL semantics or resolve its weight references. Use trusted programs; the installed framework determines which operators compile. Pass an optional `ane_setup_times` to either open function to measure compile and load time separately, in nanoseconds.

## Multiply matrices without writing MIL

Use `ane_open_matmul` or `ane::session(ane_matmul{m,n,k,tx,ty})` for `C[M,N] = op(lhs)[M,K] × op(rhs)[K,N]`. Both operands are row-major, writable FP16 tensors; the only output is slot `0`.

| Flag | Supplied shape when `0` | Supplied shape when `1` |
|---|---|---|
| `transpose_lhs` | `M × K` | `K × M` |
| `transpose_rhs` | `K × N` | `N × K` |

Dimensions must be in `1..4096` and `M × N × K` must be at most `2^28`. These are input checks, not a guarantee that every shape compiles. Resolve `lhs` and `rhs` once, then reuse the slots. See the complete [C](../examples/graph/matmul.c) and [C++](../examples/graph/matmul.cpp) examples.

### Partition the output rows

To compare graph schedules, choose how many output rows each matmul in the submitted graph computes:

```cpp
const ane_matmul op{17, 48, 32, 0, 0}; // M, N, K, transpose flags
auto session = ane::session::matmul_by_rows(op, 8);
```

This produces three matrix products with 8, 8, and 1 output rows. Each uses the same full right operand. The graph joins the outputs in row order; you still write two full matrices, call `evaluate()` once, and read one result. In C, call `ane_open_matmul_by_rows(&op, 8, &session, NULL, &error)`.

`rows_per_block` must be in `1..M` and produce at most 32 blocks; otherwise open returns `ANE_ARGUMENT`. `M` rows per block gives the ordinary unpartitioned graph. The count always refers to rows **after** transposing `lhs`. It describes the submitted graph, not physical ANE tiles: Apple's compiler may optimize the splits. Measure on your workload before adopting a partition.

## Select a procedure and resolve slots

Procedure ID 0 is selected at open. Use `ane_find_procedure` or `s.procedure_index("name")` to get its **enumeration index**, then pass that index to `ane_select_procedure` or `s.select_procedure(index)`. For discovery, iterate `ane_procedure_count` and `ane_procedure_info`. Do not use the descriptor’s `id` as an enumeration index.

Resolve an input or output by its **compiled** name with `ane_find_tensor` or `s.tensor_index(direction, name)`. Lookups are case-sensitive and scoped to the selected procedure and direction. To discover the names, iterate `ane_count` and `ane_info` for that direction. Raw MIL and standalone matmul sessions can report names such as `product@output`; do not strip a suffix or assume MIL text order. Sessions opened with `ane_graph_open` expose the builder’s declared names. Descriptors returned by the C API are borrowed until session close. The SDK accepts up to 32 procedures and up to 32 inputs and 32 outputs per procedure.

## Write, evaluate, and read

1. Write each ordinary input at least once, using its slot and exactly `ane_tensor.elements` values. Use a dense channel–row–column array (`C,H,W`) with no padding. `row_bytes`, `plane_bytes`, and `batch_bytes` describe internal storage, **not** the caller’s buffer.
2. Call `ane_evaluate` or `s.evaluate()`. The call returns after evaluation; there is no library timeout or CPU fallback.
3. Read the outputs. A new input write invalidates that procedure’s previous result. You can overwrite just one input and evaluate again; the others keep their values. Switching procedures preserves each procedure’s inputs and result state.

`ane_write` and `ane_read` accept host `float` for both FP16 and FP32 tensors. For FP16 tensors, use `ane_write_f16` and `ane_read_f16` with `uint16_t` binary16 words to avoid host conversion. I/O must be fixed-shape, planar, with unit batch and depth; the SDK caps total declared surface storage at 256 MiB per session.

## Forward a result to another procedure

Use a link when one function consumes another function’s result and the host does not need the intermediate. Suppose `main` and `square` each have one input and one output with matching layouts:

```cpp
const auto producer = s.procedure_index("main");
const auto consumer = s.procedure_index("square");
s.select_procedure(producer);
s.write(0, input.data(), input.size());
s.evaluate();
s.select_procedure(consumer);
s.evaluate({s.output_to(producer, 0, 0)});  // source procedure, output slot, destination slot
s.read(0, output.data(), output.size());
```

For different sessions, create the link with `source.output_to(...)` and pass it to `destination.evaluate({...})`. In C, pass `ane_link` entries to `ane_evaluate_linked`. The source must have a current result. Shape, dtype, and pitches must match; each destination input can appear only once and cannot link to the executing procedure itself. A link applies only to that call and does not replace the destination’s stored input. Keep all participating sessions alive and serialize their use until the call returns.

## Status and recovery

In C, check each `ane_status` against `ANE_OK`. Pass an optional `ane_error` and read `error.message` on failure. `ane_close` consumes the handle even if unload fails; do not retry close on that pointer. Closing `NULL` is valid. In C++, failed status-returning calls throw `ane::error` with a `code` and a message from `what()`; `info` and `procedure_info` throw `std::out_of_range` for invalid indices. The destructor closes automatically. Call `close()` explicitly to observe unload errors.

| Status | What to check |
|---|---|
| `ANE_ARGUMENT` | Check names, slots, element counts, and weight format. A failed name lookup sets the supplied index to `SIZE_MAX`. |
| `ANE_STATE` | `missing input`: write or link every input. `no current result`: evaluate after the most recent write. |
| `ANE_STAGE` | Only one open of an identical model can be active. Close or reuse that session. An interrupted process can also leave its temporary directory; the library will not overwrite it. |
| `ANE_UNAVAILABLE`, `ANE_ABI` | Check device availability with `ane_probe` and the [verified configuration](../README.md). A changed framework interface may require an SDK update. |
| `ANE_COMPILE`, `ANE_LOAD`, `ANE_EVALUATE` | Inspect `error.message` for the failing framework operation and underlying reason. `ANE_LOAD` also covers unload failure. |
| `ANE_LAYOUT`, `ANE_IO` | Check supported dtypes and layouts, especially both ends of a link. `ANE_IO` reports surface or request failures. |
| `ANE_INTERNAL` | Unexpected runtime failure; retain the message, OS build, and a reproducing input. |

For device inventory, `ane_probe_topology` returns architecture, engine count, and core count. `ane_inspect_request` inspects the selected procedure’s ordinary request; it does not return an evaluation duration. See the [C header](../include/ane/ane.h) for fields and signatures.
