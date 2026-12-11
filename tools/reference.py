"""Reference outputs from the JAX model, for checking the Rust engine.

    # a small random model (fixture for the Rust tests)
    python engine/tools/reference.py tiny --variant a --out engine/tests/fixtures/tiny_a
    # reference logits / routing of an exported or final params file
    python engine/tools/reference.py ref --params model.msgpack --out ref/ --tokens 0,17,923,...

Needs the model repo (memory_pool_model, with jax and flax): set
MEMORY_POOL_MODEL_REPO to its path when this repo is not inside it.

Writes <out>/model.msgpack (+ .config.json) for `tiny`, and for both:
<out>/ref.json (tokens, shapes), ref_logits.f32 [T, V], ref_slots_<layer>.i32
[T, H, k] and ref_weights_<layer>.f32 [T, H, k] (raw little-endian arrays).
The forward runs with compute_dtype float32 (the engine's f32 mode should
match it to rounding; its bf16 mode within bf16 error).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
# the JAX model code (memory_pool_model) lives in the model repo: MEMORY_POOL_MODEL_REPO, else the parent of this repo
sys.path.insert(0, os.environ.get("MEMORY_POOL_MODEL_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from flax import serialization  # noqa: E402

from memory_pool_model.config import ModelConfig  # noqa: E402
from memory_pool_model.model import MemoryPoolLM  # noqa: E402

TINY = {
    # learned positions, pool replaces the FFN in its layer, heads summed
    "a": dict(vocab_size=97, max_len=40, d_model=64, n_layers=3, n_heads=4, ffn_mult=2,
              memory_layers=(1,), memory_ffn=False, n_sub_keys=24, pool_heads=3, d_key=16,
              d_value=48, top_k=5, pos_encoding="learned"),
    # rotary positions, FFN kept, two memory layers, heads concatenated
    "b": dict(vocab_size=131, max_len=48, d_model=96, n_layers=4, n_heads=6, ffn_mult=3,
              memory_layers=(0, 2), memory_ffn=True, n_sub_keys=32, pool_heads=2, d_key=32,
              d_value=40, top_k=6, pool_head_concat=True, pos_encoding="rope"),
    # slab model: compressed attention (YaRN-scaled rope) and two slab layers
    "c": dict(vocab_size=97, max_len=59, d_model=64, n_layers=4, n_heads=4, ffn_mult=2, use_memory=False,
              memory_layers=(1, 3), memory_ffn=False, d_key=16, d_value=48, slab_slabs=12, slab_rows=32,
              slab_top_k=3, slab_capacity=64.0, slab_per_layer=True, slab_balance_bias=True,
              attn_kind="compressed", kv_latent=32, kv_rope_dim=8, kv_share=2, kv_compress=2, kv_swa=8,
              kv_fp4=True, kv_fp8_window=True, kv_head_proj=True, pos_encoding="rope", rope_scaling="yarn",
              rope_factor=4.0, rope_orig_len=16),
}
SLAB_ROWS_READ = 8  # tiny c also checks the row-pool read: this many rows of each picked slab


def top_rows_read(m: int):
    """slab_pool._local_read as the engine's row mode: only m rows of each picked slab (no drops)."""

    def read(q, ids, keys, values, capacity_factor, dropless, dtype, valid=None):
        k = keys.astype(jnp.float32)
        # rows are ranked with the engine's int8 key copy (one scale per row), then re-scored exactly
        top = jnp.max(jnp.abs(k), axis=1, keepdims=True)
        v = k * (127.0 / top)
        k8 = jnp.sign(v) * jnp.floor(jnp.abs(v) + 0.5) * (top / 127.0)  # rounds halves away from zero, as the engine
        rank = jnp.einsum("ad,adr->ar", q.astype(jnp.float32), k8[ids])
        s = jnp.einsum("ad,adr->ar", q.astype(jnp.float32), k[ids]) * keys.shape[1] ** -0.5
        s = jnp.where(rank >= jax.lax.top_k(rank, m)[0][:, -1:], s, -jnp.inf)
        o = jnp.einsum("ar,arv->av", jax.nn.softmax(s, -1), values[ids].astype(jnp.float32))
        return o, jnp.ones(ids.shape, bool), jnp.bincount(ids, length=keys.shape[0])

    return read


def model_config(m: dict) -> ModelConfig:
    m = {k: (tuple(v) if isinstance(v, list) else v) for k, v in m.items() if k in ModelConfig.__dataclass_fields__}
    m.update(compute_dtype="float32", pool_location="device", host_pool="", pool_mesh="", dp_mesh="",
             attention="xla")
    return ModelConfig(**m)


def write_reference(cfg: ModelConfig, params, tokens: np.ndarray, out: str) -> None:
    model = MemoryPoolLM(cfg)
    logits, aux = jax.jit(lambda p, t: model.apply({"params": p}, t))(params, jnp.asarray(tokens[None]))
    np.asarray(logits[0], np.float32).tofile(os.path.join(out, "ref_logits.f32"))
    layers = [i for i in range(cfg.n_layers) if cfg.use_memory and i in cfg.memory_layers]
    for i, s, w in zip(layers, aux.get("slots", []), aux.get("weights", [])):
        np.asarray(s[0], np.int32).tofile(os.path.join(out, f"ref_slots_{i}.i32"))
        np.asarray(w[0], np.float32).tofile(os.path.join(out, f"ref_weights_{i}.f32"))
    logp = jax.nn.log_softmax(logits[0, :-1])
    ce = float(-jnp.mean(jnp.take_along_axis(logp, jnp.asarray(tokens[1:, None]), 1)))
    with open(os.path.join(out, "ref.json"), "w") as f:
        json.dump({"tokens": tokens.tolist(), "vocab_size": cfg.vocab_size, "memory_layers": layers,
                   "pool_heads": cfg.pool_heads, "top_k": cfg.top_k, "ce": ce}, f)
    print(f"{out}: {len(tokens)} tokens, next-token loss {ce:.4f}")


def tiny(a) -> None:
    os.makedirs(a.out, exist_ok=True)
    m = dict(TINY[a.variant])
    cfg = model_config(m)
    rng = np.random.default_rng(a.seed)
    tokens = rng.integers(0, cfg.vocab_size, cfg.max_len - 3).astype(np.int32)
    params = MemoryPoolLM(cfg).init(jax.random.PRNGKey(a.seed), jnp.asarray(tokens[None]))["params"]
    # random init leaves biases at 0 and norm scales at 1; perturb every
    # weight so a missing bias or scale shows up in the comparison
    params = jax.tree_util.tree_map_with_path(
        lambda p, x: x if "sub_keys" in jax.tree_util.keystr(p) or x.ndim == 0
        else x + rng.normal(0, 0.05 if x.ndim > 1 else 0.3, x.shape).astype(np.float32), params)
    params = jax.tree_util.tree_map(np.asarray, params)
    for name, table in params.items():  # slabs.bin is bf16: make the tables exact in it
        if name.startswith("slab_table_"):
            for k in ("keys", "values"):
                table[k] = np.asarray(jnp.asarray(table[k], jnp.bfloat16), np.float32)
    with open(os.path.join(a.out, "model.msgpack"), "wb") as f:
        f.write(serialization.msgpack_serialize(params))
    with open(os.path.join(a.out, "model.msgpack.config.json"), "w") as f:
        json.dump({"model": {**m, "memory_layers": list(m["memory_layers"])}}, f, indent=1)
    write_reference(cfg, params, tokens, a.out)
    if cfg.slab_slabs:
        from memory_pool_model import slab_pool

        full, slab_pool._local_read = slab_pool._local_read, top_rows_read(SLAB_ROWS_READ)
        logits, _ = MemoryPoolLM(cfg).apply({"params": params}, jnp.asarray(tokens[None]))
        slab_pool._local_read = full
        np.asarray(logits[0], np.float32).tofile(os.path.join(a.out, "ref_logits_rows.f32"))


def ref(a) -> None:
    os.makedirs(a.out, exist_ok=True)
    with open(a.config or a.params + ".config.json") as f:
        cfg = model_config(json.load(f)["model"])
    with open(a.params, "rb") as f:
        raw = serialization.msgpack_restore(f.read())
    params = raw["params"] if "params" in raw and "opt_state" in raw else raw
    params = jax.tree_util.tree_map(lambda x: np.asarray(x, np.float32), params)
    if a.text:
        from tokenizers import Tokenizer

        tokens = np.array(Tokenizer.from_file(a.tokenizer).encode(a.text).ids, np.int32)
    else:
        tokens = np.array([int(t) for t in a.tokens.split(",")], np.int32)
    write_reference(cfg, params, tokens[: cfg.max_len], a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tiny")
    t.add_argument("--variant", choices=sorted(TINY), required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("ref")
    r.add_argument("--params", required=True)
    r.add_argument("--config", default="")
    r.add_argument("--out", required=True)
    r.add_argument("--tokens", default="")
    r.add_argument("--text", default="")
    r.add_argument("--tokenizer", default="")
    a = ap.parse_args()
    tiny(a) if a.cmd == "tiny" else ref(a)


if __name__ == "__main__":
    main()
