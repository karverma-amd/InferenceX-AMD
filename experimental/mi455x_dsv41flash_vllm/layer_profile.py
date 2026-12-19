#!/usr/bin/env python3
"""Where a step's GPU time goes, layer by layer, from a layer-stamps measurement build of the gfx1250 step kernel.

Serve with `EXTRA_ENV="VLLM_DSV41_MONO_LAYER_STAMPS=/out/layers VLLM_DSV41_MONO_GAP=1"`: every CTA then stamps its
up to eight points of each layer (its entry; the scorer's start and end on an indexer layer; before D; before wo_a;
past the attention's TP sum; the routed down; the push), and
each rank appends one step in 256 to `<OUT>/layers.rank<r>.bin`. The columns are what runs after each point: the
attention up to D (with the index stages on an indexer layer); wo_a, wo_b and the TP sum; the FFN post, router, top-k
and routed up/gate; the routed down; the push, combine, TP sum and the next layer's attention post. This prints, a rank file:

  - the target launch: its entry (before layer 0), every layer's period and its parts, and the tail (the last
    layer's parts, the head, sampling and verification), each the median over the CTAs' own differences, then over
    the sampled steps;
  - the layers by kind (the indexer and Engram layers of the model's config.json, the others);
  - with --roles, the parts by groups of 32 CTA roles;
  - the draft launch's layers (their entry and tail only with VLLM_DSV41_MONO_GAP=1, which stamps its start and end).

A stamped build's code differs from the default build's: its times are its own (compare the totals with the
statistics line of a default run before reading too much into a difference of a few microseconds).

  ./layer_profile.py runs/tp8/run_*/node0/layers.rank0.bin [--roles] [--config /data/DeepSeek-V4.1-Flash/config.json]
"""

import argparse
import json
import sys
import warnings

import numpy as np

MAGIC = 0x504D54534C  # runner.LSTAMP_MAGIC
HEAD = 9  # int64 words: magic, step, target start, target end, draft start, draft end, layers, parts, CTAs
US = 0.01  # microseconds a tick of the 100 MHz steady counter


# A layer's stamp points in time order, by the points a build stores, and what runs after each
ORDER = {3: [0, 1, 2], 5: [0, 3, 4, 1, 2], 8: [0, 5, 6, 7, 3, 4, 1, 2]}
NAMES = {3: ["A .. UG", "down", "push .. end"],
         5: ["A,kv,C,idx,D", "E4,F3,TP sum", "post,router,UG", "down", "push .. end"],
         8: ["A,kv,C,iq", "score", "select", "D", "E4,F3,TP sum", "post,router,UG", "down", "push .. end"]}


def records(path):
    """The file's sampled steps: (step, start, end, draft start, draft end, stamps [layers][parts][CTAs] uint32)."""
    raw = np.fromfile(path, dtype=np.uint8)
    out, at = [], 0
    while at + HEAD * 8 <= raw.size:
        head = raw[at : at + HEAD * 8].view(np.int64)
        if int(head[0]) != MAGIC:
            raise ValueError(f"{path}: no record at byte {at}")
        layers, parts, ctas = (int(x) for x in head[6:9])
        n = layers * parts * ctas * 4
        body = raw[at + HEAD * 8 : at + HEAD * 8 + n]
        if body.size < n:
            break  # a record the server was still writing
        stamps = body.view(np.uint32).reshape(layers, parts, ctas)
        out.append((*(int(x) for x in head[1:6]), stamps[:, ORDER[parts]].copy()))  # (the points in time order)
        at += HEAD * 8 + n
    return out


def since(stamps, start):
    """Microseconds from `start` (a 64-bit tick count) to 32-bit stamps of the same clock; NaN where not stamped."""
    us = ((stamps.astype(np.int64) - (start & 0xFFFFFFFF)) & 0xFFFFFFFF).astype(np.float64) * US
    us[stamps == 0] = np.nan
    return us


def launch_profile(t, end_us):
    """A launch's layers from its CTAs' entry times t [layers][parts][CTAs] (microseconds from the launch's start;
    end_us: its end, or NaN). Returns (entry, parts [layers][3], period [layers], tail): each layer's three parts and
    period as the median over the CTAs of their own differences; the last layer has no period (its end is the tail's).
    """
    layers = t.shape[0]
    t = t.copy()
    for k in range(t.shape[1] - 2, 0, -1):  # a point a layer does not stamp (no scorer): the next one's time
        t[:, k] = np.where(np.isnan(t[:, k]), t[:, k + 1], t[:, k])
    flat = t.reshape(layers * t.shape[1], -1)
    nxt = np.vstack([flat[1:], np.full((1, flat.shape[1]), np.nan)])
    parts = np.nanmedian(nxt - flat, axis=1).reshape(layers, t.shape[1])
    period = np.full(layers, np.nan)
    period[:-1] = np.nanmedian(t[1:, 0] - t[:-1, 0], axis=1)
    entry = float(np.nanmedian(t[0, 0]))
    tail = float(end_us - np.nanmedian(t[-1, 0]))
    return entry, parts, period, tail


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--roles", action="store_true", help="the three parts by groups of 32 CTA roles")
    ap.add_argument("--config", default="/data/DeepSeek-V4.1-Flash/config.json")
    ap.add_argument("--target-layers", type=int, default=40)
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)  # (a median over no stamps is NaN: the last layer has no next one)
    kinds = {}
    try:
        cfg = json.load(open(a.config))
        cfg = cfg.get("text_config", cfg)
        for name, key in (("engram", "engram_layer_ids"), ("indexer", "index_source_layer_ids")):
            for layer in cfg.get(key, []):
                kinds[layer] = kinds.get(layer, "") + ("+" if layer in kinds else "") + name
    except OSError:
        print(f"(no {a.config}: the layers are not labelled)", file=sys.stderr)

    for path in a.files:
        recs = records(path)
        if not recs:
            print(f"{path}: no sampled step"); continue
        NL = a.target_layers
        tg, dr, totals = [], [], []
        for _, start, end, d0, d1, stamps in recs:
            t = since(stamps[:NL], start)
            tg.append(launch_profile(t, (end - start) * US))
            totals.append((end - start) * US)
            if stamps.shape[0] > NL and stamps[NL:].any():
                base = d0 if d0 else int(stamps[NL, 0][stamps[NL, 0] != 0].min())
                dr.append(launch_profile(since(stamps[NL:], base), (d1 - d0) * US if d0 else np.nan) + (bool(d0),))
        med = lambda xs: np.nanmedian(np.array(xs, dtype=np.float64), axis=0)  # noqa: E731
        entry, parts, period, tail = (med([r[i] for r in tg]) for i in range(4))
        print(f"== {path}: {len(recs)} sampled steps (steps {recs[0][0]} .. {recs[-1][0]}); microseconds")
        print(f"target launch {med(totals):8.1f} = entry {entry:6.1f} + layers 0..{NL - 2} {np.nansum(period):8.1f} + "
              f"last layer, head, sampling, verify {tail:6.1f}")
        names = NAMES[parts.shape[1]]
        print(f"{'layer':>5} {'kind':16} {'period':>8} " + " ".join(f"{n:>14}" for n in names))
        for layer in range(NL):
            print(f"{layer:5d} {kinds.get(layer, ''):16} {period[layer]:8.1f} " + " ".join(f"{x:14.1f}" for x in parts[layer]))
        if parts.shape[1] == 8:  # the selection runs on some CTAs only: the others wait for its picks in D
            print("indexer layers, from the layer's entry, over the CTAs (median / last): the scorer's start, its end, the selection's end")
            acc = {}
            for _, start, _, _, _, stamps in recs:
                t = since(stamps[:NL], start)
                for layer in range(NL):
                    if np.isfinite(t[layer, 1]).any():
                        rel = t[layer, 1:4] - np.nanmedian(t[layer, 0])
                        acc.setdefault(layer, []).append([f(rel[k]) for k in range(3) for f in (np.nanmedian, np.nanmax)])
            for layer in sorted(acc):
                v = med(acc[layer])
                print(f"  layer {layer:2d} {kinds.get(layer, ''):16}: score start {v[0]:6.1f} / {v[1]:6.1f}, score end {v[2]:6.1f} / {v[3]:6.1f}, "
                      f"selection end {v[4]:6.1f} / {v[5]:6.1f}  ({len(acc[layer])} steps)")
        print("by kind (mean of the layers' medians; the last layer is in the tail):")
        for kind in sorted({kinds.get(layer, "plain") for layer in range(NL - 1)}):
            idx = [layer for layer in range(NL - 1) if kinds.get(layer, "plain") == kind]
            print(f"  {kind:16} {len(idx):2d} layers: period {np.nanmean(period[idx]):7.1f}, parts "
                  + " / ".join(f"{np.nanmean(parts[idx, k]):6.1f}" for k in range(parts.shape[1]))
                  + f"; all {np.nansum(period[idx]):8.1f}")
        if a.roles:
            print("parts by CTA role group (a layer's mean over layers 0..NL-2 of each group's median; the last part runs to the next layer's entry):")
            acc = []
            for _, start, _, _, _, stamps in recs:
                t = since(stamps[:NL], start)
                flat = t.reshape(NL * t.shape[1], -1)
                d = (flat[1:] - flat[:-1])[: (NL - 1) * t.shape[1]].reshape(NL - 1, t.shape[1], -1)
                acc.append(np.nanmean(d, axis=0))  # [parts][CTAs]
            d = med(acc)
            for g in range(0, d.shape[1], 32):
                print(f"  roles {g:3d}..{g + 31:3d}: " + " / ".join(f"{np.nanmedian(d[k, g : g + 32]):6.1f}" for k in range(d.shape[0])))
        if dr:
            entry, parts, period, tail = (med([r[i] for r in dr]) for i in range(4))
            timed = dr[0][4]
            print(f"draft launch (the one before each sampled target launch): layers' periods "
                  + " / ".join(f"{x:6.1f}" for x in period[:-1])
                  + (f"; entry {entry:6.1f}, last layer, draft head, Markov {tail:6.1f}" if timed
                     else "; its entry and tail need VLLM_DSV41_MONO_GAP=1"))
            for layer in range(parts.shape[0]):
                print(f"  draft layer {layer}: parts " + " / ".join(f"{x:6.1f}" for x in parts[layer]))


if __name__ == "__main__":
    main()
