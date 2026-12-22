"""Bounded CUDA execution graph for the released greedy decoder.

Reuse only model operations and allocation shapes. Recompute every prefix,
overwrite every input, and clear token and attention state after each batch.
"""

import torch


def _clear(decoder):
    decoder.mask.zero_()
    decoder.token.zero_()
    decoder.pos.zero_()
    decoder.pointer.zero_()
    decoder.out.zero_()
    for k, v in decoder.kvs:
        k.zero_()
        v.zero_()


@torch.inference_mode()
def decode(reader, encoded, prompts, cap):
    from fast_decode import SingleToken, prefill, pause_if_hot, fast_batch

    model = reader.model
    size = len(encoded)
    if size < 4 or size > 16 or cap > 192:
        return fast_batch(model, encoded, prompts, cap, context_size=model.context)
    pause_if_hot()
    tokens, cache, positions, mask, lengths = prefill(model, encoded, prompts)
    width = mask.size(1)
    if width + cap > min(512, model.context):
        del cache
        return fast_batch(model, encoded, prompts, cap, context_size=model.context)

    decoder = getattr(reader, "_greedy_graph", None)
    if decoder is None or decoder.b != size:
        # Avoid evicting the full-batch graph for a short final batch.
        keep = decoder is None or decoder.b < size
        if keep:
            reader._greedy_graph = None
            del decoder
        decoder = SingleToken(model, cache, tokens, positions, mask, min(512, model.context) - width)
        decoder.capture()
        if keep:
            reader._greedy_graph = decoder
    else:
        decoder.mask[:, 0, 0, :width].copy_(mask)
        decoder.pointer.fill_(width)
        decoder.token.copy_(tokens)
        decoder.pos.copy_(positions[:, :, -1:] + 1)
        for (k, v), layer in zip(decoder.kvs, cache.layers, strict=True):
            k[:, :, :width].copy_(layer.keys)
            v[:, :, :width].copy_(layer.values)
    del cache

    sequences = [[] for _ in lengths]
    flags = [None] * size
    try:
        for step in range(cap):
            if step:
                if step % 64 == 0:
                    pause_if_hot()
                tokens = decoder.next()
            for i, token in enumerate(tokens[:, 0].tolist()):
                if flags[i]:
                    continue
                if token == 2:
                    flags[i] = "end"
                    continue
                seq = sequences[i]
                seq.append(token)
                if (
                    len(seq) >= 160
                    and len(seq) % 32 == 0
                    and any(seq[-p * 8 :] == seq[-p:] * 8 for p in range(1, 25))
                ):
                    flags[i] = "loop"
                elif len(seq) == cap:
                    flags[i] = "limit"
            if all(flags):
                break
    finally:
        _clear(decoder)
    return [
        dict(
            raw=model.tok.decode(seq, skip_special_tokens=True).strip(),
            tokens=len(seq),
            prefix=lengths[i],
            stopped=flags[i],
            limit=cap,
            backend="grouped_static_greedy",
        )
        for i, seq in enumerate(sequences)
    ]
