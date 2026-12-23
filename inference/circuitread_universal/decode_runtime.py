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


def _pair_syntax(tok, prompts):
    """Force only structural tokens while the model chooses both field contents."""
    if not prompts or not all('"task":"component_value"' in p for p in prompts):
        return None
    pieces = ('","', 'value', '":"', '"}', '",', '"]')
    ids = [tok.convert_tokens_to_ids(p) for p in pieces]
    if any(i is None or tok.convert_ids_to_tokens(i)!=p for i,p in zip(ids,pieces)):
        return None
    comma, key, colon, close, array, bracket = ids
    def constrain(seq, token):
        if not seq:
            return token
        if seq[-1]==close:
            return 2
        if comma not in seq:
            return token
        offset = len(seq)-seq.index(comma)
        if offset==1:
            return key
        if offset==2:
            return colon
        if token in (comma, array, bracket):
            return close
        return token
    return constrain


@torch.inference_mode()
def decode(reader, encoded, prompts, cap):
    from fast_decode import SingleToken, prefill, pause_if_hot, fast_batch

    model = reader.model
    size = len(encoded)
    syntax = _pair_syntax(model.tok, prompts)
    if (size < 4 and syntax is None) or size > 16 or cap > 192:
        return fast_batch(model, encoded, prompts, cap, context_size=model.context)
    pause_if_hot()
    tokens, cache, positions, mask, lengths = prefill(model, encoded, prompts)
    width = mask.size(1)
    capacity = min(512, model.context)
    if syntax is not None:
        capacity = min(model.context, max(capacity, width+cap))
    if width + cap > capacity:
        del cache
        return fast_batch(model, encoded, prompts, cap, context_size=model.context)

    decoder = getattr(reader, "_greedy_graph", None)
    if decoder is None or decoder.b != size or decoder.max_len < capacity:
        # Avoid evicting the full-batch graph for a short final batch.
        keep = capacity<=512 and (decoder is None or decoder.b < size)
        if keep:
            reader._greedy_graph = None
            del decoder
        decoder = SingleToken(model, cache, tokens, positions, mask, capacity - width)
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
                if syntax is not None and step:
                    allowed = syntax(sequences[i], token)
                    if allowed != token:
                        decoder.token[i, 0] = allowed
                        token = allowed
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
