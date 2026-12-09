"""Interleaved two-stage CPU training with one synchronous parameter update."""
import math

from training import checked_result, validate, _mask_for, _hidden_activations, _prediction, _validate_dropout


def train_pipeline_step(p, data, microbatch=16, lr=.03, *, dropout=0., run_id=0, step=0):
    if type(microbatch) is not int or microbatch <= 0:
        raise ValueError('positive integer microbatch required')
    # Validate before any mask is drawn: a rejected call cannot advance
    # anything because masks are derived per identity, not from a shared stream.
    _validate_dropout(dropout, run_id, step)
    validate(p, data, lr)
    d, h = p['inputs'], p['hidden']
    w = p['values']
    n = len(data)
    chunks = [data[i:i + microbatch] for i in range(0, n, microbatch)]
    grad = [0.] * len(w)
    outputs, eval_outputs, masks_out = [], [], []
    loss = eval_loss = 0.
    events = []
    pending = None
    max_inflight = 0

    def finish(index, chunk, stage0):
        nonlocal loss, eval_loss
        stage1 = []
        for (identity, _, target), (a, mask) in zip(chunk, stage0):
            masked = [a[j] * mask[j] for j in range(h)]
            pred = _prediction(w, d, h, masked)
            eval_pred = _prediction(w, d, h, a)
            outputs.append(pred)
            eval_outputs.append(eval_pred)
            residual = pred - target
            eval_residual = eval_pred - target
            loss += residual * residual / n
            eval_loss += eval_residual * eval_residual / n
            stage1.append((a, mask, 2 * residual / n))
        events.append({'microbatch': index, 'stage': 1, 'phase': 'forward', 'parameter_version': 0})
        for a, mask, dy in stage1:
            grad[-1] += dy
            for j in range(h):
                grad[d*h+h+j] += dy * a[j] * mask[j]
        events.append({'microbatch': index, 'stage': 1, 'phase': 'backward', 'parameter_version': 0})
        for (_, x, _), (a, mask, dy) in zip(chunk, stage1):
            for j in range(h):
                dz = dy * w[d*h+h+j] * mask[j] * (1 - a[j] * a[j])
                grad[d*h+j] += dz
                for k in range(d):
                    grad[j*d+k] += dz * x[k]
        events.append({'microbatch': index, 'stage': 0, 'phase': 'backward', 'parameter_version': 0})

    for index, chunk in enumerate(chunks):
        stage0 = []
        for identity, x, _ in chunk:
            a = _hidden_activations(w, d, h, x)
            mask = _mask_for(run_id, step, identity, h, dropout)
            stage0.append((a, mask))
            masks_out.append(mask)
        events.append({'microbatch': index, 'stage': 0, 'phase': 'forward', 'parameter_version': 0})
        max_inflight = max(max_inflight, 2 if pending is not None else 1)
        if pending is not None:
            finish(*pending)
        pending = (index, chunk, stage0)
    finish(*pending)
    return checked_result({
        'loss': loss, 'outputs': outputs,
        'eval_outputs': eval_outputs, 'eval_loss': eval_loss,
        'gradients': grad,
        'parameters': [v - lr * g for v, g in zip(w, grad)],
        'sample_ids': [row[0] for row in data],
        'microbatches': [[row[0] for row in chunk] for chunk in chunks],
        'events': events, 'max_inflight_microbatches': max_inflight,
        'dropout_masks': masks_out, 'dropout': dropout,
        'run_id': run_id, 'step': step,
    })
