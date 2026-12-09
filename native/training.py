"""CPU float64 two-stage dense tanh regressor; one synchronous SGD update.

Training-time dropout is deterministic: the mask of every sample is derived
only from the training run identity, the training step and the sample
identity, via a fresh ``random.Random`` seeded from a length-prefixed SHA256
encoding. There is no shared RNG stream, so re-partitioning a batch,
re-ordering samples, re-running the same step or aborting a failing call can
never silently advance the random trajectory of any later computation.
Evaluation mode never draws randomness and is reported separately.
"""
import hashlib
import math
import random

DROPOUT_DOMAIN = 'adc007.dropout.v1'


def initialize(inputs=8, hidden=12, seed=7):
    if any(type(n) is not int or n <= 0 for n in (inputs, hidden)):
        raise ValueError('positive integer dimensions required')
    rng = random.Random(seed)
    return {'inputs': inputs, 'hidden': hidden,
            'values': [rng.uniform(-.2, .2) for _ in range(inputs*hidden + 2*hidden + 1)]}


def samples(count=129, inputs=8, seed=19):
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        x = [rng.uniform(-1, 1) for _ in range(inputs)]
        rows.append((i, x, math.sin(sum(x)/inputs)))
    return rows


def validate(p, data, lr):
    d, h = p['inputs'], p['hidden']
    if any(type(n) is not int or n <= 0 for n in (d, h)):
        raise ValueError('positive integer dimensions required')
    if len(p['values']) != d*h + 2*h + 1 or not all(map(math.isfinite, p['values'])):
        raise ValueError('invalid parameters')
    if not data or not math.isfinite(lr) or lr < 0:
        raise ValueError('invalid batch or learning rate')
    ids = set()
    for identity, x, y in data:
        if identity in ids or len(x) != d or not all(math.isfinite(v) for v in [*x, y]):
            raise ValueError('duplicate sample ID, shape mismatch or nonfinite sample')
        ids.add(identity)


def _validate_dropout(rate, run_id, step):
    if type(rate) is not float or not math.isfinite(rate) or not 0. <= rate < 1.:
        raise ValueError('dropout rate must be a finite float in [0, 1)')
    if type(run_id) is bool or not isinstance(run_id, (int, str)) \
            or (isinstance(run_id, str) and not run_id):
        raise ValueError('run_id must be a non-bool int or a non-empty string')
    if type(step) is bool or type(step) is not int or step < 0:
        raise ValueError('step must be a non-negative integer')


def _validate_identity(identity):
    if type(identity) is bool or not isinstance(identity, (int, str)) \
            or (isinstance(identity, str) and not identity):
        raise ValueError('sample identity must be a non-bool int or a non-empty string')


def _dropout_seed(run_id, step, identity, hidden):
    # Length-prefixed fields make the encoding injective; SHA256 turns the
    # payload into a stable 64-bit seed. No process-global randomness is used.
    parts = (DROPOUT_DOMAIN.encode('utf-8'), repr(run_id).encode('utf-8'),
             str(step).encode('utf-8'), repr(identity).encode('utf-8'),
             str(hidden).encode('utf-8'))
    payload = b''.join(len(part).to_bytes(4, 'big') + part for part in parts)
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big')


def dropout_mask(run_id, step, identity, hidden, rate):
    """Inverted-dropout mask bound to (run, step, sample), not call order."""
    _validate_dropout(rate, run_id, step)
    if type(hidden) is not int or hidden <= 0:
        raise ValueError('positive integer hidden width required')
    _validate_identity(identity)
    rng = random.Random(_dropout_seed(run_id, step, identity, hidden))
    keep = 1. - rate
    return [0. if rng.random() < rate else 1. / keep for _ in range(hidden)]


def _mask_for(run_id, step, identity, hidden, rate):
    # Rate zero needs no hashing and keeps the float path bit-identical.
    if rate == 0.:
        return [1.] * hidden
    return dropout_mask(run_id, step, identity, hidden, rate)


def _hidden_activations(w, d, h, x):
    return [math.tanh(sum(w[j*d+k] * x[k] for k in range(d)) + w[d*h+j]) for j in range(h)]


def _prediction(w, d, h, activations):
    return sum(w[d*h+h+j] * activations[j] for j in range(h)) + w[-1]


def checked_result(result):
    scalar_keys = ('loss', 'eval_loss')
    vector_keys = ('outputs', 'eval_outputs', 'gradients', 'parameters')
    if any(not math.isfinite(result[key]) for key in scalar_keys):
        raise ValueError('nonfinite training result: input magnitude or update overflow')
    if any(not math.isfinite(v) for key in vector_keys for v in result[key]):
        raise ValueError('nonfinite training result: input magnitude or update overflow')
    if any(not math.isfinite(v) for mask in result.get('dropout_masks', []) for v in mask):
        raise ValueError('nonfinite training result: input magnitude or update overflow')
    return result


def train_step(p, data, microbatch=16, lr=.03, *, dropout=0., run_id=0, step=0):
    if type(microbatch) is not int or microbatch <= 0:
        raise ValueError('positive integer microbatch required')
    # All validation happens before a single mask is drawn, so a rejected call
    # leaves no random state behind (there is no shared state to advance).
    _validate_dropout(dropout, run_id, step)
    validate(p, data, lr)
    d, h = p['inputs'], p['hidden']
    w = p['values']
    n = len(data)
    grad = [0.] * len(w)
    outputs, eval_outputs, masks_out = [], [], []
    loss = eval_loss = 0.
    partitions = []
    for begin in range(0, n, microbatch):
        chunk = data[begin:begin+microbatch]
        # Stage 0: materialize hidden activations only for this microbatch.
        partitions.append([identity for identity, _, _ in chunk])
        # Stage 1 and backward: all chunks use the same parameter version.
        for identity, x, target in chunk:
            a = _hidden_activations(w, d, h, x)
            mask = _mask_for(run_id, step, identity, h, dropout)
            masks_out.append(mask)
            masked = [a[j] * mask[j] for j in range(h)]
            pred = _prediction(w, d, h, masked)
            eval_pred = _prediction(w, d, h, a)
            outputs.append(pred)
            eval_outputs.append(eval_pred)
            residual = pred - target
            eval_residual = eval_pred - target
            loss += residual * residual / n
            eval_loss += eval_residual * eval_residual / n
            dy = 2 * residual / n
            grad[-1] += dy
            for j in range(h):
                grad[d*h+h+j] += dy * masked[j]
                dz = dy * w[d*h+h+j] * mask[j] * (1 - a[j]*a[j])
                grad[d*h+j] += dz
                for k in range(d):
                    grad[j*d+k] += dz * x[k]
    return checked_result({
        'loss': loss, 'outputs': outputs,
        'eval_outputs': eval_outputs, 'eval_loss': eval_loss,
        'gradients': grad,
        'parameters': [v - lr * g for v, g in zip(w, grad)],
        'sample_ids': [row[0] for row in data], 'microbatches': partitions,
        'dropout_masks': masks_out, 'dropout': dropout,
        'run_id': run_id, 'step': step,
    })


def evaluate(p, data):
    """Deterministic inference (no dropout, no RNG, no parameter update)."""
    validate(p, data, 0.)
    d, h = p['inputs'], p['hidden']
    w = p['values']
    n = len(data)
    outputs = []
    loss = 0.
    for _, x, target in data:
        pred = _prediction(w, d, h, _hidden_activations(w, d, h, x))
        outputs.append(pred)
        residual = pred - target
        loss += residual * residual / n
    if not math.isfinite(loss) or not all(map(math.isfinite, outputs)):
        raise ValueError('nonfinite evaluation result: input magnitude overflow')
    return {'loss': loss, 'outputs': outputs,
            'sample_ids': [row[0] for row in data]}


def reference_step(p, data, lr=.03, *, dropout=0., run_id=0, step=0):
    """Independent whole-batch scalar reference, columnwise gradient reduction."""
    _validate_dropout(dropout, run_id, step)
    validate(p, data, lr)
    d, h = p['inputs'], p['hidden']
    w = p['values']
    n = len(data)
    a, masks, masked, out = [], [], [], []
    for identity, x, _ in data:
        row = []
        for j in range(h):
            z = w[d*h+j]
            for k in range(d):
                z += x[k] * w[j*d+k]
            row.append(math.tanh(z))
        mask = _mask_for(run_id, step, identity, h, dropout)
        a.append(row)
        masks.append(mask)
        masked.append([row[j] * mask[j] for j in range(h)])
        out.append(math.fsum(masked[-1][j] * w[d*h+h+j] for j in range(h)) + w[-1])
    dy = [2 * (y - row[2]) / n for y, row in zip(out, data)]
    dz = [[dy[i] * w[d*h+h+j] * masks[i][j] * (1 - a[i][j] ** 2)
           for j in range(h)] for i in range(n)]
    grad = [math.fsum(dz[i][j] * data[i][1][k] for i in range(n))
            for j in range(h) for k in range(d)]
    grad += [math.fsum(dz[i][j] for i in range(n)) for j in range(h)]
    grad += [math.fsum(dy[i] * masked[i][j] for i in range(n)) for j in range(h)]
    grad += [math.fsum(dy)]
    return checked_result({
        'loss': math.fsum((pred - row[2]) ** 2 for pred, row in zip(out, data)) / n,
        'outputs': out, 'eval_outputs': out, 'eval_loss': 0.,
        'gradients': grad, 'parameters': [v - lr * g for v, g in zip(w, grad)],
        'dropout_masks': [], 'dropout': dropout,
        'run_id': run_id, 'step': step,
    })
