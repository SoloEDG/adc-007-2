"""Write browser-readable evidence; timings and tracemalloc are separate runs."""
import argparse, hashlib, json, math, platform, statistics, time, tracemalloc
from pathlib import Path
from training import initialize, samples, train_step, reference_step, evaluate

parser = argparse.ArgumentParser()
parser.add_argument('--output', default='public/training-benchmark.json')
parser.add_argument('--samples', type=int, default=129)
parser.add_argument('--microbatch', type=int, default=16)
parser.add_argument('--repeat', type=int, default=7)
parser.add_argument('--dropout', type=float, default=0.)
parser.add_argument('--run-id', default='0')
parser.add_argument('--step', type=int, default=0)
args = parser.parse_args()
if args.repeat < 3:
    parser.error('at least three repetitions required')
run_id = int(args.run_id) if args.run_id.isdigit() else args.run_id
p = initialize()
data = samples(args.samples)
train_step(p, data, args.microbatch, dropout=args.dropout, run_id=run_id, step=args.step)
times = []
for _ in range(args.repeat):
    start = time.perf_counter_ns()
    result = train_step(p, data, args.microbatch, dropout=args.dropout, run_id=run_id, step=args.step)
    times.append((time.perf_counter_ns() - start) / 1e6)
peaks = []
for _ in range(args.repeat):
    tracemalloc.start()
    measured = train_step(p, data, args.microbatch, dropout=args.dropout, run_id=run_id, step=args.step)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peaks.append(peak)
ref = reference_step(p, data, dropout=args.dropout, run_id=run_id, step=args.step)
eval_report = evaluate(p, data)
errors = {k: max(abs(a-b) for a, b in zip(result[k], ref[k]))
          for k in ('outputs', 'gradients', 'parameters')}
report = {'schema': 2,
 'engine': 'Python standard library CPU float64, dense tanh + linear, synchronous SGD, identity-derived inverted dropout',
 'environment': {'python': platform.python_version(), 'platform': platform.platform(), 'machine': platform.machine()},
 'workload': {'samples': args.samples, 'inputs': 8, 'hidden': 12, 'microbatch': args.microbatch,
              'seed_parameters': 7, 'seed_samples': 19, 'learning_rate': .03,
              'dropout': args.dropout, 'run_id': run_id, 'step': args.step,
              'dropout_note': 'each mask is a function of (run_id, step, sample_id); no shared RNG stream'},
 'measurement': {'wall_ms': times, 'median_wall_ms': statistics.median(times),
                 'python_traced_peak_bytes': max(peaks),
                 'python_traced_peak_samples_bytes': peaks,
                 'memory_scope': 'Python allocations of one train_step including returned outputs and masks; excludes interpreter, input and initial parameters; measured separately from wall clock'},
 'reference_max_abs_error': errors, 'loss_abs_error': abs(result['loss'] - ref['loss']),
 'evaluation': eval_report,
 'initial_parameters': p['values'], 'result': result,
 'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                   for name in ('training.py', 'benchmark.py')}}
if not all(math.isfinite(v) for v in [*errors.values(), report['loss_abs_error']]) \
        or max(errors.values()) > 1e-12 or report['loss_abs_error'] > 1e-12:
    raise RuntimeError('reference mismatch')
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print(json.dumps({k: v for k, v in report.items() if k not in ('result', 'initial_parameters')}, indent=2))
