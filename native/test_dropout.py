import math
import unittest

from training import (dropout_mask, evaluate, initialize, reference_step,
                      samples, train_step)
from pipeline import train_pipeline_step


class DropoutMaskTests(unittest.TestCase):
    def test_mask_is_determined_by_identities_not_call_order(self):
        first = dropout_mask('run-A', 3, 42, 12, .25)
        # Repeated draws, interleaved with other draws, return identical masks.
        others = [dropout_mask('run-A', 3, i, 12, .25) for i in range(50) if i != 42]
        again = dropout_mask('run-A', 3, 42, 12, .25)
        self.assertEqual(first, again)
        self.assertTrue(all(isinstance(v, float) for v in first))
        self.assertNotIn(first, others)

    def test_length_prefixed_encoding_distinguishes_fields(self):
        # Integer 1 and string '1' must not share a seed, and every axis matters.
        m = dropout_mask(1, 0, 0, 40, .5)
        self.assertNotEqual(m, dropout_mask('1', 0, 0, 40, .5))
        self.assertNotEqual(m, dropout_mask(1, 1, 0, 40, .5))
        self.assertNotEqual(m, dropout_mask(1, 0, 1, 40, .5))
        self.assertEqual(m, dropout_mask(1, 0, 0, 40, .5))

    def test_inverted_dropout_scaling_and_keep_fraction(self):
        self.assertEqual(dropout_mask(0, 0, 0, 7, 0.), [1.] * 7)
        mask = dropout_mask(0, 0, 9, 2000, .5)
        kept = [v for v in mask if v != 0.]
        self.assertTrue(all(v == 2. for v in kept))
        self.assertAlmostEqual(len(kept) / 2000, .5, delta=.05)
        mask25 = dropout_mask(0, 0, 9, 2000, .25)
        kept25 = [v for v in mask25 if v != 0.]
        self.assertTrue(all(v == 1. / .75 for v in kept25))
        self.assertAlmostEqual(len(kept25) / 2000, .75, delta=.05)

    def test_invalid_mask_arguments_rejected(self):
        for bad_rate in (0, 1., -.1, float('nan'), float('inf'), .5):
            if bad_rate == .5:
                continue
            with self.assertRaises(ValueError):
                dropout_mask(0, 0, 0, 8, bad_rate)
        for bad_run in (True, '', 1.2, None):
            with self.assertRaises(ValueError):
                dropout_mask(bad_run, 0, 0, 8, .5)
        for bad_step in (-1, 1.0, True):
            with self.assertRaises(ValueError):
                dropout_mask(0, bad_step, 0, 8, .5)
        for bad_id in (True, '', 1.2):
            with self.assertRaises(ValueError):
                dropout_mask(0, 0, bad_id, 8, .5)
        for bad_hidden in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                dropout_mask(0, 0, 0, bad_hidden, .5)


class DropoutTrainingTests(unittest.TestCase):
    def setUp(self):
        self.p = initialize(3, 5, 7)
        self.data = samples(13, 3, 9)

    def test_rerun_same_step_is_bit_identical(self):
        a = train_step(self.p, self.data, 4, .03, dropout=.3, run_id='exp', step=2)
        b = train_step(self.p, self.data, 4, .03, dropout=.3, run_id='exp', step=2)
        for key in ('loss', 'eval_loss', 'outputs', 'eval_outputs', 'gradients',
                    'parameters', 'dropout_masks'):
            self.assertEqual(a[key], b[key])
        self.assertEqual(a['sample_ids'], b['sample_ids'])

    def test_partition_changes_keep_same_per_sample_choice(self):
        results = [train_step(self.p, self.data, size, .03, dropout=.4, run_id=7, step=1)
                   for size in (1, 2, 5, 13, 20)]
        base = results[0]
        base_outputs = dict(zip(base['sample_ids'], base['outputs']))
        base_eval = dict(zip(base['sample_ids'], base['eval_outputs']))
        base_masks = dict(zip(base['sample_ids'], base['dropout_masks']))
        for r in results[1:]:
            self.assertAlmostEqual(r['loss'], base['loss'], places=14)
            self.assertAlmostEqual(r['eval_loss'], base['eval_loss'], places=14)
            self.assertEqual(dict(zip(r['sample_ids'], r['outputs'])), base_outputs)
            self.assertEqual(dict(zip(r['sample_ids'], r['eval_outputs'])), base_eval)
            self.assertEqual(dict(zip(r['sample_ids'], r['dropout_masks'])), base_masks)
            for x, y in zip(r['gradients'], base['gradients']):
                self.assertAlmostEqual(x, y, places=13)
            for x, y in zip(r['parameters'], base['parameters']):
                self.assertAlmostEqual(x, y, places=13)

    def test_reordered_samples_keep_identity_bound_selection(self):
        forward = train_step(self.p, self.data, 3, .03, dropout=.35, run_id='r', step=4)
        shuffled = train_step(self.p, list(reversed(self.data)), 4, .03,
                              dropout=.35, run_id='r', step=4)
        self.assertEqual(dict(zip(forward['sample_ids'], forward['dropout_masks'])),
                         dict(zip(shuffled['sample_ids'], shuffled['dropout_masks'])))
        self.assertEqual(dict(zip(forward['sample_ids'], forward['outputs'])),
                         dict(zip(shuffled['sample_ids'], shuffled['outputs'])))
        self.assertEqual(dict(zip(forward['sample_ids'], forward['eval_outputs'])),
                         dict(zip(shuffled['sample_ids'], shuffled['eval_outputs'])))
        for x, y in zip(forward['gradients'], shuffled['gradients']):
            self.assertAlmostEqual(x, y, places=13)
        for x, y in zip(forward['parameters'], shuffled['parameters']):
            self.assertAlmostEqual(x, y, places=13)

    def test_skipped_steps_and_failures_never_advance_a_trajectory(self):
        # Jumping straight to step 5 must equal reaching it after earlier steps,
        # because there is no shared random stream to consume.
        direct = train_step(self.p, self.data, 4, .03, dropout=.3, run_id='z', step=5)
        for step in range(5):
            train_step(self.p, self.data, 4, .03, dropout=.3, run_id='z', step=step)
        walked = train_step(self.p, self.data, 4, .03, dropout=.3, run_id='z', step=5)
        self.assertEqual(direct['dropout_masks'], walked['dropout_masks'])
        self.assertEqual(direct['outputs'], walked['outputs'])

        before = train_step(self.p, self.data, 4, .03, dropout=.3, run_id='z', step=5)
        bad_calls = [
            lambda: train_step(self.p, self.data, 4, .03, dropout=1., run_id='z', step=5),
            lambda: train_step(self.p, self.data, 4, .03, dropout=.3, run_id='z', step=-1),
            lambda: train_step(self.p, self.data, 4, .03, dropout=.3, run_id='', step=5),
            lambda: train_step(self.p, [], 4, .03, dropout=.3, run_id='z', step=5),
            lambda: train_step(self.p, self.data + self.data, 4, .03,
                               dropout=.3, run_id='z', step=5),
        ]
        for bad in bad_calls:
            with self.assertRaises(ValueError):
                bad()
        after = train_step(self.p, self.data, 4, .03, dropout=.3, run_id='z', step=5)
        self.assertEqual(before['outputs'], after['outputs'])
        self.assertEqual(before['gradients'], after['gradients'])
        self.assertEqual(before['dropout_masks'], after['dropout_masks'])

    def test_subset_and_interleaved_calls_share_identity_choices(self):
        full = train_step(self.p, self.data, 13, .03, dropout=.4, run_id='q', step=0)
        left = train_step(self.p, self.data[:7], 3, .03, dropout=.4, run_id='q', step=0)
        right = train_step(self.p, self.data[7:], 2, .03, dropout=.4, run_id='q', step=0)
        merged = dict(zip(left['sample_ids'], left['dropout_masks']))
        merged.update(zip(right['sample_ids'], right['dropout_masks']))
        self.assertEqual(merged, dict(zip(full['sample_ids'], full['dropout_masks'])))
        merged_out = dict(zip(left['sample_ids'], left['outputs']))
        merged_out.update(zip(right['sample_ids'], right['outputs']))
        self.assertEqual(merged_out, dict(zip(full['sample_ids'], full['outputs'])))

    def test_train_and_eval_outputs_are_reported_separately(self):
        r = train_step(self.p, self.data, 4, .03, dropout=.5, run_id='e', step=0)
        ev = evaluate(self.p, self.data)
        self.assertEqual(r['eval_outputs'], ev['outputs'])
        self.assertAlmostEqual(r['eval_loss'], ev['loss'], places=14)
        # With units dropped the two reports genuinely differ.
        self.assertTrue(any(m == 0. for mask in r['dropout_masks'] for m in mask))
        self.assertNotEqual(r['outputs'], r['eval_outputs'])
        # Evaluation consumes no randomness: surrounding dropout calls cannot move it.
        train_step(self.p, self.data, 4, .03, dropout=.5, run_id='e', step=9)
        self.assertEqual(evaluate(self.p, self.data), ev)

    def test_dropout_gradient_matches_finite_difference(self):
        p = initialize(2, 3, 2)
        data = samples(5, 2, 1)
        r = train_step(p, data, 2, 0., dropout=.3, run_id='fd', step=6)
        h = 1e-6
        for i in range(len(p['values'])):
            plus = {**p, 'values': p['values'].copy()}
            minus = {**p, 'values': p['values'].copy()}
            plus['values'][i] += h
            minus['values'][i] -= h
            # Same run/step keeps the masks fixed across the perturbation.
            lp = train_step(plus, data, 2, 0., dropout=.3, run_id='fd', step=6)['loss']
            lm = train_step(minus, data, 2, 0., dropout=.3, run_id='fd', step=6)['loss']
            self.assertAlmostEqual(r['gradients'][i], (lp - lm) / (2 * h), places=7)

    def test_matches_independent_reference_with_dropout(self):
        r = train_step(self.p, self.data, 4, .03, dropout=.3, run_id='ref', step=2)
        ref = reference_step(self.p, self.data, .03, dropout=.3, run_id='ref', step=2)
        for x, y in zip(r['outputs'], ref['outputs']):
            self.assertAlmostEqual(x, y, places=13)
        self.assertAlmostEqual(r['loss'], ref['loss'], places=14)
        for x, y in zip(r['gradients'], ref['gradients']):
            self.assertAlmostEqual(x, y, places=12)
        for x, y in zip(r['parameters'], ref['parameters']):
            self.assertAlmostEqual(x, y, places=12)

    def test_hand_computed_dropout_forward_and_backward(self):
        # tanh(0)=0 so the hidden pre-activation is zero; only the output layer
        # and the masked paths survive, giving an exact oracle.
        p = {'inputs': 1, 'hidden': 2, 'values': [0., 0., 0., 0., 2., 4., 1.]}
        data = [(0, [3.], 0.), (1, [5.], 0.)]
        mask0 = dropout_mask('hc', 0, 0, 2, .5)
        mask1 = dropout_mask('hc', 0, 1, 2, .5)
        r = train_step(p, data, 1, .25, dropout=.5, run_id='hc', step=0)
        self.assertEqual(r['dropout_masks'], [mask0, mask1])
        m0, m1 = mask0, mask1
        pred0 = 1.  # bias only: tanh(0)=0
        pred1 = 1.
        self.assertEqual(r['outputs'], [pred0, pred1])
        self.assertEqual(r['eval_outputs'], [1., 1.])
        self.assertEqual(r['loss'], 1.)
        dy = 1.  # 2 * residual / n, residual=1, n=2
        # Output-weight grads use masked (zero) activations; bias grad accumulates.
        self.assertEqual(r['gradients'][-3:-1], [0., 0.])
        self.assertEqual(r['gradients'][-1], 2 * dy)
        # Hidden-bias grads: dy * V_j * mask_j * tanh'(0)=1.
        self.assertEqual(r['gradients'][2:4], [dy * 2 * m0[0] + dy * 2 * m1[0],
                                                dy * 4 * m0[1] + dy * 4 * m1[1]])
        # Input-weight grads additionally carry x.
        self.assertEqual(r['gradients'][0], 3 * dy * 2 * m0[0] + 5 * dy * 2 * m1[0])
        self.assertEqual(r['gradients'][1], 3 * dy * 4 * m0[1] + 5 * dy * 4 * m1[1])

    def test_pipeline_uses_identical_identity_masks_and_reports(self):
        for rate in (0., .3):
            a = train_step(self.p, self.data, 3, .03, dropout=rate, run_id='pp', step=2)
            b = train_pipeline_step(self.p, self.data, 3, .03,
                                    dropout=rate, run_id='pp', step=2)
            self.assertEqual(a['dropout_masks'], b['dropout_masks'])
            self.assertEqual(a['outputs'], b['outputs'])
            self.assertEqual(a['eval_outputs'], b['eval_outputs'])
            self.assertEqual(a['loss'], b['loss'])
            self.assertEqual(a['eval_loss'], b['eval_loss'])
            for x, y in zip(a['gradients'], b['gradients']):
                self.assertAlmostEqual(x, y, places=13)

    def test_multistep_trajectory_is_reproducible_on_restart(self):
        def drive():
            p = initialize(3, 5, 7)
            trajectory = []
            for step in range(20):
                r = train_step(p, self.data, 4, .03, dropout=.3, run_id='traj', step=step)
                trajectory.append((r['loss'], r['parameters'][:]))
                p = {**p, 'values': r['parameters']}
            return p, trajectory
        p1, t1 = drive()
        p2, t2 = drive()
        self.assertEqual(t1, t2)
        self.assertEqual(p1, p2)
        # Different run identity explores a different trajectory.
        p3 = initialize(3, 5, 7)
        other = []
        for step in range(20):
            r = train_step(p3, self.data, 4, .03, dropout=.3, run_id='other', step=step)
            other.append(r['loss'])
            p3 = {**p3, 'values': r['parameters']}
        self.assertNotEqual(other, [row[0] for row in t1])

    def test_zero_dropout_matches_deterministic_kernel(self):
        r = train_step(self.p, self.data, 4, .03, dropout=0., run_id='x', step=3)
        ref = reference_step(self.p, self.data, .03)
        self.assertEqual(r['outputs'], r['eval_outputs'])
        for x, y in zip(r['outputs'], ref['outputs']):
            self.assertAlmostEqual(x, y, places=13)
        self.assertTrue(all(set(m) == {1.} for m in r['dropout_masks']))


if __name__ == '__main__':
    unittest.main()
