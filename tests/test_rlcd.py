"""Check the sampled policy gradient against exact tiny categorical distributions."""
import itertools
import unittest
from unittest.mock import patch

import torch

from qwen_audio_jev.training import calibration_loss, rlcd_loss


class TestRLCD(unittest.TestCase):
    def test_exact_expected_gradient_including_leave_one_out_and_exploration(self):
        cases = [
            ("choice", [0.3, -0.7, 1.2, 20.0], "b", [0, 1, 0]),
            ("noul", [-0.7], 0.25, [0.75, 0.25]),
            ("score", [0.3, -0.7, 1.2, 20.0], 1.5, [0, 0.5, 0.5]),
        ]
        for task, values, target, distribution in cases:
            with self.subTest(task=task):
                labels = list("abc")
                k = len(distribution)
                actions = torch.tensor(list(itertools.product(range(k), repeat=3)))
                n = len(actions)
                logits = torch.tensor([values]).repeat(n, 1).requires_grad_()
                request = {"task": task, "criteria": labels, "streaming": True}
                p = (torch.cat((1-logits.sigmoid(), logits.sigmoid()), 1) if task == "noul"
                     else logits[:, :k].softmax(-1))
                delta = p - torch.tensor(distribution)
                exact = delta.square().sum(-1)
                if task == "score":
                    exact = exact + 0.25 * delta.cumsum(-1)[:, :-1].square().mean(-1)
                ref, = torch.autograd.grad(exact.sum(), logits)
                targets = [target] * n
                torch.testing.assert_close(calibration_loss(logits, request, targets), exact.mean())
                with patch("torch.multinomial", return_value=actions) as sample:
                    surrogate = rlcd_loss(logits, request, targets, samples=3, epsilon=0.2)
                sampled, = torch.autograd.grad(surrogate * n, logits)
                behavior = (0.8*p + 0.2/k).detach()
                torch.testing.assert_close(sample.call_args.args[0], behavior)
                mass = behavior.gather(1, actions).prod(-1)
                torch.testing.assert_close((sampled * mass[:, None]).sum(0), ref[0])

    def test_one_sampled_group_matches_literal_score_influence(self):
        logits = torch.tensor([[0.3, -0.7, 1.2]], requires_grad=True)
        request = {"task": "score", "criteria": list("abc")}
        actions = [2, 1, 2, 0]
        p = logits[0].softmax(0)
        weights = (p.detach() / (0.95 * p.detach() + 0.05 / 3)).tolist()
        kernel = lambda a, b: int(a == b) + 0.25 * sum(a <= h and b <= h for h in range(2))/2
        terms = []
        for r, a in enumerate(actions):
            others = [j for j in range(4) if j != r]
            w = lambda j: weights[actions[j]]
            correct = lambda j: kernel(actions[j], 1)
            influence = 2*correct(r) - 2/3*sum(w(s)*kernel(a, actions[s]) for s in others)
            base = 2/3*sum(w(s)*correct(s) for s in others) - 2/6*sum(
                w(s)*w(t)*kernel(actions[s], actions[t]) for s in others for t in others if s != t)
            terms.append(-w(r)*(influence-base)*p[a].log())
        with patch("torch.multinomial", return_value=torch.tensor([actions])):
            observed = rlcd_loss(logits, request, 1, samples=4)
        torch.testing.assert_close(observed, torch.stack(terms).mean())

    def test_masks_valid_classes_and_extreme_logits(self):
        request = {"task": "choice", "criteria": ["yes", "no"], "streaming": True}
        logits = torch.tensor([[0., 0., 99.], [900., -900., 80.]], requires_grad=True)
        for fn in (rlcd_loss, calibration_loss):
            loss = fn(logits, request, [None, "no"], [False, True])
            grad, = torch.autograd.grad(loss, logits)
            self.assertTrue(torch.isfinite(loss) and torch.isfinite(grad).all())
            self.assertTrue((grad[0] == 0).all() and (grad[:, 2] == 0).all())
            with self.assertRaises(ValueError):
                fn(logits, request, ["yes", "no"], [False, False])
        with self.assertRaises(ValueError):
            rlcd_loss(logits, request, ["yes", "no"], samples=2)
        with self.assertRaises(ValueError):
            rlcd_loss(logits, request, ["yes", "no"], epsilon=1.2)


if __name__ == "__main__":
    unittest.main()
