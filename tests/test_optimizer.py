import copy
import math
import unittest
from unittest.mock import patch

import torch
from torch import nn

from fast_yho import FastYHO
from fast_yho.kernels import polar5, positive_delta, whiten


class FastYHOTests(unittest.TestCase):
    def test_auto_shared_inputs_split_and_resume(self):
        torch.manual_seed(37)
        auto = nn.ModuleList(nn.Linear(4, 4) for _ in range(3))
        independent = copy.deepcopy(auto)
        args = dict(lr=.01, refresh_every=2)
        opt = FastYHO(auto, **args)
        reference = FastYHO(list(independent), **args)
        for step in range(5):
            # At step 2 only the second microbatch changes V's input.
            # At step 3 Q has no gradient, splitting the former Q/K history.
            batches = [torch.randn(3, 4), torch.randn(5, 4)]
            for model, optimizer in ((auto, opt), (independent, reference)):
                optimizer.zero_grad()
                for j, x in enumerate(batches):
                    with optimizer.capture_inputs():
                        losses = [layer(x.clone() + 1 if step == 2 and j == 1 and i == 2 else x).sum()
                                  for i, layer in enumerate(model) if step != 3 or i != 0]
                    sum(losses).backward()
                if step == 0 and optimizer is opt:
                    self.assertEqual(len({id(v) for v in opt._pending.values()}), 1)
                    with patch("fast_yho.optimizer.whiten", wraps=whiten) as kernel:
                        opt.step()
                    self.assertEqual(kernel.call_count, 1)
                else:
                    optimizer.step()
            for a, b in zip(auto, independent):
                torch.testing.assert_close(a.weight, b.weight, atol=2e-6, rtol=1e-5)
            if step == 0:
                self.assertEqual(sum("factor" in s for s in opt.state.values()), 1)
                resumed = FastYHO(auto, **args)
                resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
                opt = resumed
            if step == 2:
                self.assertEqual([g["stats_owner"] for g in opt.param_groups], [0, 0, 2])
            if step == 3:
                self.assertEqual([g["stats_owner"] for g in opt.param_groups], [0, 1, 2])
            for i, layer in enumerate(independent):
                owner = opt.param_groups[i]["stats_owner"]
                torch.testing.assert_close(opt.state[auto[owner].weight]["gram"],
                                           reference.state[layer.weight]["gram"])

    def test_shared_input_identity_and_inplace_edits(self):
        layers = nn.ModuleList(nn.Linear(3, 2) for _ in range(4))
        opt = FastYHO(layers, lr=.01)
        x = torch.randn(2, 3)
        with opt.capture_inputs(), torch.no_grad():
            layers[0](x)
            layers[1](x)
            layers[2](x.clone())
            x.add_(1)
            layers[3](x)
        entries = [opt._pending[layer.weight] for layer in layers]
        self.assertIs(entries[0], entries[1])
        self.assertIsNot(entries[0], entries[2])
        self.assertIsNot(entries[0], entries[3])
        torch.testing.assert_close(entries[3][0], x.T @ x)

    def test_cross_attention_counts_grams_and_positive_delta_refreshes(self):
        torch.manual_seed(18)
        layers = nn.ModuleList(nn.Linear(4, 3) for _ in range(3))
        opt = FastYHO(layers, lr=.01, delta=.02, whitening_backend="ns", refresh_every=4)
        query, context = torch.randn(3, 4), torch.randn(7, 4)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
            with opt.capture_inputs():
                losses = [layer(x).sum() for layer, x in zip(layers, (query, context, context))]
        # Three biased Linear forwards use addmm. Only Gram collection uses mm.
        grams = sum(event.count for event in trace.key_averages() if event.key == "aten::mm")
        self.assertEqual(grams, 2)
        sum(losses).backward()
        with patch("fast_yho.optimizer.whiten", wraps=whiten) as kernel:
            opt.step()
        self.assertEqual(kernel.call_count, 2)
        self.assertEqual([g["stats_owner"] for g in opt.param_groups], [0, 1, 1])

    def test_model_discovery_and_exclusions(self):
        model = nn.Module()
        model.blocks = nn.ModuleList([nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 3))
                                      for _ in range(2)])
        model.head = nn.Linear(3, 3)
        model.embedding = nn.Embedding(3, 3)
        model.output = nn.Linear(3, 3)
        model.output.weight = model.embedding.weight
        model.frozen = nn.Linear(3, 3).requires_grad_(False)
        model.alias = model.blocks[1][0]
        opt = FastYHO(model, lr=.1, exclude=("blocks.0", "blocks.*.1"))
        self.assertEqual(opt.selected_layer_names, ("blocks.1.0",))
        retained = model.blocks[1][0]
        self.assertEqual(len(opt.param_groups), 1)
        self.assertIs(opt.param_groups[0]["params"][0], retained.weight)
        before = {p: p.detach().clone() for p in model.parameters()}
        x = torch.randn(4, 3)
        with opt.capture_inputs():
            result = model.head(retained(x) + model.alias(input=2*x))
        result.sum().backward()
        opt.step()
        torch.testing.assert_close(opt.state[retained.weight]["gram"],
                                   .02 * 5 * (x.T @ x) / 8)
        for p in model.parameters():
            self.assertEqual(torch.equal(before[p], p), p is not retained.weight)
        with self.assertRaisesRegex(ValueError, "No eligible"):
            FastYHO(model, lr=.1, exclude=("alias", "blocks.0", "blocks.*.1"))

    def test_muon_endpoint_matches_training_polynomial(self):
        torch.manual_seed(43)
        for height, width in ((4, 7), (7, 4), (5, 5)):
            g = torch.randn(height, width)
            x = g.bfloat16()
            if height > width:
                x = x.T
            x = x / (x.norm() + 1e-7)
            for _ in range(5):
                a = x @ x.T
                b = -4.7750 * a + (2.0315 * a) @ a
                x = 3.4445 * x + b @ x
            expected = x.T if height > width else x
            torch.testing.assert_close(polar5(g), expected.float(), rtol=0, atol=0)

    def test_fresh_whitening(self):
        x = torch.tensor([[1., 3.], [-2., 1.], [0., 4.]])
        gram = x.T @ x
        metric = .975 * gram / gram.norm() + .025 * torch.eye(2) / math.sqrt(2)
        for backend in ("cholesky", "ns"):
            factor = whiten(gram, 0.025, backend)
            torch.testing.assert_close(factor.T @ metric @ factor, torch.eye(2), atol=2e-6, rtol=0)

    def test_backend_and_both_averages(self):
        for backend in ("cholesky", "ns"):
            for delta in (0., .05):
                for interval in (1, 2):
                    torch.manual_seed(7)
                    layer = nn.Linear(5, 3, bias=False)
                    opt = FastYHO([layer], lr=.1, rms=.2, epsilon=.3, delta=delta,
                                  whitening_backend=backend, refresh_every=interval,
                                  momentum=.4, covariance_decay=.8)
                    gram = torch.zeros(5, 5)
                    velocity = torch.zeros_like(layer.weight)
                    for step in range(3):
                        x = torch.randn(9, 5)
                        opt.zero_grad()
                        with opt.capture_inputs():
                            loss = layer(x).square().mean()
                        loss.backward()
                        before = layer.weight.detach().clone()
                        gram = .8*gram + .2*(x.T @ x)/len(x)
                        velocity = .4*velocity + layer.weight.grad
                        signal = layer.weight.grad + .4*velocity
                        if step % interval == 0:
                            factor = whiten(gram, .3, backend)
                        opt.step()
                        state = opt.state[layer.weight]
                        torch.testing.assert_close(state["gram"], gram)
                        torch.testing.assert_close(state["momentum_buffer"], velocity)
                        torch.testing.assert_close(state["factor"], factor)
                        if delta:
                            weighted = signal.double() @ factor.double() @ factor.double().T
                            c = weighted @ signal.double().T
                            values, axes = torch.linalg.eigh(c)
                            target = ((axes * (values + delta**2*c.norm()).rsqrt()) @ axes.T) @ weighted
                        else:
                            target = polar5(signal @ factor) @ factor.T
                        applied = before - layer.weight.detach()
                        torch.testing.assert_close((applied/applied.norm()).double(),
                                                   (target/target.norm()).double(), atol=.008, rtol=.008)

    def test_old_checkpoint(self):
        for delta, backend, period in ((0., "cholesky", 32), (.02, "direct", 1)):
            opt = FastYHO([nn.Linear(4, 4)], lr=.01, delta=delta)
            old = opt.state_dict()
            del old["param_groups"][0]["whitening_backend"]
            old["param_groups"][0]["refresh_every"] = 32
            opt.load_state_dict(old)
            self.assertEqual(opt.param_groups[0]["whitening_backend"], backend)
            self.assertEqual(opt.param_groups[0]["refresh_every"], period)

    def test_positive_delta_against_dense_formula(self):
        for m, n in ((3, 5), (5, 3), (4, 4)):
            torch.manual_seed(18)
            x, g = torch.randn(n+6, n), torch.randn(2, m, n)
            cov = (x.T @ x)[None, :, :]
            eps, delta = .65, .02
            actual = positive_delta(g, cov, torch.tensor([0, 0]), eps, delta, "equal-fro")
            b = (1-eps) * cov[0].double() / cov[0].double().norm() + eps * torch.eye(n).double()/math.sqrt(n)
            weighted = g.double() @ (b/b.norm()).inverse()
            c = weighted @ g.double().mT
            values, axes = torch.linalg.eigh(c)
            ridge = delta**2 * torch.linalg.vector_norm(c, dim=(-2,-1))[:,None]
            exact = ((axes * (values+ridge).rsqrt()[:,None,:]) @ axes.mT) @ weighted
            exact /= torch.linalg.vector_norm(exact, dim=(-2,-1), keepdim=True)
            torch.testing.assert_close(actual.double(), exact, atol=.009, rtol=.009)

    def test_refresh_resume_microbatches_and_shared_input(self):
        for delta in (0., .02):
            torch.manual_seed(12)
            layers = nn.ModuleList([nn.Linear(5, 3, bias=False) for _ in range(2)])
            def make(modules):
                return FastYHO([tuple(modules)], lr=.1, rms=.2, delta=delta, refresh_every=2)
            opt = make(layers)
            def update(modules, optimizer, x):
                before = modules[0].weight.clone()
                optimizer.zero_grad()
                for chunk in x.split([2,5]):
                    with optimizer.capture_inputs():
                        loss = sum(mod(chunk).square().sum() for mod in modules)/7
                    loss.backward()
                optimizer.step()
                change = modules[0].weight - before
                self.assertAlmostEqual(change.square().mean().sqrt().item(), .02, places=6)
            x = torch.randn(7, 5)
            update(layers, opt, x)
            state = opt.state[layers[0].weight]
            torch.testing.assert_close(state["gram"], .02 * (x.T @ x)/7)
            if delta == 0:
                first = state["factor"].clone()
            clone = copy.deepcopy(layers)
            resumed = make(clone)
            resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
            for i in range(2):
                batch = torch.randn(7, 5)
                update(layers, opt, batch)
                update(clone, resumed, batch)
                for lhs, rhs in zip(layers, clone):
                    torch.testing.assert_close(lhs.weight, rhs.weight, rtol=0, atol=0)
                if delta == 0:
                    self.assertEqual(torch.equal(first, state["factor"]), i==0)


if __name__ == "__main__":
    unittest.main()
