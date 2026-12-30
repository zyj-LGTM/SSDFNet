"""Offline interface checks using synthetic images and untrained weights."""

import unittest

import torch

from ssdfnet import SSDFNet
from ssdfnet.losses import study_loss


class LossScheduleTests(unittest.TestCase):
    def test_study_weights(self):
        for epoch, deep, uncertainty in (
            (1, 0.0, 0.0),
            (20, 0.0, 0.0),
            (21, 0.05, 0.0),
            (25, 0.25, 0.0),
            (30, 0.25, 0.0),
            (31, 0.25, 0.01),
            (35, 0.25, 0.05),
            (100, 0.25, 0.05),
        ):
            with self.subTest(epoch=epoch):
                criterion = study_loss(epoch)
                self.assertEqual(criterion.max_pos_weight, 2.5)
                self.assertAlmostEqual(criterion.deep_supervision_weight, deep)
                self.assertAlmostEqual(criterion.uncertainty_weight, uncertainty)
        with self.assertRaises(ValueError):
            study_loss(0)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.model = SSDFNet().to(cls.device)

    def test_inference(self):
        self.model.eval()
        with torch.inference_mode():
            for h, w in ((32, 48), (256, 256)):
                with self.subTest(height=h, width=w):
                    x = torch.rand(1, 8, h, w, device=self.device)
                    logits = self.model(x)
                    self.assertEqual(tuple(logits.shape), (1, 1, h, w))
                    self.assertTrue(torch.isfinite(logits).all().item())

    def test_masked_loss_and_gradients(self):
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        x = torch.rand(1, 8, 64, 64, device=self.device)
        target = torch.zeros_like(x[:, :1])
        target[:, :, 16:48, 12:52] = 1
        valid = torch.ones_like(target)
        valid[:, :, :8, :] = 0
        logits, aux = self.model.forward_train(x)
        self.assertTrue({"deep_supervision", "edge_logits", "log_var"} <= aux.keys())
        criterion = study_loss(35).to(self.device)
        loss = criterion(logits, target, imgs=x, aux_dict=aux, valid_mask=valid)
        self.assertTrue(torch.isfinite(loss).item())
        with torch.no_grad():
            empty = criterion(logits, target, imgs=x, aux_dict=aux, valid_mask=valid * 0)
            self.assertEqual(empty.item(), 0.0)
            flipped = torch.where(valid.bool(), target, 1 - target)
            masked = criterion(logits, flipped, imgs=x, aux_dict=aux, valid_mask=valid)
            torch.testing.assert_close(masked, loss)
        loss.backward()
        self.assertIsNotNone(self.model.final.weight.grad)
        gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
        self.assertTrue(torch.stack([g.isfinite().all() for g in gradients]).all().item())
        self.assertGreater(self.model.final.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
