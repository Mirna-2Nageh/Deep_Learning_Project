import unittest

import torch
from PIL import Image

from src.models import MODEL_FACTORIES, create_model
from src.inference import predict, PREPROCESS


class ModelTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.manual_seed(42)

    def test_model_outputs(self):
        x = torch.randn(1, 3, 128, 128)

        for name in MODEL_FACTORIES:
            with self.subTest(model=name):
                model = create_model(name).eval()

                with torch.inference_mode():
                    logits = model(x)

                self.assertEqual(logits.shape, (1, 2))
                self.assertTrue(torch.isfinite(logits).all())

    def test_preprocessing(self):
        image = Image.new("RGB", (256, 256))

        tensor = PREPROCESS(image)

        self.assertEqual(tensor.shape, (3, 128, 128))
        self.assertTrue(torch.isfinite(tensor).all())

    def test_prediction_contract(self):
        image = Image.new("RGB", (256, 256))

        model = create_model("SimpleInception").eval()

        result = predict(model, image)

        self.assertIn(
            result["predicted_class"],
            ("NORMAL", "PNEUMONIA")
        )

        self.assertAlmostEqual(
            sum(result["model_scores"].values()),
            1.0,
            places=5,
        )

        self.assertIn("disclaimer", result)

    def test_invalid_model(self):
        with self.assertRaises(ValueError):
            create_model("unknown-model")


if __name__ == "__main__":
    unittest.main()
