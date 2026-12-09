import io, unittest
from PIL import Image
from app import action_reasoning, app

class WebTests(unittest.TestCase):
    def test_action_reasoning_names_action_and_evidence(self):
        result = action_reasoning(0.0, 0.8, "keep", [{"name": "pedestrian_intent"}])
        self.assertEqual(result["action"], "Brake / slow down")
        self.assertIn("pedestrian intent", result["summary"])

    def image(self):
        b = io.BytesIO()
        Image.new("RGB", (32, 32)).save(b, "PNG")
        b.seek(0)
        return b

    def test_home_and_nine_frames(self):
        client = app.test_client()
        home_res = client.get("/")
        self.assertEqual(home_res.status_code, 200)
        home_html = home_res.get_data(as_text=True)
        self.assertIn("Steering MAE", home_html)
        self.assertIn("Brake MAE", home_html)
        self.assertIn("Lane Change Accuracy", home_html)
        self.assertIn("Directional Agreement", home_html)

        data = {"instruction": "proceed ahead clear"}
        data.update({f"image{i}": (self.image(), f"{i}.png") for i in range(1, 10)})
        response = client.post("/predict", data=data, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200)
        pred_html = response.get_data(as_text=True)
        self.assertIn("Steering MAE", pred_html)
        self.assertIn("Brake MAE", pred_html)
        self.assertIn("Predicted Steering", pred_html)
        self.assertIn("Predicted Brake", pred_html)
        self.assertIn("Comprehensive Model Performance", pred_html)

    def test_sample_frame_prediction(self):
        client = app.test_client()
        data = {"instruction": "slow down for pedestrian", "use_sample": "1"}
        response = client.post("/predict", data=data, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Inference Results Complete", html)
        self.assertIn("Steering MAE", html)
        self.assertIn("Brake MAE", html)
