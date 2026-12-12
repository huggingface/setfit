import os

import numpy as np
import onnxruntime
import pytest
import torch
from sentence_transformers.models import Normalize
from transformers import AutoTokenizer

from setfit import SetFitModel
from setfit.exporters.onnx import export_onnx


@pytest.mark.parametrize(
    "model_path, input_text",
    [
        ("lewtun/my-awesome-setfit-model", ["i loved the spiderman movie!", "pineapple on pizza is the worst 🤮"]),
        (
            "lewtun/setfit-ethos-multilabel-example",
            ["I'm a really hateful guy!", "I hate this one person in particular!"],
        ),
    ],
)
def test_export_onnx_sklearn_head(model_path, input_text):
    """Test that the exported `ONNX` model returns the same predictions as the original model."""
    model = SetFitModel.from_pretrained(model_path)

    # Export the sklearn based model
    output_path = "model.onnx"
    try:
        export_onnx(model.model_body, model.model_head, opset=12, output_path=output_path)

        # Check that the model was saved.
        assert output_path in os.listdir(), "Model not saved to output_path"

        # Run inference using the original model.
        pytorch_preds = model(input_text)

        # Run inference using the exported onnx model.
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        inputs = tokenizer(
            input_text,
            padding=True,
            truncation=True,
            return_attention_mask=True,
            return_token_type_ids=True,
            return_tensors="np",
        )
        # Map inputs to int64 from int32
        inputs = {key: value.astype("int64") for key, value in inputs.items()}

        session = onnxruntime.InferenceSession(output_path)

        onnx_preds = session.run(None, dict(inputs))[0]

        # Compare the results and ensure that we get the same predictions.
        assert np.array_equal(onnx_preds, pytorch_preds)

    finally:
        # Cleanup the model.
        os.remove(output_path)


@pytest.mark.parametrize("architecture, multitarget", [("bert", False), ("mpnet", True)])
def test_export_onnx_torch_head(tmp_path, architecture, multitarget):
    model = SetFitModel.from_pretrained(
        f"hf-internal-testing/tiny-random-{architecture}",
        use_differentiable_head=True,
        multi_target_strategy="multi-output" if multitarget else None,
        head_params={"out_features": 3},
        device="cpu",
    )
    model.model_body.max_seq_length = 16
    model.model_body.add_module("normalize", Normalize())
    # Include a probability of exactly 0.5 at the multi-label decision boundary.
    with torch.no_grad():
        model.model_head.linear.weight[0].zero_()
        model.model_head.linear.bias[0].zero_()

    output_path = tmp_path / "model.onnx"
    export_onnx(model.model_body, model.model_head, opset=17, output_path=str(output_path))
    session = onnxruntime.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    assert [output.name for output in session.get_outputs()] == ["logits", "probabilities", "label"]

    for texts in (["a short text"], ["a short text", "a different and longer sentence"]):
        inputs = model.model_body.tokenizer(texts, padding=True, truncation=True, max_length=16, return_tensors="np")
        logits, probabilities, labels = session.run(
            None, {name: values.astype("int64") for name, values in inputs.items()}
        )
        with torch.no_grad():
            expected_logits, _ = model.model_head(model.encode(texts))
        np.testing.assert_allclose(logits, expected_logits.numpy(), atol=1e-5)
        np.testing.assert_allclose(probabilities, model.predict_proba(texts, as_numpy=True), atol=1e-5)
        np.testing.assert_array_equal(labels, model.predict(texts, as_numpy=True, use_labels=False))
