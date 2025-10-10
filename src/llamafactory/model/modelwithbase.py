import torch
import torch.nn as nn

class ModelWithBase(nn.Module):
    def __init__(self, trainable_model, frozen_base_model):
        super().__init__()
        self.trainable_model = trainable_model
        self.base_model = frozen_base_model

    def forward(self, **inputs):
        outputs_ft = self.trainable_model(**inputs, output_hidden_states=True)
        with torch.no_grad():
            outputs_base = self.base_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask", None),
                output_hidden_states=True,
            )
        return {
            "outputs_ft": outputs_ft,
            "outputs_base": outputs_base,
        }

    @property
    def config(self):
        return self.trainable_model.config

    def generate(self, *args, **kwargs):
        return self.trainable_model.generate(*args, **kwargs)

    def save_pretrained(self, *args, **kwargs):
        return self.trainable_model.save_pretrained(*args, **kwargs)
