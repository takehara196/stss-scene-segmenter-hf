# STSS Scene Segmenter HF

GitHub profile pin for the Hugging Face model:

**[aehrm/stss-scene-segmenter](https://huggingface.co/aehrm/stss-scene-segmenter)**

## Overview

`aehrm/stss-scene-segmenter` is a Hugging Face model for scene segmentation in German narrative text.

The model predicts labels on sentence boundaries, including:

- `B-Scene`
- `B-Nonscene`
- `Scene`
- `Nonscene`

It is used in the LLpro literary language processing pipeline and is trained for the Shared Task on Scene Segmentation.

## Model

- Hugging Face model: [`aehrm/stss-scene-segmenter`](https://huggingface.co/aehrm/stss-scene-segmenter)
- Library: Transformers
- Framework: PyTorch
- Language: German
- Base family: BERT

## Usage

```python
import torch
from transformers import BertTokenizer, BertForTokenClassification

tokenizer = BertTokenizer.from_pretrained("aehrm/stss-scene-segmenter")
model = BertForTokenClassification.from_pretrained(
    "aehrm/stss-scene-segmenter",
    sep_token_id=tokenizer.sep_token_id
).eval()

sentences = [
    "Und so begann unser kleines Abenteuer auf Hoher See...",
    "Es war früh am Morgen, als wir in See stechen wollten.",
    "Das Wasser war still."
]

inputs = tokenizer(" [SEP] ".join(sentences), return_tensors="pt")

with torch.no_grad():
    logits = model(**inputs).logits

relevant_logits = logits[inputs.input_ids == tokenizer.sep_token_id]
predicted_ids = relevant_logits.argmax(axis=1).numpy()
predicted_labels = [model.config.id2label[x] for x in predicted_ids]

for label, sentence in zip(predicted_labels, sentences):
    print(label, sentence)
```

## Repository purpose

This repository is a lightweight GitHub pointer for profile pinning and discovery.

The model itself is hosted on Hugging Face:

https://huggingface.co/aehrm/stss-scene-segmenter

## Recommended GitHub repository settings

Repository name:

```text
stss-scene-segmenter-hf
```

Description:

```text
GitHub profile pin for the aehrm/stss-scene-segmenter Hugging Face model
```

Website:

```text
https://huggingface.co/aehrm/stss-scene-segmenter
```

## Citation

When using the model, cite the paper requested on the Hugging Face model card.

## License and attribution

This repository does not redistribute the model files.

For license, citation, and usage details, refer to the original Hugging Face model page:

https://huggingface.co/aehrm/stss-scene-segmenter
