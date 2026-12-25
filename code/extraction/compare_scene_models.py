"""Compare Places365 with quantized CLIP on manually labelled indoor/outdoor images."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tokenizers import Tokenizer
from scipy import stats
from extend_features import load, read_image

PROMPTS = [
    "a photograph taken inside a room or building",
    "a photograph taken outside in an outdoor scene",
]
MEAN = np.array([.48145466, .4578275, .40821073], dtype=np.float32)
STD = np.array([.26862954, .26130258, .27577711], dtype=np.float32)


def embed(model, inputs, name):
    vector = model.run([name], inputs)[0]
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "images", "base", "reference", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    base = pd.read_csv(args.base, dtype={"id":str})
    reference = pd.read_csv(args.reference, dtype={"id":str}).dropna(subset=["outdoor"])
    sample = reference[["id","outdoor"]].merge(base[["id","scene_outdoor_score"]], on="id", validate="one_to_one")
    tokenizer = Tokenizer.from_file(str(args.models/"tokenizer.json"))
    tokenizer.enable_padding(pad_id=49407, pad_token="<|endoftext|>")
    encoded = tokenizer.encode_batch(PROMPTS)
    text = load(args.models/"text_model_quantized.onnx")
    inputs = dict(input_ids=np.array([item.ids for item in encoded], dtype=np.int64),
                  attention_mask=np.array([item.attention_mask for item in encoded], dtype=np.int64))
    vectors = embed(text, {i.name: inputs[i.name] for i in text.get_inputs()}, "text_embeds")
    vision = load(args.models/"vision_model_quantized.onnx")
    predicted = []
    for identifier in sample.id:
        original = Image.fromarray(read_image(args.images, identifier))
        crop = ImageOps.fit(original, (224,224), method=Image.Resampling.BICUBIC)
        pixels = ((np.asarray(crop,dtype=np.float32)/255 - MEAN)/STD).transpose(2,0,1)[None]
        image_vector = embed(vision, {"pixel_values":pixels}, "image_embeds")
        predicted.append((image_vector @ vectors.T).argmax())
    truth = sample.outdoor.eq(1).to_numpy()
    rows = []
    variants = [("Places365", sample.scene_outdoor_score.ge(.5).to_numpy()),
                ("CLIP ViT-B/32", np.array(predicted)==1)]
    for model, guess in variants:
        tp, fp, fn, tn = [int(x.sum()) for x in (truth&guess, ~truth&guess, truth&~guess, ~truth&~guess)]
        rows.append(dict(task="outdoor", model=model, n=len(truth), tp=tp, fp=fp, fn=fn, tn=tn,
                         f1=2*tp/(2*tp+fp+fn), balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2))
    table = pd.DataFrame(rows)
    table.to_csv(args.output, index=False)
    (name_a, guess_a), (name_b, guess_b) = variants
    first, second = guess_a == truth, guess_b == truth
    first_only = int((first & ~second).sum())
    second_only = int((~first & second).sum())
    discordant = first_only + second_only
    p = stats.binomtest(first_only, discordant, .5).pvalue if discordant else 1.0
    pd.DataFrame([dict(task="outdoor", model_a=name_a, model_b=name_b, n=len(truth),
                       a_correct_only=first_only, b_correct_only=second_only, p_exact=p)]).to_csv(
        args.output.with_name("scene_paired.csv"), index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
