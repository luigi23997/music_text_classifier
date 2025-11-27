import torch
import gradio as gr 

from typing import Dict
from transformers import pipeline


# Classifier function
def classifier(text: str) -> Dict[str, float]:
    m_classifier = pipeline(task = "text-classification",
                            model = "luigi23997/model",
                            batch_size = 32,
                            device = "cuda" if torch.cuda.is_available() else "cpu",
                            top_k = None # return all labels
                            )
    
    output = m_classifier(text)[0]

    output_dic = {}
    for item in output:
        output_dic[item["label"]] = item["score"]

    return output_dic

# Gradio interface
description = """
A text classifier to determine if a sentence is about music or not.

Fine-tuned from [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) on a [small dataset of music not-music text]

See [source code](https://github.com/luigi23997/music_text_classifier)
"""

demo = gr.Interface(
    fn = classifier,
    inputs = "text",
    outputs = gr.Label(num_top_classes=2),
    title = "Music or Not Music Text Classifier",
    description = description
)


# main 
if __name__ == "__main__":
    demo.launch()