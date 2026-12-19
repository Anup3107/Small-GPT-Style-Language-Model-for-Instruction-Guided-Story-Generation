import spaces
import torch
import torch.nn.functional as F
import gradio as gr
from tokenizers import Tokenizer
from model import GPT, BLOCK

tok = Tokenizer.from_file("tokenizer_v1.json")
EOT = tok.token_to_id("<|endoftext|>")

model = GPT()
ck = torch.load("shatakshi_sft.pt", map_location="cpu")
model.load_state_dict(ck["model"])
model.eval().to("cuda")

@spaces.GPU(duration=40)
def chat(message, max_new_tokens=220, temperature=0.7, top_k=40):
    prompt = f"### Instruction:\n{message.strip()[:500]}\n\n### Response:\n"
    ids = torch.tensor([tok.encode(prompt).ids], device="cuda")
    out = []
    with torch.no_grad():
        for _ in range(int(max_new_tokens)):
            logits = model(ids[:, -BLOCK:])[:, -1].float() / max(temperature, 1e-3)
            v, _ = torch.topk(logits, int(top_k))
            logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, -1), 1)
            if nxt.item() == EOT:
                break
            ids = torch.cat([ids, nxt], 1)
            out.append(nxt.item())
            yield tok.decode(out)

demo = gr.Interface(
    fn=chat,
    inputs=[
        gr.Textbox(label="Instruction", value="Write a short story about a dog named Max who finds a bone."),
        gr.Slider(32, 300, value=220, step=1, label="max_new_tokens"),
        gr.Slider(0.1, 1.5, value=0.7, label="temperature"),
        gr.Slider(5, 100, value=40, step=1, label="top_k"),
    ],
    outputs=gr.Textbox(label="Story", lines=12),
    api_name="chat",
    title="Shatakshi AI",
)
demo.queue().launch()