"""Small forward/backward test with both real upstream models, no optimizer or saved checkpoints."""
import argparse
import torch
from model.weights import config_for, initialize, load_tokenizer
from model.model_vlm import DynamicAnyResProcessor
from dataset.encoding import prepare_turns
from dataset.vlm_dataset import assistant_markers, find_assistant_label_mask
from trainer.train import prepare_model, amp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    dev = parser.parse_args().device
    torch.manual_seed(42)
    tok = load_tokenizer()
    config = config_for(tok)
    model, _ = prepare_model(initialize(config), "1", dev)
    assert model.llm.lm_head.weight is model.get_input_embeddings().weight
    turns = [dict(role="user", content="<image>\nWhat is shown?"), dict(role="assistant", content="A blank square.")]
    seqs, _ = prepare_turns(tok, DynamicAnyResProcessor(), [turns], [(384, 384)], 640, True)
    ids = seqs[0]
    labels = find_assistant_label_mask(ids, max_len=640, **assistant_markers(tok))
    pixels = torch.zeros(1, 3, 384, 384, device=dev)
    with amp(dev):
        features = model.extract_vision_features(pixels)
        stats = model.vision_proj.calibrate_to_text_l2_norm(model.get_input_embeddings().weight, *features)
        print(stats)
        assert abs(stats["after_vis_l2"] / stats["target_text_l2"] - 1.) < 0.1
        result = model(torch.tensor([ids], device=dev), precomputed_vision_outputs=features,
                       labels=torch.tensor([labels], device=dev))
    result.loss.backward()
    grad = model.vision_proj.down_proj.weight.grad.norm()
    assert torch.isfinite(grad) and grad > 0
    assert all(p.grad is None for tower in (model.llm, model.vision_tower) for p in tower.parameters())
    print("Stage 1 loss", result.loss.item(), "projector gradient norm", grad.item())
    model.eval()
    x = tok.apply_chat_template([dict(role="user", content="中国的首都是哪里？")],
                                add_generation_prompt=True, enable_thinking=False, return_tensors="pt").to(dev)
    with amp(dev):
        text_ids = model.generate(x, max_new_tokens=8)
        baseline = model.llm.generate(x, max_new_tokens=8, attention_mask=torch.ones_like(x),
                                      do_sample=False, temperature=None, top_p=None, top_k=None)
        assert torch.equal(text_ids, baseline)
        print("Qwen3 text:", tok.decode(text_ids[0, x.shape[1]:]))
        prompt = torch.tensor([ids[:labels.index(next(v for v in labels if v != -100))]], device=dev)
        print("Image generation tensor", model.generate(prompt, pixels, max_new_tokens=2).shape)
    if dev.startswith("cuda"):
        print("Peak allocated GiB", torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    main()
