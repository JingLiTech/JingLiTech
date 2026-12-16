import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F


def compute_vlm_dpo_loss(
    policy_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    loss_mask: torch.Tensor,
    valid: torch.Tensor,
    beta: float = 0.15,
    nll_loss_coef: float = 0.05,
    length_norm: bool = False,
    window_counts=None,
    return_metrics=True,
):
    """Separated raw sum S(y) vs preference score S_pref(y) (fixes double normalization!).
    Inputs have shape [2*B, L-1] where [:B] is chosen and [B:] is rejected.
    """
    mask_f = loss_mask.float()
    tok_counts = mask_f.sum(dim=1)  # [2*B]

    # 1. Un-averaged sequence log-likelihood sum S(y)
    s_pol_raw = (policy_logps * mask_f).sum(dim=1)
    s_ref_raw = (ref_logps * mask_f).sum(dim=1)

    # 2. Preference score S_pref(y): optionally normalized by N_y ONLY for DPO comparison
    if length_norm:
        denom = tok_counts.clamp_min(1.0)
        s_pol_pref = s_pol_raw / denom
        s_ref_pref = s_ref_raw / denom
    else:
        s_pol_pref = s_pol_raw
        s_ref_pref = s_ref_raw

    half = s_pol_raw.size(0) // 2
    ch_pol_pref, rj_pol_pref = s_pol_pref[:half], s_pol_pref[half:]
    ch_ref_pref, rj_ref_pref = s_ref_pref[:half], s_ref_pref[half:]

    ch_rewards = beta * (ch_pol_pref - ch_ref_pref)
    rj_rewards = beta * (rj_pol_pref - rj_ref_pref)
    margin = ch_rewards - rj_rewards
    per_pair_dpo = -F.logsigmoid(margin)

    w = valid.float()
    n_valid = w.sum()
    dpo_sum = (per_pair_dpo * w).sum()
    nll_sum = -(s_pol_raw[:half] * w).sum()
    pair_count = n_valid.clamp_min(1.0)
    chosen_count = (tok_counts[:half] * w).sum().clamp_min(1.0)
    pairs, chosen_tokens = window_counts if window_counts is not None else (pair_count, chosen_count)
    total_loss = dpo_sum / pairs + nll_loss_coef * nll_sum / chosen_tokens
    if not return_metrics:
        return total_loss, {}

    dpo_loss = dpo_sum / pair_count
    nll_loss = nll_sum / chosen_count
    pref_acc = ((margin > 0).float() * w).sum() / pair_count
    mean_margin = (margin * w).sum() / pair_count
    metrics = {
        "dpo_loss": float(dpo_loss.detach().item()),
        "nll_loss": float(nll_loss.detach().item()),
        "pref_acc": float(pref_acc.detach().item()),
        "reward_margin": float(mean_margin.detach().item()),
        "n_valid": int(n_valid.item()),
        "margin_vec": margin.detach(),
    }
    return total_loss, metrics


def duplicate_vision_for_chosen_and_rejected(h_mid, h_final, shared_tile_slots):
    """Since batch concatenates [chosen_0..B-1, rejected_0..B-1] and both sides share identical images,
    duplicating the precomputed vision features along dim=0 avoids re-running the 304M VisionTower!
    """
    if h_mid is None or h_final is None:
        return None, None
    dup_mid = torch.cat([h_mid, h_mid], dim=0)
    dup_fin = torch.cat([h_final, h_final], dim=0)
    dup_slots = torch.cat([shared_tile_slots, shared_tile_slots], dim=0) if shared_tile_slots is not None else None
    return (dup_mid, dup_fin), dup_slots


def dpo_step(model, reference, batch, args, window_counts=None, return_metrics=True):
    """Image features shared by both answers and both models. Only the policy tracks gradients."""
    ids = torch.cat((batch["chosen_input_ids"], batch["rejected_input_ids"]))
    mask = torch.cat((batch["chosen_loss_mask"], batch["rejected_loss_mask"]))
    labels = ids.masked_fill(mask == 0, -100)
    pixels = batch["shared_pixel_values"]
    features = slots = None
    with torch.no_grad():
        if pixels is not None:
            mid, final = model.extract_vision_features(pixels)
            features, slots = duplicate_vision_for_chosen_and_rejected(mid, final, batch["shared_tile_slots"])
        kwargs = dict(input_ids=ids, labels=labels, precomputed_vision_outputs=features,
                      tile_slots=slots, chunk_size=args.chunk_size, image_token_count=batch.get("image_token_count"))
        ref = reference(**kwargs).token_logps
    policy = model(**kwargs).token_logps
    return compute_vlm_dpo_loss(policy, ref, mask[:, 1:], batch["valid"], args.beta,
                                args.nll_loss_coef, args.length_norm, window_counts, return_metrics)


if __name__ == "__main__":
    from trainer.train import main
    main("3")
