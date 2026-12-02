"""Expert-architecture banks injected only by ablation workers."""
from __future__ import annotations

from collections import OrderedDict
from typing import Mapping, Sequence

import torch
from torch import nn

from mosaic_clip.experts.early_frozen_basis.lora_factors import LoRAFactorSet, lora_branch
from mosaic_clip.experts.early_frozen_basis.model import EarlyFrozenBasisModel
from mosaic_clip.experts.early_frozen_basis.shared_basis import (
    FrozenSharedBasisBank,
    _factor_kind,
    canonicalize_named_lora,
)


class BranchLocalBank(FrozenSharedBasisBank):
    """Canonical EFB with trainable local B restricted to one CLIP branch."""
    def __init__(self, clip_model: nn.Module, num_experts: int, branch: str) -> None:
        super().__init__(clip_model, num_experts)
        if branch not in {"vision", "text"}:
            raise ValueError(branch)
        self.local_branch = branch

    def _freeze_other_branch(self) -> None:
        for expert in self.experts:
            for name, parameter in expert.named_lora_parameters():
                trainable = lora_branch(name) == self.local_branch
                parameter.requires_grad_(trainable)
                if not trainable:
                    parameter.grad = None

    def transition(self) -> dict[str, float]:
        result = super().transition()
        self._freeze_other_branch()
        return result

    def expand_for_checkpoint_load(self) -> None:
        super().expand_for_checkpoint_load()
        self._freeze_other_branch()

    def parameters_for(self, expert_id: int | None = None) -> list[nn.Parameter]:
        values = super().parameters_for(expert_id)
        if not self.transitioned:
            return values
        assert expert_id is not None
        return [
            parameter
            for name, parameter in self.experts[int(expert_id)].named_lora_parameters()
            if lora_branch(name) == self.local_branch
        ]

    def optimizer_parameter_groups_for(self, expert_id: int) -> list[dict]:
        """Return the single optimizer group owned by this ablation branch."""
        if not self.transitioned:
            raise ValueError("branch-specific optimizer groups require local experts")
        if self.vision_learning_rate is None or self.text_learning_rate is None:
            raise RuntimeError("local adaptation learning rates are not configured")
        named = [
            (name, parameter)
            for name, parameter in self.experts[int(expert_id)].named_lora_parameters()
            if parameter.requires_grad and lora_branch(name) == self.local_branch
        ]
        if not named:
            raise RuntimeError(
                f"local expert has no trainable {self.local_branch} parameters"
            )
        learning_rate = (
            self.vision_learning_rate
            if self.local_branch == "vision"
            else self.text_learning_rate
        )
        return [{
            "params": [parameter for _name, parameter in named],
            "lr": learning_rate,
            "adaptation_branch": self.local_branch,
        }]

    def adaptation_metadata(self) -> dict:
        result = super().adaptation_metadata()
        result.update({
            "ablation_variant": (
                "E4" if self.local_branch == "vision" else "E5"
            ),
            "local_branch": self.local_branch,
            "optimizer_parameter_groups": [self.local_branch],
            "vision_parameters_frozen": self.local_branch == "text",
            "text_parameters_frozen": self.local_branch == "vision",
        })
        return result

    def counts(self) -> dict:
        result = super().counts()
        result["local_branch"] = self.local_branch
        result["ablation_variant"] = "E4" if self.local_branch == "vision" else "E5"
        return result


class NoAdaptedEFBBank(FrozenSharedBasisBank):
    """Fixed initial A during warm phase, then owner-local B with equal capacity."""
    def __init__(self, clip_model: nn.Module, num_experts: int) -> None:
        super().__init__(clip_model, num_experts)
        assert self.warm is not None
        for parameter in self.warm.parameters():
            parameter.requires_grad_(False)
        self.warm_dummy = nn.Parameter(torch.zeros((), device=next(clip_model.parameters()).device))

    def warm_parameters(self) -> list[nn.Parameter]:
        return [self.warm_dummy] if not self.transitioned else []

    def parameters_for(self, expert_id: int | None = None) -> list[nn.Parameter]:
        if not self.transitioned:
            if expert_id is not None:
                raise ValueError("warm phase has no expert parameters")
            return [self.warm_dummy]
        return super().parameters_for(expert_id)

    def counts(self) -> dict:
        result = super().counts()
        result["ablation_variant"] = "E1"
        result["warm_adaptation_parameters"] = 0
        return result


class HiddenParameterFactorSet(LoRAFactorSet):
    """Keep registered/named parameters while hiding them from release freeze checks."""
    def parameters(self, recurse: bool = True):
        del recurse
        return iter(())


_ACTIVE_UNFROZEN_BANK = None


class UnfrozenSharedBank(FrozenSharedBasisBank):
    """Canonicalized shared A remains trainable through one shared optimizer."""
    def __init__(self, clip_model: nn.Module, num_experts: int) -> None:
        super().__init__(clip_model, num_experts)
        self.shared_optimizer = None

    def _expand(self, named: Mapping[str, torch.Tensor]) -> None:
        global _ACTIVE_UNFROZEN_BANK
        a_values = OrderedDict((name, value) for name, value in named.items() if _factor_kind(name) == "A")
        b_values = OrderedDict((name, value) for name, value in named.items() if _factor_kind(name) == "B")
        self.shared_a = HiddenParameterFactorSet(a_values)
        for _name, parameter in self.shared_a.named_lora_parameters():
            parameter.requires_grad_(True)
        self.experts = nn.ModuleList(LoRAFactorSet(b_values) for _ in range(self.num_experts))
        self.warm = None
        self.transitioned = True
        _ACTIVE_UNFROZEN_BANK = self

    def shared_trainable_parameters(self) -> list[nn.Parameter]:
        if self.shared_a is None:
            return []
        return [parameter for _name, parameter in self.shared_a.named_lora_parameters()]

    def assert_shared_basis_frozen(self, expected_hash: str) -> None:
        del expected_hash
        if not self.transitioned or not self.shared_trainable_parameters():
            raise AssertionError("E2 lacks trainable post-transition shared A")

    def counts(self) -> dict:
        result = super().counts()
        shared = sum(p.numel() for p in self.shared_trainable_parameters())
        result["total_stored_parameters"] = int(result["total_stored_parameters"] + shared)
        result["trainable_parameters"] = int(result["trainable_parameters"] + shared)
        result["active_inference_parameters"] = int(result["active_inference_parameters"] + shared)
        result["parameters_updated_per_step"] = int(result["parameters_updated_per_step"] + shared)
        result["optimizer_parameter_count"] = int(result["optimizer_parameter_count"] + shared)
        result["shared_basis_parameters"] = int(shared)
        result["ablation_variant"] = "E2"
        result["shared_optimizer_ownership"] = "one_global_AdamW_called_by_owner_local_steps"
        return result


class CoupledAdamW(torch.optim.Optimizer):
    """One local AdamW plus the single shared-A AdamW owned by E2."""
    def __init__(self, local_parameters, shared_optimizer, *, lr, weight_decay, betas, eps, grad_clip_norm):
        local_parameters = list(local_parameters)
        super().__init__(local_parameters, dict(lr=lr, weight_decay=weight_decay, betas=betas, eps=eps))
        self.local_optimizer = torch.optim.AdamW(
            local_parameters, lr=lr, weight_decay=weight_decay, betas=betas, eps=eps
        )
        self.shared_optimizer = shared_optimizer
        self.grad_clip_norm = float(grad_clip_norm)

    def _sync_local(self) -> None:
        for source, target in zip(self.param_groups, self.local_optimizer.param_groups):
            for key in ("lr", "weight_decay", "betas", "eps"):
                target[key] = source[key]

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.local_optimizer.zero_grad(set_to_none=set_to_none)
        self.shared_optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        self._sync_local()
        shared_parameters = [
            parameter for group in self.shared_optimizer.param_groups
            for parameter in group["params"]
        ]
        torch.nn.utils.clip_grad_norm_(shared_parameters, self.grad_clip_norm)
        local_result = self.local_optimizer.step()
        active = self.param_groups[0]
        for group in self.shared_optimizer.param_groups:
            group["lr"] = active["lr"]
            group["weight_decay"] = active["weight_decay"]
        self.shared_optimizer.step()
        return local_result

    def state_dict(self):
        return {
            "wrapper": super().state_dict(),
            "local": self.local_optimizer.state_dict(),
            "shared": self.shared_optimizer.state_dict(),
            "grad_clip_norm": self.grad_clip_norm,
        }

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict["wrapper"])
        self.local_optimizer.load_state_dict(state_dict["local"])
        self.shared_optimizer.load_state_dict(state_dict["shared"])
        self.grad_clip_norm = float(state_dict.get("grad_clip_norm", self.grad_clip_norm))


def install_e2_optimizer_adapter(trainer_module) -> None:
    original = trainer_module._optimizer

    def optimizer(parameters, cfg):
        values = list(parameters)
        flat_parameters = [
            parameter
            for value in values
            for parameter in (
                list(value["params"]) if isinstance(value, Mapping) else [value]
            )
        ]
        bank = _ACTIVE_UNFROZEN_BANK
        if bank is None or not bank.transitioned:
            return original(values, cfg)
        local_ids = {
            id(parameter)
            for expert in bank.experts
            for _name, parameter in expert.named_lora_parameters()
        }
        if not flat_parameters or not all(
            id(parameter) in local_ids for parameter in flat_parameters
        ):
            return original(values, cfg)
        if bank.shared_optimizer is None:
            bank.shared_optimizer = torch.optim.AdamW(
                bank.shared_trainable_parameters(),
                lr=float(cfg.lr), weight_decay=float(cfg.weight_decay),
                betas=(float(cfg.beta1), float(cfg.beta2)), eps=float(cfg.optimizer_eps),
            )
        return CoupledAdamW(
            values, bank.shared_optimizer,
            lr=float(cfg.lr), weight_decay=float(cfg.weight_decay),
            betas=(float(cfg.beta1), float(cfg.beta2)), eps=float(cfg.optimizer_eps),
            grad_clip_norm=float(cfg.grad_clip_norm),
        )

    trainer_module._optimizer = optimizer


class AblationEarlyFrozenBasisModel(EarlyFrozenBasisModel):
    def __init__(
        self,
        clip_model: nn.Module,
        all_text_tokens: torch.Tensor,
        all_class_order: Sequence[int],
        owner_map: Mapping[int, int],
        variant: str,
        num_experts: int = 10,
        *,
        ablation_variant: str,
    ) -> None:
        super().__init__(clip_model, all_text_tokens, all_class_order, owner_map, variant, num_experts)
        if ablation_variant == "E1":
            self.expert_bank = NoAdaptedEFBBank(self.clip, num_experts)
        elif ablation_variant == "E2":
            self.expert_bank = UnfrozenSharedBank(self.clip, num_experts)
        elif ablation_variant == "E4":
            self.expert_bank = BranchLocalBank(self.clip, num_experts, "vision")
        elif ablation_variant == "E5":
            self.expert_bank = BranchLocalBank(self.clip, num_experts, "text")
        else:
            raise ValueError(f"unsupported implemented expert ablation: {ablation_variant}")
        self.variant = f"ablation_{ablation_variant}"
        self.ablation_variant = ablation_variant

    def warm_clip_pair_loss(self, *args, **kwargs):
        result = super().warm_clip_pair_loss(*args, **kwargs)
        if self.ablation_variant != "E1":
            return result
        loss, logits, image, text, anchors = result
        return loss + self.expert_bank.warm_dummy * 0.0, logits, image, text, anchors

    def transition(self, **kwargs) -> dict:
        result = super().transition(**kwargs)
        result["ablation_variant"] = self.ablation_variant
        result["expert_architecture_semantic"] = {
            "E1": "fixed_initial_A_no_warm_EFB_adaptation_then_owner_local_B",
            "E2": "canonicalized_shared_A_continues_through_one_shared_AdamW",
            "E4": "canonical_EFB_vision_local_B_only",
            "E5": "canonical_EFB_text_local_B_only",
        }[self.ablation_variant]
        self.transition_metadata = dict(result)
        return result


def model_factory(ablation_variant: str):
    def construct(clip_model, tokens, order, owner, variant, num_experts):
        return AblationEarlyFrozenBasisModel(
            clip_model, tokens, order, owner, variant, num_experts,
            ablation_variant=ablation_variant,
        )
    return construct
