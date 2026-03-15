# phase3_social/social_adaptation.py

from typing import List
import torch
import torch.nn.functional as F
import numpy as np


class SocialAdapter:
    # π_new = (1 - β) π_self + β Σ_i w_i π_teacher_i


    def __init__(
        self,
        rl_model: torch.nn.Module,
        teacher_models: List[torch.nn.Module],
        beta: float = 0.7,
        device: str = "cpu",
    ):
        self.rl_model = rl_model
        self.teacher_models = teacher_models
        self.beta = beta
        self.device = device

        self.rl_model.to(self.device)
        self.rl_model.eval()

        #intialize teacher
        for t in self.teacher_models:
            t.to(self.device)
            t.eval()  # teachers are usually frozen


    def _policy_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        #Convert logits -> probabilities over actions.
        return F.softmax(logits, dim=-1)

    def make_teacher_weights(self, teacher_scores: List[float]) -> torch.Tensor:
        #Convert teacher scores to normalized weights.
        scores = torch.tensor(teacher_scores, dtype=torch.float32, device=self.device)
        if scores.sum() <= 0:
            scores = torch.ones_like(scores)
        return scores / scores.sum()

    #Get teacher's decision
    def _teacher_mixture_policy(
        self,
        state_tensor: torch.Tensor,
        teacher_weights: torch.Tensor,
    ) -> torch.Tensor:

        mixture = torch.zeros((1, 4), device=self.device)

        with torch.no_grad():
            for w, teacher in zip(teacher_weights, self.teacher_models):
                logits_t = teacher(state_tensor)      # (1, 4)
                pi_t = self._policy_from_logits(logits_t)
                mixture += w * pi_t

        return mixture

    # main

    def blended_policy(
        self,
        state_np: np.ndarray,
        teacher_weights: torch.Tensor,
    ) -> torch.Tensor:
        
        #Compute π_new(s).

        if state_np.ndim == 3:
            state_tensor = torch.from_numpy(state_np).unsqueeze(0).to(self.device)
        else:
            state_tensor = torch.from_numpy(state_np).to(self.device)

        with torch.no_grad():
            logits_self = self.rl_model(state_tensor)        
            pi_self = self._policy_from_logits(logits_self)  

        pi_teacher = self._teacher_mixture_policy(state_tensor, teacher_weights)  # (1, 4)

        pi_new = (1.0 - self.beta) * pi_self + self.beta * pi_teacher
        pi_new = pi_new / pi_new.sum(dim=-1, keepdim=True)    # normalize
        return pi_new

    def select_action(
        self,
        state_np: np.ndarray,
        teacher_weights: torch.Tensor,
        greedy: bool = True,
    ) -> int:
        
        #Use blended policy to pick an action index (0..3).
        
        pi_new = self.blended_policy(state_np, teacher_weights)  # (1, 4)

        if greedy:
            action_idx = torch.argmax(pi_new, dim=-1).item()
        else:
            action_idx = torch.multinomial(pi_new[0], 1).item()

        return action_idx
