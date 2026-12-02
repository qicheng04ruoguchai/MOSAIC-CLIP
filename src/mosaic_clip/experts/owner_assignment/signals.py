"""Frozen class-level observable state for Experiment 2P."""

from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import Tensor
from .gaussian_overlap import bhattacharyya_overlap_diag,regularized_diagonal_variance


class FrozenPartitionState:
    """O(classes × feature/profile dimension); never stores samples."""
    def __init__(self,num_classes:int=100,feature_dim:int=512):
        self.num_classes=int(num_classes);self.feature_dim=int(feature_dim)
        self.count=torch.zeros(num_classes,dtype=torch.long)
        self.image_mean=torch.zeros(num_classes,feature_dim)
        self.image_m2=torch.zeros_like(self.image_mean)
        self.profile_mean=torch.zeros(num_classes,num_classes)
        self.profile_count=torch.zeros(num_classes,dtype=torch.long)
        self.text=torch.zeros(num_classes,feature_dim)
        self.text_valid=torch.zeros(num_classes,dtype=torch.bool)
        self._last_event="initialized"

    @torch.no_grad()
    def expose_text(self,class_ids,features:Tensor):
        ids=torch.as_tensor(class_ids,dtype=torch.long)
        self.text[ids]=F.normalize(features.detach().float().cpu(),dim=-1);self.text_valid[ids]=True

    @torch.no_grad()
    def update_one(self,class_id:int,image:Tensor,probabilities:Tensor,exposed_ids)->int:
        """Called after pre-update decisions for the current sample; returns new count."""
        c=int(class_id);x=image.detach().float().cpu();p=probabilities.detach().float().cpu();ids=torch.as_tensor(exposed_ids,dtype=torch.long)
        old=int(self.count[c]);new=old+1;delta=x-self.image_mean[c];self.image_mean[c].add_(delta/new);self.image_m2[c].add_(delta*(x-self.image_mean[c]));self.count[c]=new
        vector=torch.zeros(self.num_classes);vector[ids]=p
        oldp=int(self.profile_count[c]);newp=oldp+1;self.profile_mean[c].add_((vector-self.profile_mean[c])/newp);self.profile_count[c]=newp
        self._last_event="aggregate_updated_before_commit"
        return new

    def variance(self,class_id:int,floor:float=1e-4,prior_variance:float=1e-3,prior_strength:float=2.0)->Tensor:
        c=int(class_id);return regularized_diagonal_variance(self.image_m2[c],self.count[c],floor=floor,prior_variance=prior_variance,prior_strength=prior_strength)

    def image_overlap(self,c:int,d:int,**kwargs)->float:
        return float(bhattacharyya_overlap_diag(self.image_mean[c],self.variance(c,**kwargs),self.image_mean[d],self.variance(d,**kwargs)))

    @staticmethod
    def shifted_cosine(a:Tensor,b:Tensor,eps:float=1e-12)->float:
        value=float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(eps));return min(max(0.5*(1+value),0),1)

    def profile_similarity(self,c:int,d:int)->float:
        if not self.profile_count[c] or not self.profile_count[d]:return 0.5
        return self.shifted_cosine(self.profile_mean[c],self.profile_mean[d])

    def text_similarity(self,c:int,d:int)->float:
        if not self.text_valid[c] or not self.text_valid[d]:return 0.5
        return self.shifted_cosine(self.text[c],self.text[d])

    def hard_confusion(self,c:int,d:int)->float:
        return 0.5*float(self.profile_mean[c,d]+self.profile_mean[d,c])

    def affinity(self,c:int,d:int,kind:str="crossmodal",**kwargs)->dict[str,float]:
        image=self.image_overlap(c,d,**kwargs);profile=self.profile_similarity(c,d);text=self.text_similarity(c,d)
        combined=image if kind=="image" else 0.4*image+0.4*profile+0.2*text
        return {"image_overlap":image,"profile_similarity":profile,"text_similarity":text,"route_affinity":combined,"hard_confusion":self.hard_confusion(c,d)}

    @property
    def state_bytes(self)->int:
        tensors=[self.count,self.image_mean,self.image_m2,self.profile_mean,self.profile_count,self.text,self.text_valid]
        return int(sum(x.numel()*x.element_size() for x in tensors))

