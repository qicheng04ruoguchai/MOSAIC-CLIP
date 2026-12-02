"""Causal, immutable, capacity-constrained class-to-expert assignment."""

from __future__ import annotations
import json,math
import numpy as np
from .partition_variants import variant_definition


def percentile_ranks(values,class_ids=None):
    """Average percentile ranks for ties; deterministic and current-candidate-only."""
    x=np.asarray(values,dtype=np.float64)
    if x.size<=1:return np.zeros_like(x)
    order=np.argsort(x,kind="stable");result=np.empty_like(x);start=0
    while start<len(order):
        end=start+1
        while end<len(order) and x[order[end]]==x[order[start]]:end+=1
        rank=0.5*(start+end-1)/(len(order)-1);result[order[start:end]]=rank;start=end
    return result


class OnlinePartition:
    def __init__(self,variant:str,state,external_owner=None,num_experts:int=10,capacity:int|None=10,maturity:int=5,eta_load:float=.05,mixing_weight:float|None=None,num_classes:int=100):
        self.variant=variant;self.definition=variant_definition(variant);self.state=state;self.num_experts=int(num_experts);self.num_classes=int(num_classes);self.maturity=int(maturity);self.eta_load=float(eta_load)
        if self.num_classes < self.num_experts or self.num_experts < 2:raise ValueError("invalid class/expert cardinality")
        base,remainder=divmod(self.num_classes,self.num_experts);balanced=[base+(k<remainder) for k in range(self.num_experts)]
        if capacity is not None and int(capacity)*self.num_experts==self.num_classes:balanced=[int(capacity)]*self.num_experts
        self.capacities=[int(value) for value in balanced];self.capacity=max(self.capacities)
        if mixing_weight is not None:
            if self.definition["external"]:
                raise ValueError("external partitions do not accept a mixing weight")
            if not 0.0 <= float(mixing_weight) <= 1.0:
                raise ValueError("partition mixing weight must be in [0, 1]")
            self.definition["lambda"] = float(mixing_weight)
        self.external_owner=None if external_owner is None else {int(k):int(v) for k,v in external_owner.items()}
        if self.definition["external"] and set(self.external_owner or {})!=set(range(self.num_classes)):raise ValueError("P0 requires complete external owner map")
        self.owner={};self.classes={k:[] for k in range(self.num_experts)};self.sample_load=[0]*self.num_experts;self.commit_records=[];self.commit_order=[];self._last_event="initialized"

    def owner_of(self,c:int):return self.owner.get(int(c),-1)
    def committed(self,c:int):return int(c) in self.owner
    def active_experts(self,exposed):return sorted({self.owner[int(c)] for c in exposed if int(c) in self.owner})

    def commit(self,c:int,*,forced:bool=False,session:int=-1,stream_step:int=-1):
        c=int(c)
        if c in self.owner:raise RuntimeError(f"owner migration forbidden for class {c}")
        if self.definition["external"]:
            chosen=self.external_owner[c];scores={};chosen_score=second=margin=math.nan;chosen_aff=chosen_hard=math.nan
        elif len(self.commit_order)<self.num_experts:
            chosen=len(self.commit_order);scores={chosen:0.0};chosen_score=0.;second=math.nan;margin=math.inf;chosen_aff=chosen_hard=math.nan
        else:
            committed=list(self.commit_order);aff=[];hard=[]
            for d in committed:
                signal=self.state.affinity(c,d,self.definition["affinity"]);aff.append(signal["route_affinity"]);hard.append(signal["hard_confusion"])
            ar=percentile_ranks(aff,committed);hr=percentile_ranks(hard,committed);lam=float(self.definition["lambda"]);scores={};details={}
            for k in range(self.num_experts):
                if len(self.classes[k])>=self.capacities[k]:continue
                idx=[i for i,d in enumerate(committed) if self.owner[d]==k]
                ma=float(np.mean(ar[idx]));mh=float(np.mean(hr[idx]));utility=lam*ma-(1-lam)*mh-self.eta_load*(len(self.classes[k])/self.capacities[k])
                scores[k]=utility;details[k]=(float(np.mean(np.asarray(aff)[idx])),float(np.mean(np.asarray(hard)[idx])))
            best=max(scores.values());candidates=[k for k,v in scores.items() if abs(v-best)<=1e-12]
            chosen=min(candidates,key=lambda k:(len(self.classes[k]),self.sample_load[k],k));ordered=sorted(scores.values(),reverse=True);chosen_score=scores[chosen];second=ordered[1] if len(ordered)>1 else math.nan;margin=chosen_score-second if len(ordered)>1 else math.inf;chosen_aff,chosen_hard=details[chosen]
        if len(self.classes[chosen])>=self.capacities[chosen]:raise RuntimeError("hard expert capacity exceeded")
        self.owner[c]=chosen;self.classes[chosen].append(c);self.commit_order.append(c);self._last_event="owner_committed_after_aggregate"
        record={"class_id":c,"owner_expert":chosen,"commit_order":len(self.commit_order),"session":int(session)+1,"stream_step":int(stream_step),"class_count":int(self.state.count[c]),"forced_commit":bool(forced),"chosen_score":chosen_score,"second_best_score":second,"assignment_margin":margin,"chosen_raw_affinity":chosen_aff,"chosen_raw_hard_confusion":chosen_hard,"candidate_scores":json.dumps(scores,sort_keys=True)}
        self.commit_records.append(record);return chosen

    def maybe_commit(self,c:int,*,session:int,stream_step:int):
        if not self.committed(c) and int(self.state.count[c])>=self.maturity:return self.commit(c,forced=False,session=session,stream_step=stream_step)
        return self.owner_of(c)

    def force_exposed(self,exposed,*,session:int,stream_step:int):
        for c in exposed:
            if not self.committed(c):self.commit(int(c),forced=True,session=session,stream_step=stream_step)

    def add_sample_load(self,expert_id:int,count:int):
        if int(expert_id)>=0:self.sample_load[int(expert_id)]+=int(count)

    def validate_final(self):
        if set(self.owner)!=set(range(self.num_classes)):raise AssertionError("not all classes committed")
        counts=[len(self.classes[k]) for k in range(self.num_experts)]
        if counts!=self.capacities:raise AssertionError(f"unbalanced final capacity {counts}")

    def state_dict(self):return {"variant":self.variant,"definition":dict(self.definition),"num_classes":self.num_classes,"num_experts":self.num_experts,"capacities":list(self.capacities),"owner_map":dict(self.owner),"classes":{str(k):list(v) for k,v in self.classes.items()},"sample_load":list(self.sample_load),"commit_records":list(self.commit_records)}
