"""Isolated true-width DFlash2 extension; ordinary vLLM installations are untouched."""
import os
if os.environ.get("KLORA_DFLASH_AUDIT") or os.environ.get("KLORA_TRUE_WIDTH"):
    import atexit,collections,json,time
    from pathlib import Path
    import torch
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator,CandidateSampler
    from vllm.model_executor.models.qwen3_dflash2 import DFlashGroupedConv
    TRUE=os.environ.get("KLORA_TRUE_WIDTH")=="1"
    records=[]
    original_init=DFlashSpeculator.init_cudagraph_manager
    original_capture=DFlashSpeculator.capture
    original_generate=DFlash2Speculator._generate_draft
    original_propose=DFlashSpeculator.propose
    original_run=DFlashSpeculator._run_model
    original_candidate_sample=CandidateSampler.sample
    def caches(self):
        result=[]
        for module in self.model.modules():
            value=getattr(module,"kv_cache",None)
            if isinstance(value,torch.Tensor) and value.numel():result.append(value.data_ptr())
        return result
    def capture_record(self,k):
        result={"graphs":len(self.query_cudagraph_manager.graphs),"query_width":k+1,"kv_cache_ptrs":caches(self)}
        bank=getattr(self,"_active_weight_bank",None)
        if bank is not None:result["weight_bank"]=bank
        probe=getattr(self,"_klora_weight_ptrs",None)
        if probe is not None:result["weight_ptrs"]=probe()
        return result
    def set_budget(self,k):
        activate=getattr(self,"_klora_activate_budget",None)
        if activate is not None:activate(k)
        if self._current_budget==k:return
        self.num_speculative_steps=k;self.num_query_per_req=k+1
        self.candidate_sampler=self._samplers[k]
        for module in self._convs:module.block_size=k+1
        self.sample_col.copy_(self._columns[k])
        if self.draft_logits is not None:self.draft_logits.values.fill_(-float("inf"))
        self.candidate_sampler.cached_candidate_ids.zero_()
        self._current_budget=k
        if k in self._managers:self.query_cudagraph_manager=self._managers[k]
    def init(self,mode):
        self._maximum_budget=self.num_speculative_steps
        self._audit={"pid":os.getpid(),"true_width":TRUE,"maximum_budget":self._maximum_budget,"runtime":{},"captures":{}}
        records.append(self._audit)
        if not TRUE:
            original_init(self,mode);self._klora_ready=True
            manager=self.query_cudagraph_manager;old_replay=manager.run_fullgraph
            def replay(desc):
                self._runtime_padded_tokens=desc.num_tokens;self._runtime_graph_mode=str(desc.cg_mode)
                return old_replay(desc)
            manager.run_fullgraph=replay
            dump()
            return
        assert not self.enable_adaptive_verification
        requested=[int(x) for x in os.environ.get("KLORA_TRUE_WIDTH_BUDGETS","5,7").split(",")]
        budgets=sorted(set(requested+[self._maximum_budget]))
        assert all(0<k<=self._maximum_budget for k in budgets)
        self._full_tokens=self.draft_tokens
        self._convs=[m for m in self.model.modules() if isinstance(m,DFlashGroupedConv)]
        assert len(self._convs)==10,len(self._convs)
        self._samplers={self._maximum_budget:self.candidate_sampler}
        self._packed_tokens={self._maximum_budget:self.draft_tokens}
        self._columns={};self._managers={};self._current_budget=None
        for k in budgets:
            if k!=self._maximum_budget:
                self._samplers[k]=CandidateSampler(self.max_num_reqs,k,self.top_k,self.device)
                self._packed_tokens[k]=torch.empty(self.max_num_reqs,k,dtype=self.draft_tokens.dtype,device=self.device)
            self._columns[k]=torch.arange(self.sample_col.numel(),dtype=self.sample_col.dtype,device=self.device)%k
            set_budget(self,k);original_init(self,mode)
            manager=self.query_cudagraph_manager
            old_replay=manager.run_fullgraph
            def replay(desc,_old=old_replay,_owner=self):
                _owner._runtime_padded_tokens=desc.num_tokens
                _owner._runtime_graph_mode=str(desc.cg_mode)
                return _old(desc)
            manager.run_fullgraph=replay;self._managers[k]=manager
        set_budget(self,self._maximum_budget);self._klora_ready=True
        dump()
    def capture(self):
        if not TRUE:
            original_capture(self)
            self._audit["captures"][str(self.num_speculative_steps)]=capture_record(self,self.num_speculative_steps)
            dump()
            return
        for k in sorted(self._managers):
            set_budget(self,k);original_capture(self)
            self._audit["captures"][str(k)]=capture_record(self,k)
            after=getattr(self,"_klora_after_capture",None)
            if after is not None:after(k)
        set_budget(self,self._maximum_budget)
        dump()
    def generate(self,*args,**kwargs):
        if not TRUE or not getattr(self,"_klora_ready",False) or self.num_speculative_steps==self._maximum_budget:return original_generate(self,*args,**kwargs)
        full=self.draft_tokens;packed=self._packed_tokens[self.num_speculative_steps]
        self.draft_tokens=packed
        try:original_generate(self,*args,**kwargs)
        finally:self.draft_tokens=full
        num_reqs=args[0] if args else kwargs["num_reqs"]
        full[:num_reqs,:self.num_speculative_steps].copy_(packed[:num_reqs])
    def run_model(self,*args,**kwargs):
        self._runtime_padded_tokens=args[0] if args else kwargs["num_tokens"]
        self._runtime_graph_mode=str(kwargs.get("cudagraph_runtime_mode",args[4] if len(args)>4 else "NONE"))
        return original_run(self,*args,**kwargs)
    def candidate_sample(self,candidate_ids,*args,**kwargs):
        result=original_candidate_sample(self,candidate_ids,*args,**kwargs)
        if os.environ.get("KLORA_PARITY_ARM_FILE"):
            realized=getattr(self,"_klora_realized_candidate_ids",None)
            if realized is None:
                realized=torch.zeros_like(self.scores,dtype=candidate_ids.dtype)
                self._klora_realized_candidate_ids=realized
            realized[:candidate_ids.shape[0]].copy_(candidate_ids)
        return result
    def propose(self,*args,**kwargs):
        ready=getattr(self,"_klora_ready",False)
        wanted=kwargs.get("num_speculative_tokens")
        if wanted is None:wanted=getattr(self,"_maximum_budget",self.num_speculative_steps)
        if TRUE and ready and wanted>0:set_budget(self,int(wanted))
        result=original_propose(self,*args,**kwargs)
        if ready and not kwargs.get("dummy_run",False) and not kwargs.get("is_profile",False) and not kwargs.get("skip_attn_for_dummy_run",False):
            batch=args[0] if args else kwargs["input_batch"]
            n=batch.num_reqs
            bank=getattr(self,"_active_weight_bank",None)
            key=f"requested={wanted},width={self.num_query_per_req},active={n},padded={getattr(self,'_runtime_padded_tokens',0) if wanted else 0},graph={getattr(self,'_runtime_graph_mode','unknown')},bank={bank}"
            self._audit["runtime"][key]=self._audit["runtime"].get(key,0)+1
            calls=self._audit.get("propose_calls",0)+1;self._audit["propose_calls"]=calls
            interval=int(os.environ.get("KLORA_AUDIT_FLUSH_EVERY","512"))
            if interval>0 and calls%interval==0:dump()
            if os.environ.get("KLORA_FIRST_DRAFT")=="1" and "first_draft" not in self._audit and n==4 and wanted==5 and getattr(self,"_runtime_graph_mode","")=="FULL":
                valid=self.sample_idx_mapping[:n*self.num_speculative_steps:self.num_speculative_steps]>=0
                if bool(valid.all()):
                    self._audit["first_draft"]={"active":n,"requested":int(wanted),"tokens":result[:n,:wanted].cpu().tolist(),"positions":self.sample_pos[:n*self.num_speculative_steps].cpu().tolist()}
            arm=os.environ.get("KLORA_PARITY_ARM_FILE")
            if arm and Path(arm).exists() and wanted>0:
                valid=self.sample_idx_mapping[:n*self.num_speculative_steps:self.num_speculative_steps]>=0
                if bool(valid.all()):
                    parity=self._audit.setdefault("draft_parity",{})
                    key=str(int(wanted))
                    if key not in parity:
                        parity[key]={"active":n,"requested":int(wanted),"weight_bank":bank,"tokens":result[:n,:wanted].cpu().tolist(),"positions":self.sample_pos[:n*self.num_speculative_steps].cpu().tolist(),"candidate_ids":self.candidate_sampler._klora_realized_candidate_ids[:n].cpu().tolist(),"candidate_cache_ids":self.candidate_sampler.cached_candidate_ids[:n].cpu().tolist(),"candidate_scores":self.candidate_sampler.scores[:n].cpu().tolist(),"draft_logits_enabled":self.draft_logits is not None,"query_width":self.num_query_per_req,"graph":getattr(self,"_runtime_graph_mode","unknown"),"kv_cache_ptrs":caches(self)}
                    sequence=self._audit.setdefault("switch_sequence",[])
                    if len(sequence)<int(os.environ.get("KLORA_PARITY_SEQUENCE_MAX","128")):
                        sequence.append({"active":n,"requested":int(wanted),"weight_bank":bank,"tokens":result[:n,:wanted].cpu().tolist(),"positions":self.sample_pos[:n*self.num_speculative_steps].cpu().tolist(),"kv_cache_ptrs":caches(self)})
                    dump()
        return result
    DFlash2Speculator.init_cudagraph_manager=init
    DFlash2Speculator.capture=capture
    DFlash2Speculator._generate_draft=generate
    DFlash2Speculator._run_model=run_model
    CandidateSampler.sample=candidate_sample
    DFlash2Speculator.propose=propose
    def dump():
        prefix=os.environ.get("KLORA_RUNTIME_AUDIT_PATH")
        if prefix and records:
            path=Path(prefix+f"-{os.getpid()}.json");path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_suffix(path.suffix+".tmp")
            temporary.write_text(json.dumps(records,indent=2)+"\n");temporary.replace(path)
    atexit.register(dump)
