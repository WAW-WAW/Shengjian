"""Optional, device-bound native acoustic cache. The installed layout defines the model topology."""
from collections import OrderedDict
from pathlib import Path
import json
import os
import torch
from torch import nn
from hashlib import sha256
import shutil
import stat
from uuid import uuid4
import numpy as np
from safetensors.torch import save_file
from native_acoustic import NativeAcoustic, NativeFlow, Block
from reference_cache import model_digest

FLOW_SINGLE=("embedding","inv_freq","dt_first","dt_last","noise")
FLOW_PAIRS=("conv1","conv2","spk","input_proj","output_proj")
BLOCK_PAIRS=("qkv","attention_output","expand","contract")
SOURCES=("model/flow.safetensors","model/hift.pt","model/cosyvoice3.yaml",
         "native_acoustic.py","native_hift.py","cosyvoice/hifigan/generator.py","cosyvoice/hifigan/f0_predictor.py",
         "cosyvoice/transformer/convolution.py","cosyvoice/transformer/activation.py","cosyvoice/utils/common.py")
MODULE_ATTRIBUTES=set("""out_channels nb_harmonics sampling_rate istft_params lrelu_slope audio_limit
num_kernels num_upsamples upsample_rates conv_pre_look_right sine_amp noise_std causal harmonic_num dim
voiced_threshold flag_for_pulse upsample_scale in_features out_features name size scale_factor mode
align_corners recompute_scale_factor in_channels kernel_size stride padding dilation transposed
output_padding groups padding_mode _reversed_padding_repeated_twice causal_padding causal_type
alpha_logscale no_div_by_zero num_class alpha inplace""".split())
PLAIN={"stft_window","m_source.uv","m_source.l_sin_gen.rand_ini","m_source.l_sin_gen.sine_waves"}

def device_identity(device):
    p=torch.cuda.get_device_properties(device)
    return [str(torch.__version__),torch.version.cuda,p.name,str(p.uuid),p.major,p.minor,
            torch.backends.cudnn.version(),bool(torch.backends.cudnn.allow_tf32)]

def safe_path(path, kind):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return kind(info.st_mode) and not (getattr(info,"st_file_attributes",0) & 1024)

def source_digests(model_dir, index):
    runtime = Path(__file__).resolve().parent
    return {name: model_digest(model_dir / name[6:] if name.startswith('model/') else runtime / name, index)
            for name in SOURCES}

def topology():
    data = Path(__file__).with_name("acoustic-layout.json").read_bytes()
    if sha256(data).hexdigest() != "743f2ea06b2e4dfb80673903af0997fe1689e05921494556ea3fa3aa8ce2fb59":
        raise ValueError("Incompatible acoustic layout")
    return json.loads(data)

def typeset():
    from cosyvoice.hifigan.generator import CausalHiFTGenerator, SourceModuleHnNSF, SineGen2, ResBlock
    from cosyvoice.hifigan.f0_predictor import CausalConvRNNF0Predictor
    from cosyvoice.transformer.convolution import CausalConv1d, CausalConv1dUpsample, CausalConv1dDownSample
    from cosyvoice.transformer.activation import Snake
    classes=(CausalHiFTGenerator,SourceModuleHnNSF,SineGen2,ResBlock,CausalConvRNNF0Predictor,
             CausalConv1d,CausalConv1dUpsample,CausalConv1dDownSample,Snake,nn.Linear,nn.Tanh,
             nn.Upsample,nn.ModuleList,nn.ReflectionPad1d,nn.Sequential,nn.ELU)
    return {t.__name__:t for t in classes}

def qname(prefix,name):
    return prefix+"."+name if prefix else name

def restore_hift(nodes,take,plain):
    classes=typeset()
    by_path={}
    for spec in nodes:
        path=spec["path"]
        cls=classes[spec["class"]]
        obj=cls.__new__(cls)
        nn.Module.__init__(obj)
        if path:
            parent,_,leaf=path.rpartition(".")
            by_path[parent].add_module(leaf,obj)
        for key,value in spec["attributes"].items():
            if key not in MODULE_ATTRIBUTES: raise ValueError(f"Unsupported model attribute {key}")
            if isinstance(value,dict) and set(value)=={"tuple"}:
                value=tuple(value["tuple"])
            setattr(obj,key,value)
        for pname in spec["plain"]:
            name=qname(path,pname)
            if name not in PLAIN: raise ValueError("Unexpected unregistered tensor")
            setattr(obj,pname,plain.pop(name))
        for name,kind in spec["slots"].items():
            val=take("hift."+qname(path,name)) if kind[1] else None
            if kind[0]=="parameter":
                obj.register_parameter(name,None if val is None else nn.Parameter(val,requires_grad=False))
            elif kind[0]=="buffer":
                obj.register_buffer(name,val,persistent=kind[2])
            else: raise ValueError("Unknown model slot")
        by_path[path]=obj
    if plain: raise ValueError("Unused excitation data")
    return by_path[""].eval()

def restore_flow(device,take):
    flow=NativeFlow.__new__(NativeFlow)
    flow.device=device
    flow.dtype=torch.bfloat16
    flow.early_graphs=OrderedDict()
    flow.max_early_graphs=12
    flow.capture_early=False
    flow.use_early_graphs=False
    def one(name): return take("flow."+name)
    def pair(name): return (one(name+".weight"),one(name+".bias"))
    def mods(name,count):
        return tuple(one(name+f".{stage}").chunk(count,dim=-1) for stage in (0,1))
    for name in FLOW_SINGLE: setattr(flow,name,one(name))
    for name in FLOW_PAIRS: setattr(flow,name,pair(name))
    flow.position=[pair(f"position.{i}") for i in (0,1)]
    flow.blocks=[]
    for i in range(22):
        root=f"block.{i}."
        fields={name:pair(root+name) for name in BLOCK_PAIRS}
        flow.blocks.append(Block(**fields,modulation=mods(root+"modulation",6)))
    flow.final_mod=mods("final_mod",2)
    return flow

class FlatAcoustic(NativeAcoustic):
    @torch.inference_mode()
    def __init__(self, pack, layout, device="cuda"):
        from native_hift import decode_hift_delta
        from safetensors.torch import load_file
        self.device=torch.device(device)
        manifest=layout
        # Transfer contiguous, aligned blocks once. The plain 300-second excitation
        # stays memory-mapped on CPU; the existing vocoder copies only the used prefix.
        slabs={k:t.to(self.device) for k,t in load_file(str(pack/"weights.safetensors"),device="cpu").items()}
        plain=load_file(str(pack/"excitation.safetensors"),device="cpu")
        layout=manifest["layout"].copy()
        def take(key):
            dtype,offset,shape,numel=layout.pop(key)
            return slabs[dtype].narrow(0,offset,numel).view(shape)
        self.flow=restore_flow(self.device,take)
        self.hift=restore_hift(manifest["nodes"],take,plain)
        if layout: raise ValueError("Unused acoustic weights")
        self.decode_delta=decode_hift_delta
        self.hop=manifest["hop"]
        self.hold=manifest["hold"]
        if (self.hop,self.hold)!=(480,8): raise ValueError("Unsupported vocoder boundary")

def attributes(x):
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,tuple): return {"tuple":[attributes(y) for y in x]}
    if isinstance(x,list): return [attributes(y) for y in x]
    if isinstance(x,dict): return {k:attributes(v) for k,v in x.items()}
    if x is None or type(x) in (bool,int,float,str): return x
    raise TypeError(type(x))

def collect(ac):
    tensors={}
    plain={}
    nodes=[]
    defaults=set(vars(nn.Module()))
    allowed=typeset()
    for path,node in ac.hift.named_modules():
        if allowed.get(type(node).__name__) is not type(node):
            raise ValueError("Unsupported acoustic module")
        attrs={}
        flags=[]
        for key,value in vars(node).items():
            if key in defaults: continue
            if isinstance(value,torch.Tensor):
                name=qname(path,key)
                if name not in PLAIN:
                    raise ValueError("Unsupported unregistered acoustic tensor")
                flags.append(key)
                plain[name]=value.detach().cpu().contiguous()
                continue
            if key not in MODULE_ATTRIBUTES: raise ValueError(key)
            attrs[key]=attributes(value)
        slots={}
        for kind,mapping in (("parameter",node._parameters),("buffer",node._buffers)):
            for key,value in mapping.items():
                slots[key]=[kind,value is not None,key not in node._non_persistent_buffers_set]
                if value is not None:
                    tensors["hift."+qname(path,key)]=value.detach()
        if node._forward_hooks or node._forward_pre_hooks: raise ValueError("Unsupported live hook")
        nodes.append({"path":path,"class":type(node).__name__,"attributes":attrs,"plain":flags,"slots":slots})
    if set(plain)!=PLAIN:
        raise ValueError("Incomplete excitation state")
    flow=ac.flow
    for name in FLOW_SINGLE: tensors["flow."+name]=getattr(flow,name)
    def pair(key,p):
        tensors["flow."+key+".weight"],tensors["flow."+key+".bias"]=p
    def mods(key,v):
        for i,t in enumerate(v):
            tensors["flow."+key+f".{i}"]=torch.cat(t,dim=-1)
    for name in FLOW_PAIRS: pair(name,getattr(flow,name))
    for i,p in enumerate(flow.position): pair(f"position.{i}",p)
    for i,block in enumerate(flow.blocks):
        root=f"block.{i}."
        for name in BLOCK_PAIRS: pair(root+name,getattr(block,name))
        mods(root+"modulation",block.modulation)
    mods("final_mod",flow.final_mod)
    return tensors,plain,nodes


@torch.inference_mode()
def build(ac,pack,manifest,geometry,index):
    tensors,plain,nodes=collect(ac)
    layout={}
    slabs={}
    for dtype in sorted({t.dtype for t in tensors.values()},key=str):
        entries=[(key,t) for key,t in tensors.items() if t.dtype==dtype]
        offset=0
        key_dtype=str(dtype).removeprefix("torch.")
        for key,t in entries:
            alignment=512//t.element_size()
            offset=(offset+alignment-1)//alignment*alignment
            layout[key]=[key_dtype,offset,list(t.shape),t.numel()]
            offset+=t.numel()
        slab=torch.zeros(offset,dtype=dtype)
        for key,t in entries:
            _,start_at,_,n=layout[key]
            slab[start_at:start_at+n].copy_(t.detach().reshape(-1).cpu())
        slabs[key_dtype]=slab
    if (layout != geometry["layout"] or nodes != geometry["nodes"] or
            (ac.hop,ac.hold)!=(geometry["hop"],geometry["hold"])):
        raise ValueError("Installed model topology differs from the validated format")
    nonce=uuid4().hex
    assets={}
    files=("weights.safetensors","excitation.safetensors")
    staged={name:pack/(nonce+"."+name) for name in (*files,"pack.json")}
    try:
        for name,values in zip(files,(slabs,plain)):
            save_file(values,str(staged[name]))
            assets[name]=model_digest(staged[name],index)
        staged["pack.json"].write_text(json.dumps(dict(manifest,assets=assets),sort_keys=True),"utf8")
        for name,path in staged.items():
            os.replace(path,pack/name)
    finally:
        for path in staged.values():
            path.unlink(missing_ok=True)


class AcousticCache:
    def __init__(self, folder, index, device_tag):
        self.folder=folder
        self.index=index
        self.device_tag=device_tag
        self.status="off"

    def __call__(self,model_dir):
        pack=self.folder
        try:
            pack.mkdir(exist_ok=True)
            if not safe_path(pack,stat.S_ISDIR):
                raise ValueError("Invalid acoustic cache directory")
            geometry=topology()
            manifest={"format":2,"runtime":device_identity(torch.device("cuda")),"device_tag":self.device_tag,
                      "sources":source_digests(model_dir,self.index)}
            marker=pack/"pack.json"
            if safe_path(marker,stat.S_ISREG) and marker.stat().st_size<65536:
                saved=json.loads(marker.read_bytes())
                files=("weights.safetensors","excitation.safetensors")
                if (isinstance(saved,dict) and all(saved.get(k)==v for k,v in manifest.items())
                        and all(safe_path(pack/f,stat.S_ISREG) and
                                model_digest(pack/f,self.index)==saved["assets"][f] for f in files)):
                    acoustic=FlatAcoustic(pack,geometry)
                    self.status="used"
                    return acoustic
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            print("Acoustic cache read deferred:",type(exc).__name__,flush=True)
            self.status="fallback"
        acoustic=NativeAcoustic(model_dir)
        try:
            if (self.status == "fallback" or not safe_path(pack,stat.S_ISDIR) or
                    shutil.disk_usage(pack).free < 800*1024**2):
                self.status="fallback"
                return acoustic
            build(acoustic,pack,manifest,geometry,self.index)
            self.status="created"
        except (OSError,ValueError,RuntimeError,MemoryError,TypeError) as exc:
            print("Acoustic cache creation deferred:",type(exc).__name__,flush=True)
            self.status="fallback"
        return acoustic
