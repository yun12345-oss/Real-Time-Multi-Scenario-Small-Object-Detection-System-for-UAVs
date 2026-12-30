"""凌瞰 · 推理引擎

从本地权重导出 ONNX，构建或加载 TensorRT FP16 引擎。
"""
from pathlib import Path
import argparse,os,time,hashlib,json
import torch
def api():
    try:import tensorrt as trt
    except ImportError:import tensorrt_bindings as trt
    return trt

def build(weights,out,h,w):
    from 推理流水线 import load_model
    out.parent.mkdir(exist_ok=True,parents=True)
    net=load_model(weights,'cuda').half()
    image=torch.rand((1,3,h,w),device='cuda',dtype=torch.float16)
    onnx=out.with_suffix('.onnx')
    with torch.no_grad():
        net(image)
        torch.onnx.export(net,image,str(onnx),opset_version=17,input_names=['images'],
                          output_names=['boxes','detail'],dynamo=False)
    print('onnx exported',flush=True)
    del net
    torch.cuda.empty_cache()
    trt=api()
    log=trt.Logger(trt.Logger.WARNING)
    builder=trt.Builder(log)
    network=builder.create_network(0)
    parser=trt.OnnxParser(network,log)
    if not parser.parse(onnx.read_bytes()):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config=builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,1536<<20)
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level=1
    print('building',trt.__version__,flush=True)
    engine=builder.build_serialized_network(network,config)
    if not engine:raise RuntimeError('TensorRT 构建失败')
    out.write_bytes(bytes(engine))
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    out.with_suffix('.json').write_text(json.dumps(dict(trt=trt.__version__,gpu=torch.cuda.get_device_name(),h=h,w=w,
        base=sha(weights),engine=sha(out)),indent=2))
    print('engine ready',flush=True)

class Engine:
    def __init__(self,path):
        trt=api()
        self.log=trt.Logger(trt.Logger.WARNING)
        self.runtime=trt.Runtime(self.log)
        self.engine=self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if not self.engine:raise ValueError('请在当前 GPU 重建引擎')
        self.ctx=self.engine.create_execution_context()
        self.shape=tuple(self.engine.get_tensor_shape('images'))
        self.out={}
        for i in range(self.engine.num_io_tensors):
            k=self.engine.get_tensor_name(i)
            if k=='images':continue
            dtype={trt.float16:torch.float16,trt.float32:torch.float32}[self.engine.get_tensor_dtype(k)]
            v=torch.empty(tuple(self.engine.get_tensor_shape(k)),device='cuda',dtype=dtype)
            self.ctx.set_tensor_address(k,v.data_ptr())
            self.out[k]=v
    def __call__(self,x):
        assert tuple(x.shape)==self.shape and x.dtype==torch.float16
        x=x.contiguous()
        self.ctx.set_tensor_address('images',x.data_ptr())
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):raise RuntimeError('TensorRT 执行失败')
        return ((self.out['boxes'],self.out['detail']) if 'detail' in self.out else self.out['boxes'],)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--height',type=int,default=1280)
    p.add_argument('--width',type=int,default=1920)
    a=p.parse_args()
    build(a.weights,a.out,a.height,a.width)
