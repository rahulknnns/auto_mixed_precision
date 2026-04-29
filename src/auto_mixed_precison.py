from typing import Any
from aimet_onnx.quantsim import QuantizationSimModel
from dataset import AMPDataset
from torch.utils.data import DataLoader
from aimet_onnx.batch_norm_fold import fold_all_batch_norms_to_weight
import onnx
import numpy as np
import argparse
import yaml
import tqdm
import onnxruntime as ort
from collections import deque
import copy

def forward_pass_callback(sim_model,data_loader):
    for data in tqdm.tqdm(enumerate(data_loader),desc="Computing encodings... ", unit="frames"):
        input_data = {}
        data = data[1]
        for input in data:
            input_data[input] = data[input].numpy()
        sim_model.run(None,input_data)

class AutoMixedPrecison():
    def __init__(self,
                 onnx_path:str,
                 aimet_config:str,
                 io_config:dict[str,Any],
                 activation_bw:int = 8,
                 param_bw:int = 8,
                 group_nodes = False):
        model = onnx.load(onnx_path)
        fold_all_batch_norms_to_weight(model)
        self.model = copy.deepcopy(model)
        self.sim_model = QuantizationSimModel(model=model,config_file=aimet_config,
                                              param_type=f'int{param_bw}',
                                              activation_type=f'int{activation_bw}',
                                              quant_scheme="min_max")
        self.io_config = io_config
        self.group_nodes = group_nodes
        self.groups = []
        self.outputs = []
        for output in model.graph.output:
            self.outputs.append(output.name)
        self.fp32_session = ort.InferenceSession(onnx_path,providers=['CUDAExecutionProvider'])
        calib_dataset = AMPDataset(data_dir=self.io_config["data_dir"],
                                 list_path=self.io_config["calib_list"])
        mse_dataset = AMPDataset(data_dir=self.io_config["data_dir"],
                                 list_path=self.io_config["mse_list"])
        self.calib_loader = DataLoader(calib_dataset,1)
        self.mse_loader = DataLoader(mse_dataset,1)
        if self.group_nodes:
            self.groups = self.organize_nodes_to_groups()

    def organize_nodes_to_groups(self):
        raise RuntimeError("Grouping nodes not implemented yet")
        
    def switch_quantizers_op(self,ops:list | str,enable:bool = True,quantizer_type:str = "activation"):
        if ops == "all":
            ops = self.sim_model.connected_graph.ordered_ops
        for op in ops:
            input_quantizers,act_quantizers,param_quantizers_dict = self.sim_model.get_op_quantizers(op)
            if quantizer_type == "activation":
                quantizers = act_quantizers
            elif quantizer_type == "param":
                quantizers = list(param_quantizers_dict.values())
            elif quantizer_type == "all":
                quantizers = act_quantizers + list(param_quantizers_dict.values())
            else:
                raise ValueError("Invalid quantizer type")
            for quantizer in quantizers:
                if quantizer not in self.disabled_quantizers:
                    quantizer.enabled = enable

    def get_ops_sensitivity(self,ops:list | str):
        # Disable all Quantizers
        self.switch_quantizers_op("all",enable=False,quantizer_type="all")
        # Enable param quantizers and get sensitivity
        self.switch_quantizers_op(ops,enable=True,quantizer_type="param")
        param_sensitivity = self.compute_accuracy_metrics()
        # Disable param quantizers
        self.switch_quantizers_op(ops,enable=False,quantizer_type="param")
        # Enable act quantizers
        self.switch_quantizers_op(ops,enable=True,quantizer_type="activation")
        # Get act sensitivity
        act_sensitivity = self.compute_accuracy_metrics()
        # Disable act quantizers
        self.switch_quantizers_op(ops,enable=False,quantizer_type="activation")
        return param_sensitivity,act_sensitivity


    def analyze_model(self,progress_callback=None):
        self.sim_model.compute_encodings(forward_pass_callback,self.calib_loader)
        self.disabled_quantizers = []
        param_quantizers, activation_quantizers = self.sim_model.get_all_quantizers()
        # store already disabled quantizers this should be untouched during analysis
        for quantizer in activation_quantizers:
            if quantizer.enabled is False:
                self.disabled_quantizers.append(quantizer)
        for quantizer in param_quantizers:
            if quantizer.enabled is False:
                self.disabled_quantizers.append(quantizer)
        
        self.sensitivity = dict()
        
        param_sensitivity,act_sensitivity = self.get_ops_sensitivity("all")
        self.sensitivity["all"] = {"param_sensitivity":param_sensitivity,"act_sensitivity":act_sensitivity}
        if self.group_nodes:
            for group in tqdm.tqdm(self.groups,desc="Computing MSE... ", unit="groups"):
                param_sensitivity,act_sensitivity = self.get_ops_sensitivity(group)
                for op in group:
                    self.sensitivity[op.name] = {"param_sensitivity":param_sensitivity,"act_sensitivity":act_sensitivity}
        else: 
            for op in tqdm.tqdm(self.sim_model.connected_graph.ordered_ops,desc="Computing MSE... ", unit="ops"):
                param_sensitivity,act_sensitivity = self.get_ops_sensitivity([op])
                self.sensitivity[op.name] = {"param_sensitivity":param_sensitivity,"act_sensitivity":act_sensitivity}
        return self.sensitivity


    def compute_accuracy_metrics(self):
            # 1. Initialize accumulators for each output
            accumulated_metrics = {
                output_name: {"mse": 0.0, "nmse": 0.0, "cosine_sim": 0.0} 
                for output_name in self.outputs
            }
            
            num_batches = len(self.mse_loader)
            if num_batches == 0:
                raise ValueError("MSE data loader is empty.")

            # 2. Use a cleaner, more Pythonic enumeration
            for batch_idx, batch_data in enumerate(self.mse_loader):
                # Extract inputs directly from the batch dictionary
                input_data = {
                    input_name: tensor.numpy() for input_name, tensor in batch_data.items()
                }
                
                fp32_outputs = self.fp32_session.run(self.outputs, input_data)
                sim_outputs = self.sim_model.session.run(None, input_data)
                
                # 3. Calculate and accumulate metrics per output
                for output_idx, output_name in enumerate(self.outputs):
                    fp32_output = fp32_outputs[output_idx]
                    sim_output = sim_outputs[output_idx]
                    
                    # Calculate MSE
                    mse = float(np.mean((fp32_output - sim_output)**2))
                    
                    # Calculate NMSE (with safeguard against division by zero)
                    fp32_mean_sq = float(np.mean(fp32_output**2))
                    nmse = float(mse / fp32_mean_sq) if fp32_mean_sq != 0 else 0.0
                    
                    # Calculate Cosine Similarity (with safeguard against division by zero)
                    dot_product = float(np.dot(fp32_output.flatten(), sim_output.flatten()))
                    norm_fp32 = np.linalg.norm(fp32_output)
                    norm_sim = np.linalg.norm(sim_output)
                    
                    if norm_fp32 == 0 or norm_sim == 0:
                        cosine_sim = 0.0
                    else:
                        cosine_sim = float(dot_product / (norm_fp32 * norm_sim))
                    
                    # Accumulate the batch metrics
                    accumulated_metrics[output_name]["mse"] += mse
                    accumulated_metrics[output_name]["nmse"] += nmse
                    accumulated_metrics[output_name]["cosine_sim"] += cosine_sim

            # 4. Average the accumulated metrics across all batches
            accuracy_metrics = {}
            for output_name in self.outputs:
                accuracy_metrics[output_name] = {
                    "mse": accumulated_metrics[output_name]["mse"] / num_batches,
                    "nmse": accumulated_metrics[output_name]["nmse"] / num_batches,
                    "cosine_sim": accumulated_metrics[output_name]["cosine_sim"] / num_batches
                }
                
            return accuracy_metrics

        
        


        


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx_path", type=str, required=True)
    parser.add_argument("--aimet_config", type=str, required=True)
    parser.add_argument("--io_config", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--activation_bw", type=int, default=8)
    parser.add_argument("--param_bw", type=int, default=8)
    parser.add_argument("--group_nodes", action="store_true")
    parser.add_argument("--output_path", type=str, default="sensitivity.yaml")
    args = parser.parse_args()
    io_config = yaml.safe_load(open(args.io_config))[args.model_name]
    auto_mixed_precision = AutoMixedPrecison(args.onnx_path,args.aimet_config,io_config,args.activation_bw,args.param_bw,args.group_nodes)
    sensitivity = auto_mixed_precision.analyze_model()
    # Save results as yaml
    with open(args.output_path, 'w') as f:
        yaml.dump(sensitivity, f)