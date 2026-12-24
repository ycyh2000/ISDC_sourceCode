import sys
import time

import torch
import torch.nn as nn
import json
import cupy as cp

from quant import *
from sparsegpt import *
from modelutils import *
from generator import *
from ISDC import *
import matplotlib.pyplot as plt
from nvCOMP import *
import numpy as np

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

try:
    import wandb
    has_wandb = True
except:
    has_wandb = False 


def compress_model_weights(param, layer_name, N_value=128, M_value=256, bit_width=10, element_size = 2):
    """
    Compress model weights using ISDC algorithm

    Args:
        param: Weight tensor to compress
        layer_name: Name of the layer for logging
        N_value: N value for N:M pruning
        M_value: M value for N:M pruning
        bit_width: Bit width for mant
        element_size: float16,bflpat16 = 2 ,float32 = 4
    """

    # Get N:M structured format
    sorted_matrix, sorted_index = addIndex(param.data, N_value, M_value)

    # Extract sign, exp, mant from float
    sign, exp, mant = extract_float_parts(sorted_matrix, sorted_matrix.dtype)

    # # Sort (mant, sign, exp, index) according to the value of mant
    # # Performance testing
    # start_time = time.perf_counter()
    # for i in range(1):
    #     mant, sign, exp, index = sort_matrices(
    #         mant,
    #         sign=sign,
    #         exp=exp,
    #         index=sorted_index,
    #         use_torch=True,
    #         use_gpu=(device == 'cuda')
    #     )
    # cp.cuda.Stream.null.synchronize()
    # end_time = time.perf_counter()
    #
    # # Calculate average decompression time
    # total_time_ms = (end_time - start_time) * 1000
    # avg_decompression_time_ms = total_time_ms / 1
    #
    # print(f"Average decompression time: {avg_decompression_time_ms:.4f} ms")

    mant, sign, exp, index = sort_matrices(
        mant,
        sign=sign,
        exp=exp,
        index=sorted_index,
        use_torch=True,
        use_gpu=(device == 'cuda')
    )

    # Compute entropy of components
    # print("Computing entropy of components...")
    # entropy_sorted = compute_entropy(sorted_matrix.flatten().cpu().numpy())
    # print(f"Entropy of sorted_matrix: {entropy_sorted}")

    entropy_exp = compute_entropy(exp.flatten().cpu().numpy())
    print(f"Entropy of exponent component: {entropy_exp}")

    entropy_mant = compute_entropy(mant.flatten().cpu().numpy())
    print(f"Entropy of mantissa component: {entropy_mant}")

    # 1. Compress mantissa using ISDC
    # print("Compressing mantissa using ISDC...")
    mant_diff_result, mant_bit_result = compute_difference_and_bit_requirements(
        mant,
        use_torch=True,
        device=device
    )

    value_matrix, width_matrix, base_width = weightMatrixWidthGet(mant_diff_result, N_value, M_value, bit_width)

    print("width_matrix = ", width_matrix)
    print("base_width = ",base_width)


    data_width_str, weight_data_str = weight_int_to_binary(value_matrix, width_matrix, base_width)
    rowNum = math.ceil(width_matrix.shape[0] / param.shape[0])
    startAddr = cal_addr(width_matrix, rowNum)

    data_width_bytes_list, data_width_original_length = bitstream_to_uint32_lsb_first(data_width_str)
    weight_data_bytes_list, weight_data_original_length = bitstream_to_uint32_lsb_first(weight_data_str)

    data_width_bytes = (data_width_original_length + 31) // 32
    weight_data_bytes = (weight_data_original_length + 31) // 32

    mant_compressed_storage = data_width_bytes + weight_data_bytes + len(startAddr) * 4
    # print(f"Data width bitstream: {data_width_original_length} bits, {data_width_bytes} bytes")
    # print(f"Weight data bitstream: {weight_data_original_length} bits, {weight_data_bytes} bytes")
    # print(f"Start addresses: {len(startAddr) * 4} bytes")
    # print(f"Mantissa compressed storage: {mant_compressed_storage} bytes")

    mant_data_to_save = {
        "data_width_bitstream": data_width_bytes_list,
        "weight_data_bitstream": weight_data_bytes_list,
        "group_start_addr": startAddr
    }

    with open(f"{layer_name.replace('.', '_')}_mant_compressed_data.json", "w") as f:
        json.dump(mant_data_to_save, f, indent=2)

    # print("Mantissa compression completed.")

    # 2. Compress exponent using Huffman (DFloat)
    # print("Compressing exponent using Huffman (DFloat)...")
    encoded_package = compress_matrix(exp, rowNum)

    exp_bytes_list, exp_original_length = bitstream_to_uint32_lsb_first(encoded_package["bitstream"])
    exp_bytes = (exp_original_length + 31) // 32
    exp_compressed_storage = exp_bytes + len(encoded_package['group_start_addr']) * 4

    # print(f"Exponent bitstream: {exp_original_length} bits, {exp_bytes} bytes")
    # print(f"Group start addresses: {len(encoded_package['group_start_addr']) * 4} bytes")
    # print(f"Exponent compressed storage: {exp_compressed_storage} bytes")

    exp_data_to_save = {
        "bitstream": exp_bytes_list,
        "huffman_table": encoded_package["codebook"],
        "shape": encoded_package["shape"],
        "row_group_size": encoded_package["row_group_size"],
        "group_start_addr": encoded_package["group_start_addr"]
    }

    with open(f"{layer_name.replace('.', '_')}_exp_compressed_data.json", "w") as f:
        json.dump(exp_data_to_save, f, indent=2)

    # print("Exponent compression completed.")

    # 3. Compress sign to bitstream bytes
    # print("Compressing sign component...")
    sign_bitstream = matrix_to_bitstream(sign)
    sign_bytes_list, sign_original_length = bitstream_to_uint32_lsb_first(sign_bitstream)
    sign_bytes = (sign_original_length + 31) // 32
    sign_compressed_storage = sign_bytes

    # print(f"Sign bitstream: {sign_original_length} bits, {sign_bytes} bytes")
    # print(f"Sign compressed storage: {sign_compressed_storage} bytes")

    sign_data_to_save = {
        "bitstream": sign_bytes_list
    }
    with open(f"{layer_name.replace('.', '_')}_sign_compressed_data.json", "w") as f:
        json.dump(sign_data_to_save, f, indent=2)
    # print("Sign compression completed.")

    # Calculate and display compression statistics
    # print("\nCompression Statistics:")
    # print("-" * 40)
    overall_storage = param.shape[0] * param.shape[1] * (N_value / M_value) * element_size  # float16
    # print(f"Original storage (float16): {overall_storage} bytes")

    DFloat11_storage = (param.shape[0] * param.shape[1] * (N_value / M_value) * (bit_width + 1)) // 8 + exp_compressed_storage
    # print(f"DFloat16 storage: {DFloat16_storage} bytes")

    ISDC_storage = mant_compressed_storage + exp_compressed_storage + sign_compressed_storage
    # print(f"ISDC compressed storage: {ISDC_storage} bytes")

    compression_ratio = overall_storage / ISDC_storage if ISDC_storage > 0 else 0
    # print(f"Compression ratio: {compression_ratio:.2f}x")

    return {
        "layer_name": layer_name,
        "original_size": overall_storage,
        "isdc_size": ISDC_storage,
        "DFloat11_size": DFloat11_storage,
        "compression_ratio": compression_ratio
    }

def compress_model_weights_by_nvcomp(param, layer_name, N_value=128, M_value=256, bit_width=10, element_size = 2):
    """
    Compress model weights using ISDC algorithm

    Args:
        param: Weight tensor to compress
        layer_name: Name of the layer for logging
        N_value: N value for N:M pruning
        M_value: M value for N:M pruning
        bit_width: Bit width for mant
        element_size: float16,bflpat16 = 2 ,float32 = 4
    """

    # Get N:M structured format
    sorted_matrix, sorted_index = addIndex(param.data, N_value, M_value)

    results = compress_matrix_with_algorithms(
        matrix=sorted_matrix,
        algorithms=["LZ4", "Snappy", "GDeflate", "Deflate", "Bitcomp", "ANS", "Zstd"],  # Optional: specify algorithms
        save_to_disk=True,
        output_dir="./compressed_results",
        base_filename="mobydick",
        iterations=100,
        warmup_iterations=100,
        data_width=bit_width
    )

def compress_model_indexs_by_nvcomp(param, layer_name, N_value=128, M_value=256, bit_width=10, element_size = 2):
    """
    Compress model weights using ISDC algorithm

    Args:
        param: Weight tensor to compress
        layer_name: Name of the layer for logging
        N_value: N value for N:M pruning
        M_value: M value for N:M pruning
        bit_width: Bit width for mant
        element_size: float16,bflpat16 = 2 ,float32 = 4
    """

    # Get N:M structured format
    sorted_matrix, sorted_index = addIndex(param.data, N_value, M_value)
    # Extract sign, exp, mant from float
    sign, exp, mant = extract_float_parts(sorted_matrix, sorted_matrix.dtype)

    # Sort (mant, sign, exp, index) according to the value of mant
    mant, sign, exp, index = sort_matrices(
        mant,
        sign=sign,
        exp=exp,
        index=sorted_index,
        use_torch=True,
        use_gpu=(device == 'cuda')
    )

    results = compress_matrix_with_algorithms(
        matrix=sorted_index.to(torch.int8),
        algorithms=["LZ4", "Snappy", "GDeflate", "Deflate", "Bitcomp", "ANS", "Zstd"],  # Optional: specify algorithms
        save_to_disk=True,
        output_dir="./compressed_results",
        base_filename="mobydick",
        iterations=100,
        warmup_iterations=100,
        data_width=bit_width
    )

    results = compress_matrix_with_algorithms(
        matrix=index.to(torch.int8),
        algorithms=["LZ4", "Snappy", "GDeflate", "Deflate", "Bitcomp", "ANS", "Zstd"],  # Optional: specify algorithms
        save_to_disk=True,
        output_dir="./compressed_results",
        base_filename="mobydick",
        iterations=100,
        warmup_iterations=100,
        data_width=bit_width
    )

def compress_model_weights_only_mant(param, layer_name, N_value=128, M_value=256, bit_width=10, element_size = 2):
    """
    Compress model weights using ISDC algorithm

    Args:
        param: Weight tensor to compress
        layer_name: Name of the layer for logging
        N_value: N value for N:M pruning
        M_value: M value for N:M pruning
        bit_width: Bit width for mant
        element_size: float16,bflpat16 = 2 ,float32 = 4
    """
    # Get N:M structured format
    sorted_matrix, sorted_index = addIndex(param.data, N_value, M_value)

    # Extract sign, exp, mant from float
    sign, exp, mant = extract_float_parts(sorted_matrix, sorted_matrix.dtype)

    results = compress_matrix_with_algorithms(
        matrix=mant.to(torch.int32),
        algorithms=["LZ4", "Snappy", "GDeflate", "Deflate", "Bitcomp", "ANS", "Zstd"],  # Optional: specify algorithms
        save_to_disk=True,
        output_dir="./compressed_results",
        base_filename="mobydick",
        iterations=100,
        warmup_iterations=100,
        data_width=bit_width
    )

    # Sort (mant, sign, exp, index) according to the value of mant
    mant, sign, exp, index = sort_matrices(
        mant,
        sign=sign,
        exp=exp,
        index=sorted_index,
        use_torch=True,
        use_gpu=(device == 'cuda')
    )

    mant_diff_result, mant_bit_result = compute_difference_and_bit_requirements(
        mant,
        use_torch=True,
        device=device
    )

    value_matrix, width_matrix, base_width = weightMatrixWidthGet(mant_diff_result, N_value, M_value, bit_width)

    data_width_str, weight_data_str = weight_int_to_binary(value_matrix, width_matrix, base_width)
    rowNum = math.ceil(width_matrix.shape[0] / param.shape[0])
    startAddr = cal_addr(width_matrix, rowNum)

    data_width_bytes_list, data_width_original_length = bitstream_to_uint32_lsb_first(data_width_str)
    weight_data_bytes_list, weight_data_original_length = bitstream_to_uint32_lsb_first(weight_data_str)

    data_width_bytes = (data_width_original_length + 31) // 32
    weight_data_bytes = (weight_data_original_length + 31) // 32

    mant_compressed_storage = data_width_bytes + weight_data_bytes + len(startAddr) * 4
    # print(f"Data width bitstream: {data_width_original_length} bits, {data_width_bytes} bytes")
    # print(f"Weight data bitstream: {weight_data_original_length} bits, {weight_data_bytes} bytes")
    # print(f"Start addresses: {len(startAddr) * 4} bytes")
    # print(f"Mantissa compressed storage: {mant_compressed_storage} bytes")

    mant_data_to_save = {
        "data_width_bitstream": data_width_bytes_list,
        "weight_data_bitstream": weight_data_bytes_list,
        "group_start_addr": startAddr
    }



    with open(f"{layer_name.replace('.', '_')}_mant_compressed_data.json", "w") as f:
        json.dump(mant_data_to_save, f, indent=2)

    overall_storage = (param.shape[0] * param.shape[1] * (N_value / M_value) * bit_width) // 8
    # print(f"Original storage (float16): {overall_storage} bytes")

    ISDC_storage = mant_compressed_storage
    # print(f"ISDC compressed storage: {ISDC_storage} bytes")

    compression_ratio = overall_storage / ISDC_storage if ISDC_storage > 0 else 0
    # print(f"Compression ratio: {compression_ratio:.2f}x")

    return {
        "layer_name": layer_name,
        "original_size": overall_storage,
        "isdc_size": ISDC_storage,
        "DFloat11_size": -1,
        "compression_ratio": compression_ratio,
        "nvcomp": results
    }

def compress_model_weights_only_mant_add_nvcomp(param, layer_name, N_value=128, M_value=256, bit_width=10, element_size = 2):
    """
    Compress model weights using ISDC algorithm

    Args:
        param: Weight tensor to compress
        layer_name: Name of the layer for logging
        N_value: N value for N:M pruning
        M_value: M value for N:M pruning
        bit_width: Bit width for mant
        element_size: float16,bflpat16 = 2 ,float32 = 4
    """
    # Get N:M structured format
    sorted_matrix, sorted_index = addIndex(param.data, N_value, M_value)

    # Extract sign, exp, mant from float
    sign, exp, mant = extract_float_parts(sorted_matrix, sorted_matrix.dtype)

    # Sort (mant, sign, exp, index) according to the value of mant
    mant, sign, exp, index = sort_matrices(
        mant,
        sign=sign,
        exp=exp,
        index=sorted_index,
        use_torch=True,
        use_gpu=(device == 'cuda')
    )

    print("################index####################")
    print(index)

    mant_diff_result, mant_bit_result = compute_difference_and_bit_requirements(
        mant,
        use_torch=True,
        device=device
    )

    # print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~comparsion~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
    # print(mant)
    # print(mant_diff_result)
    # print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~comparsion~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
    results = compress_matrix_with_algorithms(
        matrix=mant_diff_result.to(torch.int32),
        algorithms=["LZ4", "Snappy", "GDeflate", "Deflate", "Bitcomp", "ANS", "Zstd"],  # Optional: specify algorithms
        save_to_disk=True,
        output_dir="./compressed_results",
        base_filename="mobydick",
        iterations=100,
        warmup_iterations=100,
        data_width=bit_width
    )


    return {
        "nvcomp": results
    }

def compress_model_weights_only_mant_without_sorting(param, layer_name, N_value=128, M_value=256, bit_width=10, element_size = 2):
    """
    Compress model weights using ISDC algorithm

    Args:
        param: Weight tensor to compress
        layer_name: Name of the layer for logging
        N_value: N value for N:M pruning
        M_value: M value for N:M pruning
        bit_width: Bit width for mant
        element_size: float16,bflpat16 = 2 ,float32 = 4
    """
    # Get N:M structured format
    sorted_matrix, sorted_index = addIndex(param.data, N_value, M_value)

    # Extract sign, exp, mant from float
    sign, exp, mant = extract_float_parts(sorted_matrix, sorted_matrix.dtype)

    mant_diff_result, mant_bit_result = compute_difference_and_bit_requirements(
        mant,
        use_torch=True,
        device=device
    )

    value_matrix, width_matrix, base_width = weightMatrixWidthGet(mant_diff_result, N_value, M_value, bit_width, sort = False)
    # print("value_matrix is ", value_matrix)
    # print("width_matrix is ", width_matrix)
    # print("base_width is ", base_width)
    value_matrix.fill_(0)

    data_width_str, weight_data_str = weight_int_to_binary(value_matrix, width_matrix, base_width)
    rowNum = math.ceil(width_matrix.shape[0] / param.shape[0])
    startAddr = cal_addr(width_matrix, rowNum)

    data_width_bytes_list, data_width_original_length = bitstream_to_uint32_lsb_first(data_width_str)
    weight_data_bytes_list, weight_data_original_length = bitstream_to_uint32_lsb_first(weight_data_str)

    data_width_bytes = (data_width_original_length + 31) // 32
    weight_data_bytes = (weight_data_original_length + 31) // 32

    mant_compressed_storage = data_width_bytes + weight_data_bytes + len(startAddr) * 4
    # print(f"Data width bitstream: {data_width_original_length} bits, {data_width_bytes} bytes")
    # print(f"Weight data bitstream: {weight_data_original_length} bits, {weight_data_bytes} bytes")
    # print(f"Start addresses: {len(startAddr) * 4} bytes")
    # print(f"Mantissa compressed storage: {mant_compressed_storage} bytes")

    mant_data_to_save = {
        "data_width_bitstream": data_width_bytes_list,
        "weight_data_bitstream": weight_data_bytes_list,
        "group_start_addr": startAddr
    }

    with open(f"{layer_name.replace('.', '_')}_mant_compressed_data.json", "w") as f:
        json.dump(mant_data_to_save, f, indent=2)

    overall_storage = (param.shape[0] * param.shape[1] * (N_value / M_value) * bit_width) // 8
    # print(f"Original storage (float16): {overall_storage} bytes")

    ISDC_storage = mant_compressed_storage
    # print(f"ISDC compressed storage: {ISDC_storage} bytes")

    compression_ratio = overall_storage / ISDC_storage if ISDC_storage > 0 else 0
    # print(f"Compression ratio: {compression_ratio:.2f}x")

    return {
        "layer_name": layer_name,
        "original_size": overall_storage,
        "isdc_size": ISDC_storage,
        "DFloat11_size": -1,
        "compression_ratio": compression_ratio
    }


def get_opt(model, path=None):
    import torch
    def skip(*args, **kwargs):
        pass
    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip
    from transformers import OPTForCausalLM
    if path!=None:
        model = OPTForCausalLM.from_pretrained(path)
        model.seqlen = model.config.max_position_embeddings
    else:
        model = OPTForCausalLM.from_pretrained(model, torch_dtype=torch.float16)
        model.seqlen = model.config.max_position_embeddings
    return model

@torch.no_grad()
def opt_sequential(model, dataloader, dev):
    print('Starting ...')

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.decoder.layers

    model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(dev) 
    model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(dev)
    if hasattr(model.model.decoder, 'project_out') and model.model.decoder.project_out:
        model.model.decoder.project_out = model.model.decoder.project_out.to(dev) 
    if hasattr(model.model.decoder, 'project_in') and model.model.decoder.project_in:
        model.model.decoder.project_in = model.model.decoder.project_in.to(dev) 
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {'i': 0, 'attention_mask': None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            raise ValueError
    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.cpu()
    model.model.decoder.embed_positions = model.model.decoder.embed_positions.cpu()
    if hasattr(model.model.decoder, 'project_out') and model.model.decoder.project_out:
        model.model.decoder.project_out = model.model.decoder.project_out.cpu()
    if hasattr(model.model.decoder, 'project_in') and model.model.decoder.project_in:
        model.model.decoder.project_in = model.model.decoder.project_in.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache['attention_mask']

    print('Ready.')

    for i in range(len(layers)):
        layer = layers[i].to(dev)

        subset = find_layers(layer)
        
        gpts = {}
        for name in subset:
            if (not (args.minlayer <= i < args.maxlayer and args.prune_only in name)) == (not args.invert):
              continue
            gpts[name] = SparseGPT(subset[name])
            if args.wbits < 16:
                gpts[name].quantizer = Quantizer()
                gpts[name].quantizer.configure(
                    args.wbits, perchannel=True, sym=False, mse=False
                )

        def add_batch(name):
            def tmp(_, inp, out):
                gpts[name].add_batch(inp[0].data, out.data)
            return tmp
        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
        for h in handles:
            h.remove()

        for name in gpts:
            print(i, name)
            print('Pruning ...')
            sparsity = args.sparsity
            gpts[name].fasterprune(
                sparsity, prunen=args.prunen, prunem=args.prunem, percdamp=args.percdamp, blocksize=args.blocksize
            )
            gpts[name].free()

        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]

        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    model.config.use_cache = use_cache

@torch.no_grad()
def opt_eval(model, testenc, dev, dataset: str, log_wandb: bool = False):
    print('Evaluating ...')

    testenc = testenc.input_ids
    nsamples = testenc.numel() // model.seqlen

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.decoder.layers

    model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(dev)
    model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(dev)
    if hasattr(model.model.decoder, 'project_out') and model.model.decoder.project_out:
        model.model.decoder.project_out = model.model.decoder.project_out.to(dev) 
    if hasattr(model.model.decoder, 'project_in') and model.model.decoder.project_in:
        model.model.decoder.project_in = model.model.decoder.project_in.to(dev) 
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {'i': 0, 'attention_mask': None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            raise ValueError
    layers[0] = Catcher(layers[0])
    for i in range(nsamples):
        batch = testenc[:, (i * model.seqlen):((i + 1) * model.seqlen)].to(dev)
        try:
            model(batch)
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.cpu()
    model.model.decoder.embed_positions = model.model.decoder.embed_positions.cpu()
    if hasattr(model.model.decoder, 'project_out') and model.model.decoder.project_out:
        model.model.decoder.project_out = model.model.decoder.project_out.cpu()
    if hasattr(model.model.decoder, 'project_in') and model.model.decoder.project_in:
        model.model.decoder.project_in = model.model.decoder.project_in.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache['attention_mask']

    for i in range(len(layers)):
        print(i)
        layer = layers[i].to(dev)

        if args.gmp:
            subset = find_layers(layer)
            for name in subset:
                W = subset[name].weight.data
                thresh = torch.sort(torch.abs(W.flatten()))[0][int(W.numel() * args.sparsity)]
                W.data[torch.abs(W.data) <= thresh] = 0

        for j in range(nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    if model.model.decoder.final_layer_norm is not None:
        model.model.decoder.final_layer_norm = model.model.decoder.final_layer_norm.to(dev)
    if model.model.decoder.project_out is not None:
        model.model.decoder.project_out = model.model.decoder.project_out.to(dev)
    model.lm_head = model.lm_head.to(dev)

    testenc = testenc.to(dev)
    nlls = []
    for i in range(nsamples):
        hidden_states = inps[i].unsqueeze(0)
        if model.model.decoder.final_layer_norm is not None:
            hidden_states = model.model.decoder.final_layer_norm(hidden_states)
        if model.model.decoder.project_out is not None:
            hidden_states = model.model.decoder.project_out(hidden_states)
        lm_logits = model.lm_head(hidden_states)
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testenc[
            :, (i * model.seqlen):((i + 1) * model.seqlen)
        ][:, 1:]
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    print(f"Perplexity: {ppl.item():3f}")
    if log_wandb:
         wandb.log({f'{dataset}/perplexity': ppl.item()})

    model.config.use_cache = use_cache


if __name__ == '__main__':
    import argparse
    from datautils import *

    parser = argparse.ArgumentParser()

    parser.add_argument(
        'model', type=str, 
        help='OPT model to load; pass `facebook/opt-X`.'
    )
    parser.add_argument(
        'dataset', type=str, choices=['wikitext2', 'ptb', 'c4'],
        help='Where to extract calibration data from.'
    )
    parser.add_argument(
        '--seed',
        type=int, default=0, help='Seed for sampling the calibration data.'
    )
    parser.add_argument(
        '--nsamples', type=int, default=128,
        help='Number of calibration data samples.'
    )
    parser.add_argument(
        '--percdamp', type=float, default=.01,
        help='Percent of the average Hessian diagonal to use for dampening.'
    )
    parser.add_argument(
        '--sparsity', type=float, default=0,
        help='Target sparsity'
    )
    parser.add_argument(
        '--prunen', type=int, default=0,
        help='N for N:M pruning.'
    )
    parser.add_argument(
        '--prunem', type=int, default=0,
        help='M for N:M pruning.'
    )
    parser.add_argument(
        '--blocksize', type=int, default=128,
        help='Blocksize to use for adaptive mask selection.'
    )
    parser.add_argument(
        '--gmp', action='store_true',
        help='Whether to run the GMP baseline.'
    )
    parser.add_argument(
        '--wbits', type=int, default=16,
        help='Whether to quantize as well.'
    )
    parser.add_argument(
        '--minlayer', type=int, default=-1,
        help='Prune all layers with id >= this.'
    )
    parser.add_argument(
        '--maxlayer', type=int, default=1000,
        help='Prune all layers with id < this.'
    )
    parser.add_argument(
        '--prune_only', type=str, default='',
        help='Prune only layers that contain this text.'
    )
    parser.add_argument(
       '--invert', action='store_true', 
       help='Invert subset.'
    )
    parser.add_argument(
       '--save', type=str, default='',
       help='Path to saved model.'
    )
    parser.add_argument(
       '--log_wandb', action='store_true',
       help='Whether to log to wandb.'
    )

    args = parser.parse_args()

    # init W&B logging
    if args.log_wandb:
        assert has_wandb, "wandb not installed try `pip install wandb`"
        wandb.init(config=args)

    model = get_opt(args.model)
    model.eval()

    print("model.dtype = ", model.dtype)

    dataloader, testloader = get_loaders(
        args.dataset, nsamples=args.nsamples, seed=args.seed, model=args.model, seqlen=model.seqlen
    )

    if (args.sparsity or args.prunen) and not args.gmp:
        tick = time.time()
        opt_sequential(model, dataloader, DEV)
        for n, p in model.named_parameters():
            print(n, torch.mean((p == 0).float()))
            if 'fc2' in n:
                break
        print(time.time() - tick)

    for dataset in ['wikitext2', 'ptb', 'c4']:
        dataloader, testloader = get_loaders(
            dataset, seed=args.seed, model=args.model, seqlen=model.seqlen
        )
        print(dataset)
        opt_eval(model, testloader, DEV, dataset, args.log_wandb)

    if args.save:
        model.save_pretrained(args.save)

    element_size = 2
    bit_width = 10  #mant storage
    compression_stats = []
    compression_stats_dict = {}
    for name, param in model.named_parameters():
        if ('linear' in name or 'dense' in name or 'fc' in name) and 'bias' not in name:

            # layer_name.replace('.', '_')
            print(f"\n=== Processing layer: {name} ===")
            print(f"Shape: {param.shape}")

            N_value = 2
            M_value = 4

            print(f"{'N:M':<10} {'Original':<12} {'Compressed':<12} {'Ratio':<10}")
            print("-" * 45)

            while N_value <= 128:


                ###########################################################################
                ##~~~~~~~~~~~~~~~~~~~compress model weight (contain exp, sign, mant)~~~~~~~~~~~~~~~~~~~
                #########################################################################
                stats = compress_model_weights(
                    param=param,
                    layer_name=name,
                    N_value=N_value,
                    M_value=M_value,
                    bit_width=bit_width,
                    element_size = element_size
                )
                # compression_stats.append(stats)
                # compression_stats_dict[f"Original"] = stats['original_size']
                # compression_stats_dict[f"DFloat11"] = stats['DFloat11_size']
                # compression_stats_dict[f"{N_value}:{M_value}"] = stats['compression_ratio']

                ###########################################################################
                ##~~~~~~~~~~~~~~~~~~~ compress_model_weights_by_nvcomp (contain exp, sign, mant)~~~~~~~~~~~~~~~~~~~
                #########################################################################
                # stats = compress_model_weights_by_nvcomp(
                #     param=param,
                #     layer_name=name,
                #     N_value=N_value,
                #     M_value=M_value,
                #     bit_width=bit_width,
                #     element_size = element_size
                # )

                ###########################################################################
                ##~~~~~~~~~~~~~~~~~~~ compress_model_index_by_nvcomp (contain exp, sign, mant)~~~~~~~~~~~~~~~~~~~
                #########################################################################
                # stats = compress_model_indexs_by_nvcomp(
                #     param=param,
                #     layer_name=name,
                #     N_value=N_value,
                #     M_value=M_value,
                #     bit_width=8,
                #     element_size = 1
                # )


                ###########################################################################
                ##~~~~~~~~~~~~~~~~~~~compress model weights only mant without sorting~~~~~~~~~~~~~~~~~~~
                ##########################################################################
                # stats = compress_model_weights_only_mant(
                #     param=param,
                #     layer_name=name,
                #     N_value=N_value,
                #     M_value=M_value,
                #     bit_width=bit_width,
                #     element_size=element_size
                # 
                # )
                # compression_stats.append(stats)
                # compression_stats_dict[f"Original"] = stats['original_size']
                # compression_stats_dict[f"DFloat11"] = stats['DFloat11_size']
                # compression_stats_dict[f"{N}:{M}"] = stats['compression_ratio']


                ###########################################################################
                ##~~~~~~~~~~~~~~~~~~~compress model weights only mant without sorting~~~~~~~~~~~~~~~~~~~
                ##########################################################################
                # stats = compress_model_weights_only_mant_without_sorting(
                #     param=param,
                #     layer_name=name,
                #     N_value=N_value,
                #     M_value=M_value,
                #     bit_width=bit_width,
                #     element_size = element_size
                #
                # )
                # compression_stats.append(stats)
                # compression_stats_dict[f"Original"] = stats['original_size']
                # compression_stats_dict[f"DFloat11"] = stats['DFloat11_size']
                # compression_stats_dict[f"{N}:{M}"] = stats['compression_ratio']



                ###########################################################################
                ##~~~~~~~~~~~~~~~~~~~compress only mant vs ncomp~~~~~~~~~~~~~~~~~~~
                ##########################################################################
                # stats = compress_model_weights_only_mant(
                #     param=param,
                #     layer_name=name,
                #     N_value=N_value,
                #     M_value=M_value,
                #     bit_width=bit_width,
                #     element_size = element_size
                #
                # )
                # compression_stats.append(stats)
                #
                # print("stats = ")
                # print(stats)
                #
                # # Print current result
                # print(f"{N_value}:{M_value:<7} {stats['original_size']:>10.2f} bytes "
                #       f"{stats['isdc_size']:>11.2f} bytes {stats['compression_ratio']:>9.2f}x {stats['DFloat11_size']: > 9.2f}")
                # compression_stats_dict[f"Original"] = stats['original_size']
                # # compression_stats_dict[f"DFloat11"] = stats['DFloat11_size']
                # compression_stats_dict[f"{N_value}:{M_value} LZ4"] = stats['nvcomp'][0]
                # compression_stats_dict[f"{N_value}:{M_value} Snappy"] = stats['nvcomp'][1]
                # compression_stats_dict[f"{N_value}:{M_value} GDeflate"] = stats['nvcomp'][2]
                # compression_stats_dict[f"{N_value}:{M_value} Deflate"] = stats['nvcomp'][3]
                # compression_stats_dict[f"{N_value}:{M_value} Bitcomp"] = stats['nvcomp'][4]
                # compression_stats_dict[f"{N_value}:{M_value} ANS"] = stats['nvcomp'][5]
                # compression_stats_dict[f"{N_value}:{M_value} Zstd"] = stats['nvcomp'][6]
                #
                #
                # stats = compress_model_weights_only_mant_add_nvcomp(
                #     param=param,
                #     layer_name=name,
                #     N_value=N_value,
                #     M_value=M_value,
                #     bit_width=bit_width,
                #     element_size = element_size
                # )
                #
                # compression_stats_dict[f"{N_value}:{M_value} LZ4 ISDC"] = stats['nvcomp'][0]
                # compression_stats_dict[f"{N_value}:{M_value} Snappy ISDC"] = stats['nvcomp'][1]
                # compression_stats_dict[f"{N_value}:{M_value} GDeflate ISDC"] = stats['nvcomp'][2]
                # compression_stats_dict[f"{N_value}:{M_value} Deflate ISDC"] = stats['nvcomp'][3]
                # compression_stats_dict[f"{N_value}:{M_value} Bitcomp ISDC"] = stats['nvcomp'][4]
                # compression_stats_dict[f"{N_value}:{M_value} ANS ISDC"] = stats['nvcomp'][5]
                # compression_stats_dict[f"{N_value}:{M_value} Zstd ISDC"] = stats['nvcomp'][6]


                N_value *= 2
                M_value *= 2

            with open("float32_compression_output.json", "w") as json_file:
                json.dump(compression_stats_dict, json_file, indent=4)

            # Plot and pause after testing all N:M ratios for the current layer
            plt.figure(figsize=(10, 6))
            plot_weight_distribution(param.data.cpu(), "count")
            plt.title(f"{name} - All N:M ratios tested")
            plt.show()

            # Pause and wait for user to press Enter before proceeding to the next layer
            input(f"Finished layer {name}. Press Enter to continue to next layer...")

    print("\nAll tests completed!")