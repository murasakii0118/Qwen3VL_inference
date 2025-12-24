#include <arg.h>
#include <common.h>
#include <llama.h>
#include <mtmd.h>
#include <mtmd-helper.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>
#include<iostream>

//tips:你可以调整imagepath和增加<__image__>标志数来实现推理多张图片
//注意，qwen3支持的图像token数最大为16384

std::string vlmInference(std::string vlmodel,std::string mmproj,std::string prompt,std::string imagePath){
    llama_backend_init();
    common_params params;
    params.model.path = vlmodel;
    params.mmproj.path = mmproj;
    params.prompt = u8"<__image__>\n" + std::string(prompt);
    params.n_predict = 8192;    //最大生成长度
    params.image.push_back(imagePath);
    int n_predict = params.n_predict;
    llama_numa_init(params.numa);

    //手动初始化后端
    ggml_backend_reg_t reg = ggml_backend_load("ggml-cuda.dll");
    ggml_backend_reg_t cpu_reg = ggml_backend_cpu_reg();
    if (!(reg && cpu_reg)){std::cerr << "ggml_backend_t failed";}
    ggml_backend_register(reg);
    ggml_backend_register(cpu_reg);
    
    //文本模型加载
    llama_model_params model_params = common_model_params_to_llama(params);
    llama_model *model = llama_model_load_from_file(params.model.path.c_str(), model_params);
    if (model == NULL) {
        std::cout << 5 << ": error: unable to load model\n";
        return nullptr;
    }
    mtmd_context_params mparams = mtmd_context_params_default();
    mparams.use_gpu          = params.mmproj_use_gpu;
    mparams.print_timings    = true;
    mparams.n_threads        = params.cpuparams.n_threads;
    mparams.flash_attn_type  = params.flash_attn_type;
    mparams.warmup           = params.warmup;
    mparams.image_min_tokens = 1024;
    mparams.image_max_tokens = 8192;       //图像使用最大的token

    //加载视觉
    mtmd_context *ctx_vision = mtmd_init_from_file(params.mmproj.path.c_str(),model,mparams
    );
    if (!ctx_vision) {
        std::cout << "Failed to load vision model from " << params.mmproj.path.c_str() << "\n";
        return nullptr;
    }
    std::vector<mtmd_bitmap*> bitmaps;
    mtmd_bitmap *bmp = mtmd_helper_bitmap_init_from_file(ctx_vision, params.image[0].c_str());
    bitmaps.push_back(bmp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    mtmd_input_text text;
    text.text = params.prompt.c_str();
    text.add_special = true;  // 添加特殊token
    text.parse_special = true;
    mtmd_input_chunks *chunks = mtmd_input_chunks_init();

    // 将图像和文本一起tokenize
    int32_t res = mtmd_tokenize(
        ctx_vision,
        chunks,
        &text,
        const_cast<const mtmd_bitmap**>(bitmaps.data()),
        bitmaps.size()
    );
    if (res != 0) {
        std::cout << "Unable to tokenize prompt with images, res =" << res << "\n";
        return nullptr;
    }
    mtmd_bitmap_free(bitmaps[0]);
    bitmaps.clear();
    const int n_kv_req = 12288; 
    llama_context_params ctx_params = common_context_params_to_llama(params);
    ctx_params.n_ctx   = n_kv_req;
    ctx_params.n_batch = 2048;  
    
    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (ctx == NULL) {
        std::cout << __func__ << " error: failed to create the llama_context\n";
        return nullptr;
    }
    llama_pos n_past = 0;
    if (mtmd_helper_eval_chunks(
        ctx_vision,
        ctx,  // llama_context
        chunks,
        n_past,
        0,     // seq_id
        ctx_params.n_batch,
        true,  // logits_last
        &n_past
    )) {
        std::cout << __func__ << "Unable to eval prompt with images\n";
        return nullptr;
    }
    mtmd_input_chunks_free(chunks);
    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = false;

    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl,
        llama_sampler_init_top_k(params.sampling.top_k));
    llama_sampler_chain_add(smpl,
        llama_sampler_init_top_p(params.sampling.top_p, params.sampling.min_keep));
    llama_sampler_chain_add(smpl,
        llama_sampler_init_temp (params.sampling.temp));
    llama_sampler_chain_add(smpl,
        llama_sampler_init_dist (params.sampling.seed));
    llama_batch batch = llama_batch_init(1, 0, 1);
    
    std::string s = u8"";
    // 主生成循环
    int n_cur = n_past;

    while (n_cur < n_predict) {
        // 采样下一个token
        llama_token new_token_id = llama_sampler_sample(smpl, ctx, -1);
        
        if (llama_vocab_is_eog(vocab, new_token_id)) {
            std::cout << "\n";
            break;
        }

        // 输出token
        auto t = common_token_to_piece(ctx, new_token_id);
        s += t;
        // 准备下一个批次的评估
        common_batch_clear(batch);
        common_batch_add(batch, new_token_id, n_cur, {0}, true);
        
        if (llama_decode(ctx, batch) != 0) {
            std::cout << __func__ << ": llama_decode() failed\n";
            break;
        }
        n_cur++;
    }
    std::fflush(stdout);
    llama_sampler_free(smpl);
    llama_batch_free(batch);
    mtmd_free(ctx_vision);      // 如果用了视觉模块
    llama_free(ctx);            // llama context
    llama_model_free(model);    // model weights
    ggml_backend_unload(cpu_reg);
    ggml_backend_unload(reg);
    llama_backend_free();
    return s;
}
