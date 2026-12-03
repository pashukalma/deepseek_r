# deepseek_r
build, train deepseek

Build a mini DeepSeek model focusing on key technical innovations to give a deep, practical understanding of modern LLM architecture and training. This is a hands-on process to implement and adapt the state-of-the-art AI techniques.


The repository is meant to provide a deep dive into the **DeepSeek-V3** architecture, specifically focusing on its two most significant innovations: Multi-Head Latent Attention (MLA) and DeepSeek-MoE. 

**Core Architecture** 
Four Stages of Design: From KV Cache foundations to Reasoning and Distillation.
- Multi-Head Latent Attention (**MLA**) (ds_mla.ipynb)
- Mixture of Experts (**MoE**) Foundations (ds_moe_standard.ipynb, ds_moe.ipynb)
- **DeepSeek-MoE**: Advanced Implementation (ds_moe_deepseek.ipynb). 
**Training workflow** from tokenization, data processing, mixed precision to benchmarks and parameter efficiency metrics.


#### DeepSeek Core Architecture

The architecture is divided in four stages for design and imlementation.
- **Key-Value Cache**: Establishing memory efficiency through Multi-Query (MQA) and Grouped-Query Attention (GQA).
- DS Core Architecture with **MultiHead Latent Attention (MLA)** and **Mixture of Models (MoE)**
- Foundational Model with **Multi Token Prediction (MTP), FP8, Dual Pipe Parallelism**
- **Post Training** - Reasoning and Distillation.

#### Key-Value Cache, MQA, GQA

KV Cache serves as the foundation for all subseqeunt attention optimizations in DS models. A design technique to achieve the remarkable balance of quality and efficiency at scale. It reduces the computational cost of autoregressive generation, and in memory-computation tradeoff exemplifies an essential engineering principle. MQA and GQA build directly on the KV cache foundation further optimizing memory usage while maintaining quality.

#### The Multi-Head Latent Attention** (**MLA**)

MLA is a significant architecture innovation in the attention mechanism design addressing the challenges with memory and preserving the model quality. MLA compresses for storage and decompreses for use, decouples content-position architecture and trades the computation (up-projection) for decreased memory usage. These innovations enable technical sepcifications (671B parameters, 128K context window), and change what is possible with LLMs including extended reasoning over long documents, improved memory retrieval and cost-effective deployment. 

#### Mixture of Experts

**Mixture of Experts** (**MoE**) address the challenge with large language models reaching into hundreds of billions that present significant challenges with the inferece,

MOE design employs multiple specialized neural networks (experts) and a routing mechanism to direct different inputs to appropriate experts.  MOE approach allows to scale to enormous parameters and keep the computational costs manageable. **DeepSeek** **MoE** architecture includes **Shared experts** active for all tokens, **Routed experts** selectively acivated based on tokens and Load balancing. **What makes DeepSeek MoE different** is the hybrid expert design as a combination of shared generalists and specialized routed experts that allow for an effective balanced computations, no auxiliary loss for the router to focus on performance, and the expert specialization to allow for more specialization based on token patterns.

Overall the DeepSeek MoE approach gives meaningful benefits that would scale the model size, better parameter efficiency, faster training and inference, and optimization.