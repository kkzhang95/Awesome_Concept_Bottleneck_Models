# Awesome Concept Bottleneck Models
This repository is the official companion to our survey paper: **Concept Bottleneck Models for Explainable Decision Making: A Survey of Progress, Taxonomy, and Future Directions.**

We aim to systematically organize the rapidly evolving landscape of Concept Bottleneck Models (CBMs), offering a comprehensive collection of core literature, code implementations, and datasets.
The paper can be found here: [Concept Bottleneck Models for Explainable Decision Making: A Survey of Progress, Taxonomy and Future Directions](https://www.researchgate.net/publication/399898851_Concept_Bottleneck_Models_for_Explainable_Decision_Making_A_Survey_of_Progress_Taxonomy_and_Future_Directions)

## 🤝 Contributions & Citation

We welcome contributions from the community! If your paper or any relevant work is missing from this collection, please feel free to submit a [Pull Request](https://github.com/kkzhang95/Awesome_Concept_Bottleneck_Models/pulls) to add it. Your contributions are greatly appreciated and will help keep this repository up to date.

If you find this repository or our survey helpful in your research, we would appreciate it if you could cite our paper:

```bibtex
@inproceedings{ijcai2026p892,
  title     = {Concept Bottleneck Models for Explainable Decision Making: A Survey of Progress, Taxonomy, and Future Directions},
  author    = {Wang, Chunjiang and Li, Fan and Hu, Wenbo and Yan, Rui and Zhang, Kun and Zhou, Shaohua Kevin},
  booktitle = {Proceedings of the Thirty-Fifth International Joint Conference on Artificial Intelligence, {IJCAI-26}},
  publisher = {International Joint Conferences on Artificial Intelligence Organization},
  pages     = {8041--8049},
  year      = {2026},
  month     = {8}
}
```



## What is Concept Bottleneck Models (CBMs)?
Concept Bottleneck Models (CBMs) represent a shift from opaque "black-box" neural networks to interpretable, human-aligned systems. By explicitly decomposing the prediction process into two stages—mapping inputs to human-understandable concepts ($x \rightarrow c$) and then concepts to targets ($c \rightarrow y$)—CBMs offer semantic explanations and enable test-time intervention.


## 🧩 Taxonomy & Framework
We propose a comprehensive taxonomy to organize CBM research along **four primary dimensions**.

<img width="1576" height="454" alt="fig_overview" src="https://github.com/user-attachments/assets/0d0f6919-c723-4a77-a6d7-53ad14cc24bd" />
Figure 1: Overview of the CBM pipeline. The figure illustrates how explicit concepts are acquired, integrated into decision making, intervened
upon, and evaluated to produce interpretable predictions.

### 1. Concept Acquisition
How are the interpretable concepts defined and learned?
- **Manual Annotation:** Expert-defined concepts (e.g., CUB, medical attributes).
- **Dictionary-Based:** Visually grounded concepts filtered from large vocabularies.
- **LLM/VLM-Guided:** Leveraging foundation models to generate hierarchical or descriptive semantics.
- **Visual Prototypes:** Discovering concepts directly from image regions or parts.

### 2. Concept-based Decision Making
How does the bottleneck mediate information flow?
- **Bottleneck Design:** From strict "hard" bottlenecks to "soft," "hybrid," or "residual" designs that balance interpretability and accuracy.
- **Supervision:** Ranging from strong supervision (full concept labels) to weak or unsupervised learning.
- **Model Adaptation:** Methods enabling post-hoc editing or updating of concepts without full retraining.

### 3. Concept Intervention
How can humans interact with the model?
- **Mechanisms:** Modifying scalar values, spatial attention, or using natural language feedback.
- **Correlations:** Handling dependencies between concepts to propagate corrections effectively.
- **Localization:** Identifying *which* concepts allow for the most effective intervention.

### 4. Concept Evaluation
How do we measure success beyond accuracy?
- **Faithfulness:** Do concepts align with true semantic meanings?
- **Sparsity:** Is the concept set minimal and cognitively manageable?
- **Intervenability:** How effectively does the model respond to human corrections?

## 📖 Paper List
#### 2026
| Publication |    Paper Title     |   Code/Project                                                 |
|:----:|-----------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------:|
| AAAI 2026 | [Partially Shared Concept Bottleneck Models](https://arxiv.org/abs/2511.22170) |  [Code](https://github.com/7494zdl/PS-CBM)|
| arXiv 2026 | [Selecting Decision-Relevant Concepts in Reinforcement Learning](https://arxiv.org/abs/2604.04808) |  [Code](https://github.com/naveenr414/concept_decisions)|
| arXiv 2026 | [What Truly Grounds a Concept? Evidence-Aligned Concept Bottleneck Model](https://arxiv.org/abs/2611.37635) | - |
| arXiv 2026 | [Do Concept Bottlenecks See What They Say? Auditing Concept Faithfulness Beyond Accuracy](https://arxiv.org/abs/2612.16532) | - |

#### 2025
| Publication |    Paper Title     |   Code/Project                                                 |
|:----:|-----------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------:|
| PMLR 2025 | [Improving ARDS Diagnosis Through Context-Aware Concept Bottleneck Models](https://arxiv.org/pdf/2508.09719) |  [Code](https://github.com/ai4ai-lab/context-aware-cbms)|
| NeurIPS 2025 | [Sample-efficient Learning of Concepts with Theoretical Guarantees: from Data to Concepts without Interventions](https://arxiv.org/pdf/2502.06536) |  [Code](https://github.com/HiddeFok/sample-efficient-learning-of-concepts)|
| NeurIPS 2025 | [DermaCon-IN: A Multiconcept-Annotated Dermatological Image Dataset of Indian Skin Disorders for Clinical AI Research](https://arxiv.org/pdf/2506.06099) |  [Code](https://github.com/shan4035/DermaCon-IN-code)|
| NeurIPS 2025 | [V-CECE: Visual Counterfactual Explanations via Conceptual Edits](https://arxiv.org/pdf/2509.16567) |-|
| NeurIPS 2025 | [Shortcuts and Identifiability in Concept-based Models from a Neuro-Symbolic Lens](https://arxiv.org/pdf/2502.11245) |-|
| NeurIPS 2025 | [Object Centric Concept Bottlenecks](https://arxiv.org/pdf/2505.24492?) |  [Code](https://github.com/DavSte13/Object-Centric-Concept-Bottlenecks/)|
| NeurIPS 2025 | [Deferring Concept Bottleneck Models: Learning to Defer Interventions to Inaccurate Experts](https://arxiv.org/pdf/2503.16199) |-|
| NeurIPS 2025 | [Bayesian concept bottleneck models with llm priors](https://arxiv.org/pdf/2410.15555) |  [Code](https://github.com/jjfeng/bc-llm)|
| NeurIPS 2025 | [Debugging Concept Bottleneck Models through Removal and Retraining](https://arxiv.org/pdf/2509.21385) |  [Code](https://github.com/ericenouen/cbdebug)|
| NeurIPS 2025 | [Multimodal Concept Bottleneck Models](https://openreview.net/pdf?id=6r2ercqOo8) |-|
| NeurIPS 2025 | [An Analysis of Concept Bottleneck Models: Measuring, Understanding, and Mitigating the Impact of Noisy Annotations](https://arxiv.org/pdf/2505.16705) |-|
| NeurIPS 2025 | [Causally Reliable Concept Bottleneck Models](https://arxiv.org/pdf/2503.04363) |  [Code](https://github.com/gdefe/causally-reliable-cbm)|
| ICCV 2025 | [Towards Safer and Understandable Driver Intention Prediction](https://arxiv.org/pdf/2510.09200) |  [Code](https://mukil07.github.io/VCBM.github.io/)|
| ICCV 2025 | [Intervening in Black Box: Concept Bottleneck Model for Enhancing Human Neural Network Mutual Understanding](https://arxiv.org/pdf/2506.22803) |  [Code](https://github.com/XiGuaBo/CBM-HNMU)|
| ICCV 2025 | [Semi-supervised Concept Bottleneck Models](https://openaccess.thecvf.com/content/ICCV2025/papers/Hu_Semi-supervised_Concept_Bottleneck_Models_ICCV_2025_paper.pdf) |[Code](https://github.com/Skyyyy0920/SSCBM)|
| 2025 | [Interpretable Gastric Cancer Survival Prediction via Concept Bottleneck Model](https://ieeexplore.ieee.org/abstract/document/11137851) |-|
| 2025 | [Automated Genomic Interpretation via Concept Bottleneck Models for Medical Robotics](https://arxiv.org/pdf/2510.01618) |-|
| 2025 | [Graph Integrated Multimodal Concept Bottleneck Model](https://arxiv.org/pdf/2510.00701) |-|
| 2025 | [Zero-shot Concept Bottleneck Models](https://arxiv.org/pdf/2502.09018) |  [Code](https://github.com/yshinya6/zcbm)|
| 2025 | [Chat-CBM: Towards Interactive Concept Bottleneck Models with Frozen Large Language Models](https://arxiv.org/pdf/2509.17522) |-|
| 2025 | [Graph Concept Bottleneck Models](https://arxiv.org/pdf/2508.14255) |-|
| 2025 | [Towards Reasonable Concept Bottleneck Models](https://arxiv.org/pdf/2506.05014) |-|
| 2025 | [There Was Never a Bottleneck in Concept Bottleneck Models](https://arxiv.org/pdf/2506.04877) |  [Code](https://github.com/antonioalmudevar/minimal_cbm)|
| ICML 2025 | [Addressing Concept Mislabeling in Concept Bottleneck Models Through Preference Optimization](https://openreview.net/pdf?id=sQ6lqdjGBX) |  [Code](https://github.com/Emilianopp/ConceptPreferenceOptimization)|
| ICML 2025 | [Editable Concept Bottleneck Models](https://openreview.net/pdf?id=R0R3MRD8vh) |  [Code](https://github.com/kaustpradalab/ECBM)|
| ICLR 2025 | [Adaptive Test-Time Intervention for Concept Bottleneck Models](https://openreview.net/pdf?id=wBygggbUV8) |  [Code](https://github.com/mattyshen/adaptiveTTI)|
| ICLR 2025 | [Preference optimization for concept bottleneck models](https://openreview.net/pdf?id=tRDXAoCrmF) |-|
| ICLR 2025 | [Interpretable Vision-Language Survival Analysis with Ordinal Inductive Bias for Computational Pathology](https://openreview.net/pdf?id=trj2Jq8riA) |  [Code](https://github.com/liupei101/VLSA)|
| ICLR 2025 | [Concept Bottleneck Language Models For Protein Design](https://openreview.net/pdf?id=Yt9CFhOOFe) |-|
| ICLR 2025 | [Concept Bottleneck Large Language Models](https://openreview.net/pdf?id=RC5FPYVQaH) |  [Code](https://github.com/Trustworthy-ML-Lab/CB-LLMs)|
| ICLR 2025 | [Counterfactual Concept Bottleneck Models](https://openreview.net/pdf?id=w7pMjyjsKN) |  [Code](https://github.com/gabriele-dominici/Counterfactual-CBM)|
| ICLR 2025 | [LICORICE: Label-Efficient Concept-Based Interpretable Reinforcement Learning](https://arxiv.org/abs/2407.15786) |  [Code](https://github.com/cuizhuyefei/LICORICE)|
| AAAI 2025 | [Explanation Bottleneck Models](https://arxiv.org/pdf/2409.17663) |  [Code](https://github.com/yshinya6/xbm/)|
| AAAI 2025 | [Interpretable Failure Detection with Human-Level Concepts](https://ojs.aaai.org/index.php/AAAI/article/view/34831) |  [Code](https://github.com/Nyquixt/ORCA)|
| AAAI 2025 | [V2C-CBM: Building Concept Bottlenecks with Vision-to-Concept Tokenizer](https://ojs.aaai.org/index.php/AAAI/article/view/32352) |  [Code](https://github.com/riverback/V2C-CBM)|
| MICCAI 2025 | [RadAlign: Advancing Radiology Report Generation with Vision-Language Concept Alignment](https://papers.miccai.org/miccai-2025/paper/3308_paper.pdf) |  [Code](https://github.com/difeigu/RadAlign)|
| MICCAI 2025 | [Learning Concept-Driven Logical Rules for Interpretable and Generalizable Medical Image Classification](https://papers.miccai.org/miccai-2025/paper/1569_paper.pdf) |  [Code](https://github.com/obiyoag/crl)|
| MICCAI 2025 | [Explain Any Pathological Concept: Discovering Hierarchical Explanations for Pathology Foundation Models](https://papers.miccai.org/miccai-2025/paper/1641_paper.pdf) |-|
| MICCAI 2025 | [CytoSAE: Interpretable Cell Embeddings for Hematology](https://papers.miccai.org/miccai-2025/paper/4885_paper.pdf) |  [Code](https://github.com/dynamical-inference/cytosae)|
| MICCAI 2025 | [SurgX: Neuron-Concept Association for Explainable Surgical Phase Recognition](https://papers.miccai.org/miccai-2025/paper/2547_paper.pdf) |  [Code](https://github.com/ailab-kyunghee/SurgX)|
| MICCAI 2025 | [Concept-induced Graph Perception Model for Interpretable Diagnosis](https://papers.miccai.org/miccai-2025/paper/0253_paper.pdf) |-|
| MICCAI 2025 | [CoPA: Hierarchical Concept Prompting and Aggregating Network for Explainable  Diagnosis](https://papers.miccai.org/miccai-2025/paper/1919_paper.pdf) |  [Code](https://github.com/yihengd/CoPA)|
| MICCAI 2025 | [MCA-RG: Enhancing LLMs with Medical Concept Alignment for Radiology Report  Generation](https://papers.miccai.org/miccai-2025/paper/0297_paper.pdf) |-|
| CVPR 2025 | [Language Guided Concept Bottleneck Models for Interpretable Continual Learning](https://openaccess.thecvf.com/content/CVPR2025/papers/Yu_Language_Guided_Concept_Bottleneck_Models_for_Interpretable_Continual_Learning_CVPR_2025_paper.pdf) |  [Code](https://github.com/FisherCats/CLG-CBM)|
| CVPR 2025 | [Concept Replacer: Replacing Sensitive Concepts in Diffusion Models via Precision Localization](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Concept_Replacer_Replacing_Sensitive_Concepts_in_Diffusion_Models_via_Precision_CVPR_2025_paper.pdf) |  [Code](https://github.com/zhang-lingyun/ConceptReplacer)|
| CVPR 2025 | [Attribute-formed Class-specific Concept Space: Endowing Language Bottleneck Model with Better Interpretability and Scalability](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Attribute-formed_Class-specific_Concept_Space_Endowing_Language_Bottleneck_Model_with_Better_CVPR_2025_paper.pdf) |  [Code](https://github.com/tiggers23/ALBM)|
| CVPR 2025 | [Explaining Domain Shifts in Language: Concept erasing for Interpretable Image Classification](https://openaccess.thecvf.com/content/CVPR2025/papers/Zeng_Explaining_Domain_Shifts_in_Language_Concept_Erasing_for_Interpretable_Image_CVPR_2025_paper.pdf) |  [Code](https://github.com/joeyz0z/LanCE)|
| CVPR 2025 | [CoE: Chain-of-Explanation via Automatic Visual Concept Circuit Description and Polysemanticity Quantification](https://openaccess.thecvf.com/content/CVPR2025/papers/Yu_CoE_Chain-of-Explanation_via_Automatic_Visual_Concept_Circuit_Description_and_Polysemanticity_CVPR_2025_paper.pdf) |  [Code](https://github.com/YuWLong666/CoE)|
| CVPR 2025 | [Discovering Fine-Grained Visual-Concept Relations by Disentangled Optimal Transport Concept Bottleneck Models](https://openaccess.thecvf.com/content/CVPR2025/papers/Xie_Discovering_Fine-Grained_Visual-Concept_Relations_by_Disentangled_Optimal_Transport_Concept_Bottleneck_CVPR_2025_paper.pdf) |-|
| CVPR 2025 | [Precise Fast and Low-cost Concept Erasure in_Value_Space](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_Precise_Fast_and_Low-cost_Concept_Erasure_in_Value_Space__CVPR_2025_paper.pdf) |  [Code](https://github.com/WYuan1001/AdaVD)|
| CVPR 2025 | [Efficient Fine-Tuning and Concept Suppression for Pruned Diffusion Models](https://openaccess.thecvf.com/content/CVPR2025/papers/Shirkavand_Efficient_Fine-Tuning_and_Concept_Suppression_for_Pruned_Diffusion_Models_CVPR_2025_paper.pdf) |  [Code](https://github.com/rezashkv/unlearn-ft)|
| CVPR 2025 | [Self-Evolving Visual Concept Library using Vision-Language Critics](https://openaccess.thecvf.com/content/CVPR2025/papers/Sehgal_Self-Evolving_Visual_Concept_Library_using_Vision-Language_Critics_CVPR_2025_paper.pdf) |  [Code](https://trishullab.github.io/escher-web/)|
| CVPR 2025 | [Concept Lancet: Image Editing with Compositional Representation Transplant](https://openaccess.thecvf.com/content/CVPR2025/papers/Luo_Concept_Lancet_Image_Editing_with_Compositional_Representation_Transplant_CVPR_2025_paper.pdf) |-|
| CVPR 2025 | [Hybrid Concept Bottleneck Models](https://openaccess.thecvf.com/content/CVPR2025/papers/Liu_Hybrid_Concept_Bottleneck_Models_CVPR_2025_paper.pdf) |  [Code](https://github.com/ly1998117/HybridCBM)|
| CVPR 2025 | [Localized Concept Erasure for Text-to-Image Diffusion Models Using Training-Free Gated Low-Rank Adaptation](https://openaccess.thecvf.com/content/CVPR2025/papers/Lee_Localized_Concept_Erasure_for_Text-to-Image_Diffusion_Models_Using_Training-Free_Gated_CVPR_2025_paper.pdf) |  [Code](https://github.com/Hyun1A/GLoCE)|
| CVPR 2025 | [ESC: Erasing Space Concept for Knowledge Deletion](https://openaccess.thecvf.com/content/CVPR2025/papers/Lee_ESC_Erasing_Space_Concept_for_Knowledge_Deletion_CVPR_2025_paper.pdf) |  [Code](https://github.com/KU-VGI/ESC)|
| CVPR 2025 | [Interpretable Generative Models through Post-hoc Concept Bottlenecks](https://openaccess.thecvf.com/content/CVPR2025/papers/Kulkarni_Interpretable_Generative_Models_through_Post-hoc_Concept_Bottlenecks_CVPR_2025_paper.pdf) |  [Code](https://github.com/Trustworthy-ML-Lab/posthoc-generative-cbm)|
| CVPR 2025 | [Discovering Hidden Visual Concepts Beyond Linguistic Input in Infant Learning](https://openaccess.thecvf.com/content/CVPR2025/papers/Ke_Discovering_Hidden_Visual_Concepts_Beyond_Linguistic_Input_in_Infant_Learning_CVPR_2025_paper.pdf) |  [Code](https://github.com/Kexueyi/discover-hidden-visual-concepts)|
| CVPR 2025 | [MC^2: Multi-concept Guidance for Customized Multi-concept Generation](https://openaccess.thecvf.com/content/CVPR2025/papers/Jiang_MC2_Multi-concept_Guidance_for_Customized__Multi-concept_Generation_CVPR_2025_paper.pdf) |  [Code](https://github.com/JIANGJiaXiu/MC-2)|
| CVPR 2025 | [Interactive Medical Image Analysis with Concept-based Similarity Reasoning](https://openaccess.thecvf.com/content/CVPR2025/papers/Huy_Interactive_Medical_Image_Analysis_with_Concept-based_Similarity_Reasoning_CVPR_2025_paper.pdf) |  [Code](https://github.com/tadeephuy/InteractCSR)|
| CVPR 2025 | [Towards Human-Understandable Multi-Dimensional Concept Discovery](https://openaccess.thecvf.com/content/CVPR2025/papers/Grobrugge_Towards_Human-Understandable_Multi-Dimensional_Concept_Discovery_CVPR_2025_paper.pdf) |  [Code](https://github.com/grobruegge/hu-mcd)|
| CVPR 2025 | [ICE: Intrinsic Concept Extraction from a Single Image via Diffusion Models](https://openaccess.thecvf.com/content/CVPR2025/papers/Cendra_ICE_Intrinsic_Concept_Extraction_from_a_Single_Image_via_Diffusion_CVPR_2025_paper.pdf) |  [Code](https://visual-ai.github.io/ice/)|
| CVPR 2025 | [Show and Tell: Visually Explainable Deep Neural Nets via Spatially-Aware Concept Bottleneck Models](https://openaccess.thecvf.com/content/CVPR2025/papers/Benou_Show_and_Tell_Visually_Explainable_Deep_Neural_Nets_via_Spatially-Aware_CVPR_2025_paper.pdf) |[code](https://github.com/itaybenou/show-and-tell)| 
| TMLR 2025 | [Selective Concept Bottleneck Models Without Predefined Concepts](https://openreview.net/pdf?id=uuvujfQXZy) |  [Code](https://openreview.net/forum?id=PMO30TLI4l)|
| 2025 | [ConceptCLIP: Towards Trustworthy Medical AI Via Concept-Enhanced Contrastive Langauge-Image Pre-training](https://arxiv.org/abs/2501.15579) |  [Code](https://github.com/JerrryNie/ConceptCLIP)|

#### 2024
| Publication |    Paper Title     |   Code/Project                                                 |
|:----:|-----------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------:|
| CVPR 2024 | [Incremental Residual Concept Bottleneck Models](https://doi.org/10.1109/cvpr52733.2024.01049) |  [Code](https://github.com/helloscm/res-cbm)|
| 2024 | [Concept-Attention Whitening for Interpretable Skin Lesion Diagnosis](https://arxiv.org/pdf/2404.05997v2) |-|
| MICCAI 2024 | [Aligning human knowledge with visual concepts towards explainable medical image classification](https://arxiv.org/pdf/2406.05596) |[Code](https://github.com/yhygao/Explicd?tab=readme-ov-file)|
| MICCAI 2024 | [Evidential concept embedding models: Towards reliable concept explanations for skin disease diagnosis](https://arxiv.org/pdf/2406.19130) |[Code](https://github.com/obiyoag/evi-CEM)|
| MICCAI 2024 | [Learning a Clinically-Relevant Concept Bottleneck for Lesion Detection in Breast Ultrasound](https://arxiv.org/pdf/2407.00267v1) |[Code](https://github.com/hawaii-ai/bus-cbm)|
| 2024 | [Mask-Free Neuron Concept Annotation for Interpreting Neural Networks in Medical Domain](https://arxiv.org/pdf/2407.11375v1) |  [Code](https://github.com/ailab-kyunghee/mammi)|
| ECCV 2024 | [Discover-then-Name: Task-Agnostic Concept Bottlenecks via Automated Concept Discovery](https://arxiv.org/pdf/2407.14499v2) |  [Code](https://github.com/neuroexplicit-saar/discover-then-name)|
| NeurIPS 2024 | [VLG-CBM: Training Concept Bottleneck Models with Vision-Language Guidance](https://arxiv.org/abs/2408.01432) |  [Code](https://github.com/Trustworthy-ML-Lab/VLG-CBM)|
| LNCS 2024 | [AdaCBM: an Adaptive Concept Bottleneck Model for Explainable and Accurate Diagnosis](https://doi.org/10.48550/arxiv.2105.02410) |  [Code](https://github.com/AIML-MED/AdaCBM)|
| 2024 | [Explain Via Any Concept: Concept Bottleneck Model with Open Vocabulary Concepts](https://doi.org/10.1007/978-3-031-73016-0_8) |-|
| 2024 | [Self-eXplainable AI for Medical Image Analysis: A Survey and New Outlooks](https://arxiv.org/abs/2410.02331) |-|
| 2024 | [Concept Complement Bottleneck Model for Interpretable Medical Image Diagnosis](https://arxiv.org/abs/2410.15446) |-|
| NeurIPS 2024 | [Towards Multi-dimensional Explanation Alignment for Medical Classification](https://proceedings.neurips.cc/paper_files/paper/2024/file/ea370419760b421ce12e3082eb2ae1a8-Paper-Conference.pdf) |-|
| 2024 | [Explainable and interpretable multimodal large language models: A comprehensive survey](https://arxiv.org/abs/2412.02104) |-|
| AAAI 2024 | [Sparsity-guided holistic explanation for llms with interpretable inference-time intervention](https://ojs.aaai.org/index.php/AAAI/article/download/30160/32058) |  [Code](https://github.com/zhen-tan-dmml/sparsecbm)|
| NeurIPS 2024 | [Beyond Concept Bottleneck Models: How to Make Black Boxes Intervenable?](https://doi.org/10.48550/arxiv.2401.13544) |  [Code](https://github.com/sonialagunac/beyond-cbm)|
| TMLR 2024 | [CLIP-QDA: an Explainable Concept Bottleneck Model](https://doi.org/10.48550/arxiv.2312.00110) |-|
| ICLR 2024 | [Concept Bottleneck Generative Models](https://dblp.uni-trier.de/rec/conf/iclr/IsmailABRC24.html) |  [Code](https://github.com/prescient-design/CBGM)|
| ICLR 2024 | [Energy-Based Concept Bottleneck Models: Unifying Prediction, Concept Intervention, and Probabilistic Interpretations](https://doi.org/10.48550/arxiv.2401.14142) |  [Code](https://github.com/xmed-lab/ECBM)|
| ICLR 2024 | [Faithful Vision-Language Interpretation Via Concept Bottleneck Models](https://openreview.net/pdf?id=rp0EdI8X4e) |  [Code](https://github.com/kaustpradalab/FVLC)|
| J-BHI 2024 | [Guest Editorial: Trustworthy Machine Learning for Health Informatics](https://ieeexplore.ieee.org/iel8/6221020/10745910/10745914.pdf) |-|
| 2024 | [Improving Concept Alignment in Vision-Language Concept Bottleneck Models](https://arxiv.org/pdf/2405.01825) |  [Code](https://github.com/NMS05/Improving-Concept-Alignment-in-Vision-Language-Concept-Bottleneck-Models)|
| MICCAI 2024 | [Integrating Clinical Knowledge into Concept Bottleneck Models](https://doi.org/10.1007/978-3-031-72083-3_23) |  [Code](https://github.com/pangwinnie0219/align_concept_cbm)|
| Medical Image Analysis 2024 | [Interpretable and Intervenable Ultrasonography-Based Machine Learning Models for Pediatric Appendicitis](https://doi.org/10.1016/j.media.2023.103042) |  [Code](https://github.com/i6092467/semi-supervised-multiview-cbm)|
| PAKDD 2024 | [Interpreting Pretrained Language Models Via Concept Bottlenecks](https://doi.org/10.1007/978-981-97-2259-4_5) |  [Code](https://github.com/Zhen-Tan-dmml/CBM_NLP?tab=readme-ov-file)|
| 2024 | [LVLM-Interpret: An Interpretability Tool for Large Vision-Language Models](https://arxiv.org/pdf/2404.03118) |  [Code](https://github.com/IntelLabs/lvlm-interpret)|
| AAAI 2024 | [On the Concept Trustworthiness in Concept Bottleneck Models](https://doi.org/10.1609/aaai.v38i19.30109) |  [Code](https://github.com/hqhQAQ/ProtoCBM)|
| NeurIPS 2024 | [Stochastic Concept Bottleneck Models](https://arxiv.org/abs/2406.19272) |  [Code](https://github.com/mvandenhi/scbm)|
| 2024 | [XCoOp: Explainable Prompt Learning for Computer-Aided Diagnosis via Concept-guided Context Optimization](https://arxiv.org/pdf/2403.09410v1) |-|
| ICLR 2024 | [Concept Bottleneck Generative Models](https://dblp.uni-trier.de/rec/conf/iclr/IsmailABRC24.html) |  [Code](https://github.com/prescient-design/CBGM)|
| Sci. Rep 2024 | [Pseudo-class Part Prototype Networks for Interpretable Breast Cancer Classification](https://doi.org/10.1038/s41598-024-60743-x) |  [Code](https://github.com/MA-Choukali/PCPPN)|
| TMLR 2024 | [Reproducibility Study of "LICO: Explainable Models with Language-Image Consistency"](https://dblp.uni-trier.de/rec/journals/tmlr/FletcherKSVA24.html) |  [Code](https://github.com/robertdvdk/lico-fact)|
| 2024 | [Post-hoc Part-prototype Networks](https://arxiv.org/abs/2406.03421) |-|
| 2024 | [Embracing Unimodal Aleatoric Uncertainty for Robust Multimodal Fusion](https://doi.org/10.1109/cvpr52733.2024.02538) |-|
| TMLR 2024 | [[Re].on the Reproducibility of Post-Hoc Concept Bottleneck Models](https://dblp.uni-trier.de/rec/journals/tmlr/MidavaineGCSC24.html) |  [Code](https://github.com/dgcnz/FACT)|
| NeurIPS 2024 | [A Theoretical Design of Concept Sets: Improving the Predictability of Concept Bottleneck Models](https://dblp.uni-trier.de/rec/conf/nips/LuytenS24.html) ||
| NeurIPS 2024 | [A Concept-Based Explainability Framework for Large Multimodal Models](https://arxiv.org/abs/2406.08074) |  [Code](https://github.com/mshukor/xl-vlms)|
| NeurIPS 2024 | [Classifier Clustering and Feature Alignment for Federated Learning under Distributed Concept Drift](https://arxiv.org/abs/2410.18478) |  [Code](https://github.com/chen-junbao/fedccfa)|
| NeurIPS 2024 | [ConceptMix: A Compositional Image Generation Benchmark with Controllable Difficulty](https://arxiv.org/abs/2408.14339) |[Code](https://github.com/princetonvisualai/ConceptMix)|
| NeurIPS 2024 | [Do LLMs Dream of Elephants (when Told Not To)? Latent Concept Association and Associative Memory in Transformers](https://arxiv.org/abs/2406.18400) |-|
| NeurIPS 2024 | [FinCon: A Synthesized LLM Multi-Agent System with Conceptual Verbal Reinforcement for Enhanced Financial Decision Making](https://arxiv.org/abs/2407.06567) |  [Code](https://github.com/MXGao-A/FAgent)|
| NeurIPS 2024 | [Free Lunch in Pathology Foundation Model: Task-specific Model Adaptation with Concept-Guided Feature Enhancement](https://arxiv.org/abs/2411.09894) |  [Code](https://github.com/HKU-MedAI/CATE)|
| NeurIPS 2024 | [From Causal to Concept-Based Representation Learning](https://dblp.uni-trier.de/rec/conf/nips/RajendranBASR24.html) |-|
| NeurIPS 2024 | [Interpretable Concept Bottlenecks to Align Reinforcement Learning Agents](https://doi.org/10.48550/arxiv.2401.05821) |  [Code](https://github.com/k4ntz/scobots)|
| NeurIPS 2024 | [Interpretable Concept-Based Memory Reasoning](https://arxiv.org/abs/2407.15527) |  [Code](https://github.com/daviddebot/CMR)|
| NeurIPS 2024 | [Interpreting CLIP with Sparse Linear Concept Embeddings (Splice)](https://doi.org/10.48550/arxiv.2402.10376) |  [Code](https://github.com/ai4life-group/splice)|
| NeurIPS 2024 | [Coarse-to-fine concept bottleneck models](https://proceedings.neurips.cc/paper_files/paper/2024/file/bdeab378efe6eb289714e2a5abc6ed42-Paper-Conference.pdf) |  [Code](https://github.com/konpanousis/Coarse-To-Fine-CBMs)|
| NeurIPS 2024 | [Learning Discrete Concepts in Latent Hierarchical Models](https://arxiv.org/abs/2406.00519) |-|
| 2024 | [LG-CAV: Train Any Concept Activation Vector with Language Guidance](https://arxiv.org/abs/2410.10308) |-|
| 2024 | [Neural Concept Binder](https://doi.org/10.48550/arxiv.2406.09949) |  [Code](https://github.com/ml-research/neuralconceptbinder)|
| NeurIPS 2024 | [No "Zero-Shot" Without Exponential Data: Pretraining Concept Frequency Determines Multimodal Model Performance](https://doi.org/10.48550/arxiv.2404.04125) |  [Code](https://github.com/bethgelab/frequency_determines_performance)|
| NeurIPS 2024 | [PaCE: Parsimonious Concept Engineering for Large Language Models](https://arxiv.org/abs/2406.04331) |  [Code](https://github.com/peterljq/parsimonious-concept-engineering)|
| NeurIPS 2024 | [Relational Concept Bottleneck Models](https://arxiv.org/abs/2308.11991) |  [Code](https://github.com/diligmic/rcbm-neurips2024)|
| NeurIPS 2024 | [Uncovering Safety Risks of Large Language Models Through Concept Activation Vector](https://arxiv.org/abs/2404.12038) |  [Code](https://github.com/sproutnan/ai-safety_scav)|


#### 2023
| Publication |    Paper Title     |   Code/Project                                                 |
|:----:|-----------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------:|
| AAAI 2023 | [Interactive Concept Bottleneck Models](https://ojs.aaai.org/index.php/AAAI/article/view/25736/25508) |-|
| ICLR 2023 | [Post-hoc Concept Bottleneck Models](https://doi.org/10.48550/arxiv.2205.15480) |  [Code](https://github.com/mertyg/post-hoc-cbm)|
| ICLR 2023 | [LABEL-FREE CONCEPT BOTTLENECK MODELS](https://arxiv.org/pdf/2304.06129) |  [Code](https://github.com/trustworthy-ml-lab/label-free-cbm)|
| CVPR 2023 | [Language in a Bottle: Language Model Guided Concept Bottlenecks for Interpretable Image Classification](https://openaccess.thecvf.com/content/CVPR2023/papers/Yang_Language_in_a_Bottle_Language_Model_Guided_Concept_Bottlenecks_for_CVPR_2023_paper.pdf) |  [Code](https://github.com/yueyang1996/labo)|
| 2023 | [STAIR: Learning Sparse Text and Image Representation in Grounded Tokens](https://arxiv.org/pdf/2301.13081v2) |-|
| 2023 | [A ChatGPT Aided Explainable Framework for Zero-Shot Medical Image Diagnosis](https://doi.org/10.48550/arxiv.2307.01981) |-|
| ICML 2023 | [A Closer Look at the Intervention Procedure of Concept Bottleneck Models](https://doi.org/10.48550/arxiv.2302.14260) |  [Code](https://github.com/ssbin4/Closer-Intervention-CBM)|
| MICCAI 2023 | [Concept Bottleneck with Visual Concept Filtering for Explainable Medical Image Classification](https://doi.org/10.1007/978-3-031-47401-9_22) |-|
| EMNLP 2023 | [Cross-Modal Conceptualization in Bottleneck Models](https://doi.org/10.18653/v1/2023.emnlp-main.318) |  [Code](https://github.com/danisalukaev/xcbs)|
| NeurIPs 2023 | [Do Concept Bottleneck Models Respect Localities](https://arxiv.org/abs/2401.01259) |  [Code](https://github.com/naveenr414/Spurious-Concepts)|
| CVPR 2023 | [Learning bottleneck concepts in image classification](https://arxiv.org/pdf/2304.10131v1) |  [Code](https://github.com/wbw520/botcl)|
| ICML 2023 | [Probabilistic Concept Bottleneck Models](https://doi.org/10.48550/arxiv.2306.01574) |  [Code](https://github.com/ejkim47/prob-cbm)|
| 2023 | [Robust and interpretable medical image classifiers via concept bottleneck models](https://doi.org/10.48550/arxiv.2310.03182) |-|
| CVPR 2023 | [Towards Trustable Skin Cancer Diagnosis via Rewriting Model's Decision](https://arxiv.org/pdf/2303.00885v1) |-|

#### 2022
| Publication |    Paper Title     |   Code/Project                                                 |
|:----:|-----------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------:|
| ICCV 2022 | [Explaining in Style: Training a GAN to Explain a Classifier in StyleSpace](https://doi.org/10.5281/zenodo.6574709) |-|
| ICLR 2023 | [CLIP-Dissect: Automatic Description of Neuron Representations in Deep Vision Networks](https://arxiv.org/abs/2204.10965) |  [Code](https://github.com/trustworthy-ml-lab/clip-dissect)|
| NeurIPS 2022 | [Concept Embedding Models](https://arxiv.org/abs/2209.09056) |  [Code](https://github.com/mateoespinosa/cem)|
| NeurIPS 2022 | [Addressing Leakage in Concept Bottleneck Models](https://proceedings.neurips.cc/paper_files/paper/2022/file/944ecf65a46feb578a43abfd5cddd960-Paper-Conference.pdf) |  [Code](https://github.com/dtak/addressing-leakage)|

#### 2021
| Publication |    Paper Title     |   Code/Project                                                 |
|:----:|-----------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------:|
| ICML 2021 | [Meaningfully Debugging Model Mistakes Using Conceptual Counterfactual Explanations](https://doi.org/10.48550/arxiv.2106.12723) |  [Code](https://github.com/mertyg/debug-mistakes-cce)|
| NML 2021 | [A case-based interpretable deep learning model for classification of mass lesions in digital mammography](https://arxiv.org/pdf/2103.12308) |[Code](https://github.com/alinajadebarnett/iaiabl)|
| 2021 | [Partially Interpretable Estimators (PIE): Black-Box-Refined Interpretable Machine Learning](https://doi.org/10.48550/arxiv.2105.02410) |-|

#### 2020
| Publication |    Paper Title     |   Code/Project                                                 |
|:----:|-----------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------:|
| ICML 2020 | [Concept bottleneck models](http://proceedings.mlr.press/v119/koh20a/koh20a.pdf) |  [Code](https://github.com/yewsiang/ConceptBottleneck)|
| NML 2020 | [Concept whitening for interpretable image recognition](https://rdcu.be/cbOKj) |  [Code](https://github.com/zhiCHEN96/ConceptWhitening?tab=readme-ov-file)|

#### 2018
| Publication |    Paper Title     |   Code/Project                                                 |
|:----:|-----------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------:|
| ICML 2018 | [Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV)](https://arxiv.org/pdf/1612.03975) |  [Code](https://github.com/tensorflow/tcav)|
| J-BHI 2018 | [Seven-Point Checklist and Skin Lesion Classification Using Multitask Multimodal Neural Nets](https://www.academia.edu/download/65187111/Kawahara_et_al_2018.pdf) |  [Code](https://github.com/tensorflow/tcav)|


#### 2017
| Publication |    Paper Title     |   Code/Project                                                 |
|:----:|-----------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------:|
| AAAI 2017 | [ConceptNet 5.5: An Open Multilingual Graph of General Knowledge](https://arxiv.org/abs/1612.03975) |  [Code](https://arxiv.org/pdf/1612.03975)|

## 📊 Benchmark
Representative benchmarks for evaluating CBMs.
<img width="999" height="586" alt="image" src="https://github.com/user-attachments/assets/f1e640cf-a24e-45f2-97f5-2ba83eb917ca" />

