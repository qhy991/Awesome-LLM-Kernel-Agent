<div align="center">

# ![Awesome LLM Kernel Agent](assets/banner.svg)

Research on **LLM-generated accelerator kernels** for CUDA, Triton, HIP, Metal, NPUs and TPUs.

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)
[![Last Updated](https://img.shields.io/badge/Last%20Updated-December%202026-blue.svg)](https://github.com/qhy991/Awesome-LLM-Kernel-Agent)
[![Survey PDF](https://img.shields.io/badge/Survey-PDF-155793.svg)](survey/main.pdf)
[![Papers](https://img.shields.io/badge/Papers-161+-green.svg)](#-research-papers)

**[中文 README](README.zh-CN.md) · [Papers](#-research-papers) · [Maps](#-landscape-map) · [Benchmarks](#-datasets-and-benchmarks) · [Tools](#-open-source-tools--frameworks) · [Contribute](#-contributing)**

</div>

## 📘 [From Kernel Synthesis to Serving Performance](survey/main.pdf)

**A Survey of LLM Kernel Agents and Their Evaluation**<br>
Haiyan Qin · Beihang University · Preprint · Revised 26 December 2026

When does a faster kernel help users get a response sooner? We extended this collection with searches across four sources to study **256 reports** and compare **30 representative systems**. Of 125 studies limited to kernel edits, nine time an integrated path and three of those report request-level measurements. [The data for Section 7.3](survey/results/leaders.csv) show how much a choice based on eager PyTorch can cost when scored against compiled PyTorch.

**[Read the PDF](survey/main.pdf) · [Browse 256 studies](survey/results/atlas.csv) · [Offline explorer (ZIP)](https://github.com/qhy991/Awesome-LLM-Kernel-Agent/raw/refs/heads/main/survey/exports/study-index.zip) · [Research tree](survey/figures/lineage.pdf) · [Timeline poster](survey/exports/panorama.pdf) · [Data and code](survey/)**

## 📖 Introduction

| Goal | Start here |
| :--- | :--- |
| **Generate a kernel** | [Generation methods](#-llm-based-kernel-generation-methods) · [Agent techniques](#-agent-methodology--techniques) |
| **Evaluate the result** | [Datasets and benchmarks](#-datasets-and-benchmarks) · [Competitions](#-competitions--challenges) |
| **Tune by hand** | [Traditional optimization](#-traditional-kernel-optimization) · [Open-source tools](#-open-source-tools--frameworks) · [Engineering blogs](#-industry-blogs--news) |

<details>
<summary><b>Background and coverage</b></summary>

### 🎯 What is LLM-Based Kernel Generation?

GPU kernel programming (CUDA, Triton, HIP, etc.) requires deep expertise in parallel computing, memory hierarchies, and hardware architectures. Recent advances in LLMs have opened new possibilities for **automating kernel development** through:

- 🤖 **Agentic Systems**: Multi-agent frameworks that iteratively design, optimize, and verify kernels
- 🎓 **Reinforcement Learning**: Training models to discover optimal kernel implementations
- 🔧 **Fine-tuning**: Specialized models trained on kernel code datasets
- 🔄 **Iterative Optimization**: Feedback-driven refinement using profiling and benchmarking

### 👥 Who Should Use This?

- **Researchers** exploring AI for systems and HPC
- **ML Engineers** optimizing deep learning workloads
- **GPU Developers** interested in automated kernel generation
- **Students** learning about the intersection of AI and computer architecture

### 📊 Repository Statistics

- **Total Papers**: 161+
- **Latest Addition**: December 2026
- **Coverage**: CUDA, Triton, HIP, Metal, NPU, TPU
- **Approaches**: Agent-based, RL, Fine-tuning, RAG, Prompt Engineering

[Original cover illustration](assets/cover.png)

</details>

## 🗺 Landscape Map

<details>
<summary><b>Selected milestones</b></summary>

<!-- LANDSCAPE-TIMELINE-REPORT:BEGIN -->

```mermaid
timeline
    title LLM Kernel Agent Field Timeline (Curated)
    2023-09 : Comparing Llama-2 and GPT-3 LLMs for HPC kernels generation
    2025-02 : KernelBench
             : TritonBench
             : Adaptive Self-improvement LLM Agentic System for ML Library Development
    2025-06 : CUDA-LLM
             : GPU Kernel Scientist
             : Kevin
    2025-07 : AutoTriton
             : CUDA-L1
             : GEAK
             : MultiKernelBench
    2025-09 : Sparse CUDA
             : Astra
             : Robust-KBench
    2025-11 : CudaForge
             : AccelOpt
             : KForge
    2025-12 : cuPilot
             : MinExec Kernel
             : CUDA-L2
    2026-01 : AscendKernelGen
             : AscendCraft
    2026-02 : Dr. Kernel
             : OptiML
    2026-03 : AutoKernel
             : KernelFoundry
             : DRTriton
             : CUDABench
             : Model2Kernel
    2026-04 : KEET
             : Kernel Contracts
             : Xe-Forge
    2026-05 : KernelBenchX
             : FastKernels
    2026-06 : SOLAR
             : daVinci-kernel
             : AutoMegaKernel
             : MusaCoder
    2026-08 : CAKE
             : Contour
             : Contract-Grade Verifier
    2026-12 : SWE-KERNEL-BENCH
             : VeriTile
             : RSI-Kernel
             : KDA
```

<!-- LANDSCAPE-TIMELINE-REPORT:END -->

</details>

<details>
<summary><b>Full timeline (all curated entries + pending items)</b></summary>

<!-- LANDSCAPE-TIMELINE-FULL:BEGIN -->

```mermaid
timeline
    title LLM Kernel Agent Full Timeline (All Curated Entries)
    2023-09 : Comparing Llama-2 and GPT-3 LLMs for HPC kernels generation
    2024-06 : Stack v2 HPC
             : FlagGems
             : ParEval
    2025-02 : AI CUDA Engineer
             : AI-CUDA Archive
             : KernelBench
             : TritonBench
             : EquiBench
             : Adaptive Self-improvement LLM Agentic System for ML Library Development
    2025-04 : ComputeEval
    2025-05 : KernelBook
    2025-06 : Kevin
             : KernelLLM
             : CUDA-LLM
             : GPU Kernel Scientist
             : FlashInfer
             : HeCBench
    2025-07 : AutoTriton
             : CUDA-L1
             : GEAK
             : MultiKernelBench
             : NPUEval
    2025-08 : CudaLLM
             : SwizzlePerf
    2025-09 : Sparse CUDA
             : Astra
             : Robust-KBench
             : KB-samples
    2025-10 : TritonRL
             : ConCuR
             : Transfer CUDA
             : STARK
             : EvoEngineer
    2025-11 : QiMeng-Kernel
             : CudaForge
             : AccelOpt
             : KernelBand
             : BackendBench
             : KForge
             : KernelEvolve
             : KernelFalcon
    2025-12 : CUDA-L2
             : TritonForge
             : GPUFLOPBench
             : cuPilot
             : MinExec Kernel
    2026-01 : MaxCode
             : AscendKernelGen
             : Liger-Kernel
             : FlashInfer-Bench
             : AscendCraft
    2026-02 : CUDA Agent
             : Dr. Kernel
             : K-Search
             : RooflineBench
             : OptiML
             : ISO-Bench
    2026-03 : InCoder-32B
             : KernelClaw
             : StitchCUDA
             : CUCo
             : CUDABench
             : SOL-ExecBench
             : KernelCraft
             : AutoKernel
             : KernelMem
             : AKO4ALL
             : KernelFoundry
             : DRTriton
             : Model2Kernel
             : KernelOwl
    2026-04 : FACT
             : Ave
             : AdaExplore
             : Kernel Contracts
             : CuTeGen
    2026-05 : KEET
             : FastKernels
             : KernelBenchX
             : Xe-Forge
    2026-06 : MusaCoder
             : AutoMegaKernel
             : daVinci-kernel
             : SOLAR
             : KernelBench-Verified
    2026-07 : Harness Engineering
             : Atrex-Kernel-Agent
             : InferenceBench
             : KernelGenBench
    2026-08 : LLM4LLM
             : CUDA-Harness
             : AsmEvo
             : CAKE
             : Contour
             : PTXBench
             : Contract-Grade Verifier
             : KernelArc
             : AMMO
    2026-09 : AMDKernelVault
             : KernelOPT
             : FlashVector
             : SWE-Serve
             : AI as a Compiler
             : ForgeMegakernel
             : MaxKernel
             : SiliconBench
    2026-10 : JustGoal
             : Evolving Agent Teams
             : SEIS
             : RSI-Inference Bench
             : MetaKernelBench
             : DuoDiscover
             : HPCAgent-Bench
             : D2K-Bench
             : Proving LLM-Generated GPU Kernels Correct and Safe
             : AscendArena
             : Auto-KForge
             : LMSysDojo
    2026-11 : Together Compiler
             : Infrathon
             : Warpline
             : Ask, Don't Equip
             : AscendGYM
             : KernelAudit
             : LARK
             : CompoundingKernel
             : EngineTailor
             : PallasBench
             : The Price of Control
             : CANN Bench 2
    2026-12 : WeaveProfiler
             : μSmith
             : Correct but Unsafe
             : KACoBench
             : TensorLean
             : RSInfer
             : AscendLLM
             : QScientist
             : FleetRSI
             : QiMeng-KernelAgent
             : KCert
             : Trainium Agent Memory
             : SKS
             : ACEMD Engine
             : Beyond Speedups
             : RedRSI-Serve
             : Dragstrip
             : KernelFuser
             : SWE-KERNEL-BENCH
             : VitaKernels
             : MEAKO
             : VeriTile
             : KernelRank
             : CuVerFlo
             : Assay
             : RSI-Kernel
             : ARTISAN
             : MAGOS
             : Lightspeed
             : AutoKernel (TPU)
             : KDA
```

<!-- LANDSCAPE-TIMELINE-FULL:END -->

</details>

<details>
<summary><b>Category map (5-column flowchart)</b></summary>

<!-- LANDSCAPE-CATEGORY-MAP:BEGIN -->

```mermaid
flowchart TB
    subgraph llm4kernel["Model / Post-training"]
        direction TB
        autotrion["AutoTriton<br/><i>SFT + RL / Triton</i>"]
        qimen_kernel["QiMeng-Kernel<br/><i>Hierarchical kernel model</i>"]
        cuda_l1["CUDA-L1<br/><i>Contrastive RL</i>"]
        cuda_l2["CUDA-L2<br/><i>RL for HGEMM</i>"]
        concur["ConCuR<br/><i>Concise fine-tuning</i>"]
        cudallm["CudaLLM<br/><i>CUDA fine-tuning</i>"]
        kevin["Kevin<br/><i>Multi-turn RL</i>"]
        sparse_cuda["Sparse CUDA<br/><i>Sparse + RL</i>"]
        transfer_cuda["Transfer CUDA<br/><i>RAG transfer</i>"]
        tritonrl["TritonRL<br/><i>RL for Triton</i>"]
        ascendcraft["AscendCraft<br/><i>DSL-guided transcompilation</i>"]
        ascend_kernelgen["AscendKernelGen<br/><i>NPU adaptation</i>"]
        ascendllm["AscendLLM<br/><i>Ascend kernel post-training</i>"]
        asmevo["AsmEvo<br/><i>Verified assembly-level optimization</i>"]
        cake["CAKE<br/><i>Compiler-agent co-design</i>"]
        cuda_agent["CUDA Agent<br/><i>Large-scale agentic RL</i>"]
        cuda_harness["CUDA-Harness<br/><i>Verified Text2CUDA generation and evolution</i>"]
        cutegen["CuTeGen<br/><i>CuTe generate-test-refine</i>"]
        drtriton["DRTriton<br/><i>Synthetic-data RL</i>"]
        dr_kernel["Dr. Kernel<br/><i>Triton RL</i>"]
        incoder32b["InCoder-32B<br/><i>Industrial code LLM</i>"]
        kernelllm["KernelLLM<br/><i>Kernel-specialized LLM</i>"]
        maxcode["MaxCode<br/><i>Max-reward RL</i>"]
        maxkernel["MaxKernel<br/><i>Multi-agent TPU kernel generation</i>"]
        musacoder["MusaCoder<br/><i>Full-stack CUDA/MUSA RL</i>"]
        autotrion ~~~ qimen_kernel ~~~ cuda_l1 ~~~ cuda_l2 ~~~ concur ~~~ cudallm ~~~ kevin ~~~ sparse_cuda ~~~ transfer_cuda ~~~ tritonrl ~~~ ascendcraft ~~~ ascend_kernelgen ~~~ ascendllm ~~~ asmevo ~~~ cake ~~~ cuda_agent ~~~ cuda_harness ~~~ cutegen ~~~ drtriton ~~~ dr_kernel ~~~ incoder32b ~~~ kernelllm ~~~ maxcode ~~~ maxkernel ~~~ musacoder
    end
    subgraph agent4kernel["Agentic Workflow"]
        direction TB
        cuda_llm["CUDA-LLM<br/><i>Prompt + execution feedback</i>"]
        ai_cuda_engineer["AI CUDA Engineer<br/><i>Iterative discovery</i>"]
        accelopt["AccelOpt<br/><i>Self-improving agent</i>"]
        astra["Astra<br/><i>Multi-agent workflow</i>"]
        cudaforge["CudaForge<br/><i>Hardware feedback</i>"]
        evoengineer["EvoEngineer<br/><i>Code evolution</i>"]
        geak["GEAK<br/><i>Triton agent + bench</i>"]
        gpu_kernel_scientist["GPU Kernel Scientist<br/><i>Iterative optimization</i>"]
        kernelband["KernelBand<br/><i>Hardware-aware MAB</i>"]
        minimal_exec_kernel["MinExec Kernel<br/><i>Hotspot extraction</i>"]
        robust_kbench["Robust-KBench<br/><i>Agentic verification</i>"]
        stark["STARK<br/><i>Multi-agent team</i>"]
        swizzleperf["SwizzlePerf<br/><i>Hardware-aware LLM</i>"]
        tritonforge["TritonForge<br/><i>Profiling-guided optimization</i>"]
        cupilot["cuPilot<br/><i>Strategy-coordinated evolution</i>"]
        ai_as_compiler["AI as a Compiler<br/><i>Agentic Triton-to-PTX lowering</i>"]
        artisan["ARTISAN<br/><i>Transfer from expert kernels</i>"]
        adaexplore["AdaExplore<br/><i>Failure-driven search</i>"]
        ask_dont_equip["Ask, Don't Equip<br/><i>Question-driven kernel optimization</i>"]
        atrex_kernel_agent["Atrex-Kernel-Agent<br/><i>Production trace-driven optimization</i>"]
        autokernel["AutoKernel<br/><i>Iterative agent-driven search</i>"]
        automegakernel["AutoMegaKernel<br/><i>Megakernel agent harness</i>"]
        argus["Ave<br/><i>Data-flow invariants</i>"]
        cuco["CUCo<br/><i>Compute-comm co-design</i>"]
        compoundingkernel["CompoundingKernel<br/><i>Self-improving kernel search</i>"]
        zomboss["Contour<br/><i>Extensible mapping surfaces</i>"]
        correct_but_unsafe["Correct but Unsafe<br/><i>CUDA safety audit</i>"]
        cuverflo["CuVerFlo<br/><i>Verus proofs for Rust CUDA</i>"]
        duodiscover["DuoDiscover<br/><i>Proxy-guided autonomous discovery</i>"]
        enginetailor["EngineTailor<br/><i>Target-scoped inference engine evolution</i>"]
        evolving_agent_teams["Evolving Agent Teams<br/><i>Supervisor-driven team evolution</i>"]
        fact["FACT<br/><i>3-stage agentic</i>"]
        flashvector["FlashVector<br/><i>Hierarchical serving-stack optimization</i>"]
        fleetrsi["FleetRSI<br/><i>Disaggregated RSI scaling</i>"]
        forge_megakernel["ForgeMegakernel<br/><i>Verified decode megakernel generation</i>"]
        harness_engineering["Harness Engineering<br/><i>Evidence-backed harness and controller</i>"]
        justgoal["JustGoal<br/><i>Goal-only kernel optimization baseline</i>"]
        k_search["K-Search<br/><i>Co-evolving world model</i>"]
        keet["KEET<br/><i>Profiling explanation</i>"]
        kernel_contracts["Kernel Contracts<br/><i>Correctness specification</i>"]
        kernelarc["KernelArc<br/><i>Multi-agent strategy coordination</i>"]
        kernel_audit["KernelAudit<br/><i>Validator contract auditing</i>"]
        kernelskill["KernelClaw<br/><i>Multi-agent dual memory</i>"]
        kernelfoundry["KernelFoundry<br/><i>Hardware-aware evolution</i>"]
        kernelfuser["KernelFuser<br/><i>Forward and backward graph fusion</i>"]
        kernelopt["KernelOPT<br/><i>Dispatch-aware compiled-model optimization</i>"]
        lark["LARK<br/><i>Lean-assisted kernel verification</i>"]
        llm4llm["LLM4LLM<br/><i>Deployment-aware kernel optimization</i>"]
        lightspeed["Lightspeed<br/><i>Paired timing for kernel search</i>"]
        magos["MAGOS<br/><i>Joint graph and schedule search</i>"]
        meako["MEAKO<br/><i>Expert ownership of kernel edits</i>"]
        model2kernel["Model2Kernel<br/><i>Symbolic execution safety</i>"]
        optiml["OptiML<br/><i>Two-stage synthesis</i>"]
        proving_generated_kernels["Proving LLM-Generated GPU Kernels Correct and Safe<br/><i>Lean and VerCors verification</i>"]
        qscientist["QScientist<br/><i>Agentic quantization-kernel co-design</i>"]
        qimeng_kernelagent["QiMeng-KernelAgent<br/><i>Feedback-action loop kernel agent</i>"]
        rsi_kernel["RSI-Kernel<br/><i>Learning reusable search policies</i>"]
        rsinfer["RSInfer<br/><i>Transactional serving-engine hot-reload</i>"]
        seis["SEIS<br/><i>Agentic inference-engine self-evolution</i>"]
        sks["SKS<br/><i>Budgeted search with backup kernels</i>"]
        solar["SOLAR<br/><i>SOL performance analysis</i>"]
        stitchcuda["StitchCUDA<br/><i>Multi-agent + RL</i>"]
        tensorlean["TensorLean<br/><i>Production-kernel formal verification</i>"]
        together_compiler["Together Compiler<br/><i>Continual agentic inference compilation</i>"]
        trainium_agent_memory["Trainium Agent Memory<br/><i>Memory and time to verified kernels</i>"]
        veritile["VeriTile<br/><i>Lean proofs for Triton kernels</i>"]
        warpline["Warpline<br/><i>Binary-level warp tracing</i>"]
        weaveprofiler["WeaveProfiler<br/><i>Automated intra-kernel profiling</i>"]
        xe_forge["Xe-Forge<br/><i>Intel GPU multi-stage</i>"]
        davinci_kernel["daVinci-kernel<br/><i>Co-evolving skill library</i>"]
        musmith["μSmith<br/><i>Specialized serving-engine factory</i>"]
        cuda_llm ~~~ ai_cuda_engineer ~~~ accelopt ~~~ astra ~~~ cudaforge ~~~ evoengineer ~~~ geak ~~~ gpu_kernel_scientist ~~~ kernelband ~~~ minimal_exec_kernel ~~~ robust_kbench ~~~ stark ~~~ swizzleperf ~~~ tritonforge ~~~ cupilot ~~~ ai_as_compiler ~~~ artisan ~~~ adaexplore ~~~ ask_dont_equip ~~~ atrex_kernel_agent ~~~ autokernel ~~~ automegakernel ~~~ argus ~~~ cuco ~~~ compoundingkernel ~~~ zomboss ~~~ correct_but_unsafe ~~~ cuverflo ~~~ duodiscover ~~~ enginetailor ~~~ evolving_agent_teams ~~~ fact ~~~ flashvector ~~~ fleetrsi ~~~ forge_megakernel ~~~ harness_engineering ~~~ justgoal ~~~ k_search ~~~ keet ~~~ kernel_contracts ~~~ kernelarc ~~~ kernel_audit ~~~ kernelskill ~~~ kernelfoundry ~~~ kernelfuser ~~~ kernelopt ~~~ lark ~~~ llm4llm ~~~ lightspeed ~~~ magos ~~~ meako ~~~ model2kernel ~~~ optiml ~~~ proving_generated_kernels ~~~ qscientist ~~~ qimeng_kernelagent ~~~ rsi_kernel ~~~ rsinfer ~~~ seis ~~~ sks ~~~ solar ~~~ stitchcuda ~~~ tensorlean ~~~ together_compiler ~~~ trainium_agent_memory ~~~ veritile ~~~ warpline ~~~ weaveprofiler ~~~ xe_forge ~~~ davinci_kernel ~~~ musmith
    end
    subgraph datasets["Data Assets"]
        direction TB
        flaggems["FlagGems<br/><i>Triton kernel library</i>"]
        stack_v2_hpc["Stack v2 HPC<br/><i>Code corpus</i>"]
        ai_cuda_archive["AI-CUDA Archive<br/><i>Engineer trajectories</i>"]
        flashinfer["FlashInfer<br/><i>Inference kernels</i>"]
        kb_samples["KB-samples<br/><i>Benchmark samples</i>"]
        kernelbook["KernelBook<br/><i>PyTorch→Triton pairs</i>"]
        amd_kernel_vault["AMDKernelVault<br/><i>Execution-verified AMD kernel corpus</i>"]
        liger_kernel["Liger-Kernel<br/><i>Kernel library</i>"]
        flaggems ~~~ stack_v2_hpc ~~~ ai_cuda_archive ~~~ flashinfer ~~~ kb_samples ~~~ kernelbook ~~~ amd_kernel_vault ~~~ liger_kernel
    end
    subgraph benchmarks["Evaluation"]
        direction TB
        pareval["ParEval<br/><i>Parallel code eval</i>"]
        backendbench["BackendBench<br/><i>Backend generalization</i>"]
        computeeval["ComputeEval<br/><i>CUDA LLM eval</i>"]
        equibench["EquiBench<br/><i>Equivalence checking</i>"]
        gpuflopbench["GPUFLOPBench<br/><i>FLOP reasoning</i>"]
        hecbench["HeCBench<br/><i>Heterogeneous suite</i>"]
        kernelbench["KernelBench<br/><i>Correctness + speedup</i>"]
        multikernelbench["MultiKernelBench<br/><i>Multi-backend</i>"]
        npueval["NPUEval<br/><i>NPU kernel eval</i>"]
        tritonbench["TritonBench<br/><i>Triton operators</i>"]
        ascendarena["AscendArena<br/><i>Per-case regression limits</i>"]
        ascendgym["AscendGYM<br/><i>Ascend NPU kernel optimization</i>"]
        beyond_speedups["Beyond Speedups<br/><i>Correctness and shape coverage</i>"]
        cann_bench_2["CANN Bench 2<br/><i>Hardware-aware NPU scoring</i>"]
        cudabench["CUDABench<br/><i>Text-to-CUDA</i>"]
        contract_grade_verifier["Contract-Grade Verifier<br/><i>Adversarial correctness verification</i>"]
        d2k_bench["D2K-Bench<br/><i>Design-guided kernel translation</i>"]
        dragstrip["Dragstrip<br/><i>End-to-end GPU porting benchmarks</i>"]
        fastkernels["FastKernels<br/><i>Production inference alignment</i>"]
        flashinfer_bench["FlashInfer-Bench<br/><i>Inference virtuous cycle</i>"]
        hp_agent_bench["HPCAgent-Bench<br/><i>Agent harness and skill benchmarking</i>"]
        iso_bench["ISO-Bench<br/><i>Real-world inference optimization patches</i>"]
        inferencebench["InferenceBench<br/><i>Open-ended inference-serving optimization</i>"]
        infrathon["Infrathon<br/><i>Long-horizon AI infrastructure optimization</i>"]
        kacobench["KACoBench<br/><i>Kernel-algorithm co-optimization</i>"]
        kernelbench_verified["KernelBench-Verified<br/><i>Robust KernelBench evaluation</i>"]
        kernelbenchx["KernelBenchX<br/><i>Failure analysis</i>"]
        kernelcraft["KernelCraft<br/><i>Emerging hardware</i>"]
        kernelgenbench["KernelGenBench<br/><i>Multi-source and multi-chip evaluation</i>"]
        kernelrank["KernelRank<br/><i>Cross-platform kernel optimization</i>"]
        lmsysdojo["LMSysDojo<br/><i>Replaying serving optimization patches</i>"]
        metakernelbench["MetaKernelBench<br/><i>Kernel knowledge transfer</i>"]
        ptxbench["PTXBench<br/><i>Architecture-specific PTX evaluation and adaptation</i>"]
        pallasbench["PallasBench<br/><i>Expert TPU kernels as baselines</i>"]
        rsi_inference_bench["RSI-Inference Bench<br/><i>Long-horizon self-improving inference systems</i>"]
        rooflinebench["RooflineBench<br/><i>Roofline analysis</i>"]
        sol_execbench["SOL-ExecBench<br/><i>Speed-of-light</i>"]
        swe_kernel_bench["SWE-KERNEL-BENCH<br/><i>Merged GPU optimization patches</i>"]
        swe_serve["SWE-Serve<br/><i>Production inference-engineering evaluation</i>"]
        siliconbench["SiliconBench<br/><i>Unified-memory LLM serving evaluation</i>"]
        the_price_of_control["The Price of Control<br/><i>Profiling across GPU languages</i>"]
        vitakernels["VitaKernels<br/><i>Kernels from scientific AI models</i>"]
        pareval ~~~ backendbench ~~~ computeeval ~~~ equibench ~~~ gpuflopbench ~~~ hecbench ~~~ kernelbench ~~~ multikernelbench ~~~ npueval ~~~ tritonbench ~~~ ascendarena ~~~ ascendgym ~~~ beyond_speedups ~~~ cann_bench_2 ~~~ cudabench ~~~ contract_grade_verifier ~~~ d2k_bench ~~~ dragstrip ~~~ fastkernels ~~~ flashinfer_bench ~~~ hp_agent_bench ~~~ iso_bench ~~~ inferencebench ~~~ infrathon ~~~ kacobench ~~~ kernelbench_verified ~~~ kernelbenchx ~~~ kernelcraft ~~~ kernelgenbench ~~~ kernelrank ~~~ lmsysdojo ~~~ metakernelbench ~~~ ptxbench ~~~ pallasbench ~~~ rsi_inference_bench ~~~ rooflinebench ~~~ sol_execbench ~~~ swe_kernel_bench ~~~ swe_serve ~~~ siliconbench ~~~ the_price_of_control ~~~ vitakernels
    end
    subgraph systems___platforms["Integrated Systems"]
        direction TB
        kforge["KForge<br/><i>Cross-platform synthesis</i>"]
        kernelevolve["KernelEvolve<br/><i>Evolutionary system</i>"]
        kernelfalcon["KernelFalcon<br/><i>Deep agents</i>"]
        acemd_engine["ACEMD Engine<br/><i>Molecular dynamics on GPUs</i>"]
        ako4all["AKO4ALL<br/><i>Agentic optimization</i>"]
        ammo["AMMO<br/><i>Kernel integration in vLLM</i>"]
        assay["Assay<br/><i>Throughput and model quality</i>"]
        auto_kforge["Auto-KForge<br/><i>Hardware-specific skills for kernel generation</i>"]
        autokernel_tpu["AutoKernel (TPU)<br/><i>Fusion across HLO boundaries</i>"]
        kcert["KCert<br/><i>Verified GPU-kernel compilation</i>"]
        kda["KDA<br/><i>Kernel workflows for LLM serving</i>"]
        kernelmem["KernelMem<br/><i>Memory + multi-agent</i>"]
        kernelowl["KernelOwl<br/><i>Self-evolving platform</i>"]
        redrsi_serve["RedRSI-Serve<br/><i>Serving optimization across accelerators</i>"]
        kforge ~~~ kernelevolve ~~~ kernelfalcon ~~~ acemd_engine ~~~ ako4all ~~~ ammo ~~~ assay ~~~ auto_kforge ~~~ autokernel_tpu ~~~ kcert ~~~ kda ~~~ kernelmem ~~~ kernelowl ~~~ redrsi_serve
    end
```

<!-- LANDSCAPE-CATEGORY-MAP:END -->

</details>

<details>
<summary><b>Map maintenance</b></summary>

GitHub **natively renders Mermaid** in README files. The landscape is maintained in [`llm_kernel_agent_landscape/`](llm_kernel_agent_landscape/): **edit YAML → generate Mermaid → sync to README**.

```bash
cd llm_kernel_agent_landscape && make all   # validate + render + sync README
```

### Maintenance Quick Reference

| Goal | Edit file |
|:-----|:---------|
| Add paper / system | `data/entries.yaml` |
| Adjust curated timeline | `data/timeline.yaml` |
| Adjust full-timeline dates | `data/timeline_dates.yaml` (`overrides` / `external`) |
| Change README markers / titles | `data/mermaid_config.yaml` |

<details>
<summary><b>Optional: YAML → SVG category map (slides / PPT)</b></summary>

```bash
cd llm_kernel_agent_landscape && make svg pptx drawio
```

</details>

</details>

---

## 📚 Research Papers

### 🤖 LLM-Based Kernel Generation Methods

> This section covers methods that use LLMs to automatically generate and optimize GPU kernels across various platforms.

[Serving and inference engines](#serving-and-inference-engines) · [Profiling and performance models](#profiling-and-performance-models) · [Correctness and compiler checks](#correctness-and-compiler-checks) · [Fusion and scheduling](#fusion-and-scheduling) · [Agent workflows and memory](#agent-workflows-and-memory) · [Search and evolution](#search-and-evolution) · [Reinforcement learning](#reinforcement-learning) · [Training data and specialization](#training-data-and-specialization) · [Target accelerators and backends](#target-accelerators-and-backends)

#### Serving and inference engines

| Title | Venue | Date | Code | First Author | Last Author | Corresponding Author | Affiliation | Topics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**KDA: Kernel Design Agents**](https://arxiv.org/abs/2612.38337) | arXiv | 2026-12 | [GitHub](https://github.com/NVlabs/kda) | Dongyun Zou | Ligeng Zhu | Ligeng Zhu | Nunchux; Carnegie Mellon University; NVIDIA; MIT; RadixArk; Databricks; Nebius; University of Washington | `CUDA` `SGLang` `Agent` `Serving` `GPU-Scheduling` `Skills` |
| [**Assay: Agents Propose, Code Disposes. Gate-Guarded Autonomous Optimization of LLM Inference Throughput**](https://arxiv.org/abs/2612.31832) | arXiv | 2026-12 | - | Sicheng Zhao | - | - | Trinity College Dublin | `vLLM` `CUDA` `Agent` `Serving` `Throughput` |
| [**RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving**](https://arxiv.org/abs/2612.18163) | arXiv | 2026-12 | [GitHub](https://github.com/redai-studio/RedRSI-Serve) | Juntong Wu | Weihang Chen | Juntong Wu; Junyi Chen; Weihang Chen | Xiaohongshu Inc.; Peking University; Shanghai Jiao Tong University; University of Electronic Science and Technology of China | `SGLang` `vLLM` `Ascend` `Multi-Agent` `RSI` `Serving` |
| [**FleetRSI: Scaling Recursive Self-Improvement for LLM Serving via Agent-GPU Disaggregation**](https://arxiv.org/abs/2612.16214) | arXiv | 2026-12 | - |Yifei Liu|Weihang Chen|Yifei Liu|Xiaohongshu Inc.; Shanghai Jiao Tong University; Peking University| `SGLang` `CUDA` `Agent` `RSI` `Disaggregation` `Serving` |
| [**Quantization Scientist: Agent-Driven Discovery of Optimized Quantization Recipes for LLM Serving**](https://arxiv.org/abs/2612.12957) | arXiv | 2026-12 | - |Jeffrey T. H. Wong|Yiren Zhao|Jeffrey T. H. Wong; Cheng Zhang; Wayne Luk; Yiren Zhao|Imperial College London; Quettaflop AI| `CUDA` `vLLM` `Agent` `Quantization` `Kernel-Co-Design` `Discovery` |
| [**RSInfer: Rethinking Inference Infrastructure When AI Agents Become the Systems Engineers**](https://arxiv.org/abs/2612.05815) | arXiv | 2026-12 | - |Tianyuan Wu|Wei Wang|-|HKUST; Alibaba Group| `vLLM` `SGLang` `CUDA` `Agent` `RSI` `Hot-Reload` |
| [**μSmith: An Agentic Factory for the Fastest Specialized LLM Serving Engines**](https://arxiv.org/abs/2612.02898) | arXiv | 2026-12 | - |Yaoyao Ding|Gennady Pekhimenko|Yaoyao Ding; Qidong Su|NVIDIA; University of Toronto| `Agent` `LLM-Serving` `Specialized-Engine` `Generalization` `Performance` |
| [**EngineTailor: Minimal Complete Inference Engines for Agent-Driven Optimization**](https://arxiv.org/abs/2611.37129) | DAI '26 | 2026-11 | [GitHub](https://github.com/qhy991/EngineTailor) |Haiyan Qin|Wang Kang|Yu Wang; Wang Kang|Beihang University; Fudan University; Infinigence AI; Shanghai Jiao Tong University; Tsinghua University| `Agent` `Inference-Engine` `Target-Scoped-Engine` `Acceptance-Plane` `Edge` `VLA` `World-Model` |
| [**SEIS: Self-Evolving Inference Systems**](https://arxiv.org/abs/2610.04646) | arXiv | 2026.10 | [GitHub](https://github.com/smth-fun/self-evolving-inference-system) | Zhen Xu | Ce Zhang |-| University of Chicago | `Inference-Engine` `Agentic-Self-Evolution` `mini-sglang` `CUDA` `Triton` `Speculative-Decoding` `H100` |
| [**FlashVector: Agent for Hierarchical Model Serving Stack Optimization**](https://arxiv.org/abs/2609.17391) | arXiv | 2026-09 | - | Qi Wu | Sean Sheng |-| Stanford University; Unity Vector AI Team | `Model-Serving` `Agent` `GPU-Kernel` `Computation-Graph` `Triton-Inference-Server` `Feature-Processing` |
| [**SWE-Serve: Benchmarking Agentic Engineering for Production Inference Serving**](https://arxiv.org/abs/2609.26777) | arXiv | 2026.09 | [GitHub](https://github.com/NVIDIA/swe-serve) | Jennifer Williams | Jiantao Jiao |-| NVIDIA | `SGLang` `Inference-Serving` `Coding-Agent` `Repository-Level` `E2E-Tests` `H100` |
| [**A Fast Kernel Is Not a Ship: Field Lessons from Agentic Optimization in vLLM**](https://arxiv.org/abs/2612.15505) | arXiv | 2026-08 | [GitHub](https://github.com/amazon-science/ammo) | Jin Huang | Onkar Dabeer | - | Amazon Web Services | `vLLM` `GPU` `Agent` `Deployment` `End-to-End` |
| [**LLM4LLM: Bridging Kernel Benchmarks and Real Deployment via Closed-Loop Agentic Optimization**](https://arxiv.org/abs/2608.21836) | EMNLP 2026 | 2026-08 | [GitHub](https://github.com/hzeng2000/LLM4LLM) | Hui Zeng | Xinran Wei |-| Xidian University; Zhongguancun Academy; Zhongguancun Institute of Artificial Intelligence | `CUDA` `Agent` `Deployment-Aware` `Phase-Aware` `In-Model-Validation` `A100` `H100` |

#### Profiling and performance models

| Title | Venue | Date | Code | First Author | Last Author | Corresponding Author | Affiliation | Topics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**QiMeng-KernelAgent: Closing the Feedback-Action Loop for High-Performance Kernel Generation**](https://arxiv.org/abs/2612.18369) | AAAI 2027 | 2026-12 | - |Wenyi Li|Ling Li|Shaohui Peng; Ling Li|Institute of Software, Chinese Academy of Sciences; University of Chinese Academy of Sciences; Institute of Computing Technology, Chinese Academy of Sciences| `CUDA` `PlanDSL` `Formal-Performance-Analyzer` `Kernel-Generation` `Agent` |
| [**WeaveProfiler: Automated Intra-Kernel GPU Profiling for Modern AI Workloads**](https://arxiv.org/abs/2612.06990) | arXiv | 2026-12 | - |Ziyu Huang|Jingwen Leng|-|Shanghai Jiao Tong University; Lenovo| `CUDA` `HIP` `Triton` `CuTeDSL` `Warp-Timeline` `Agent` |
| [**The Price of Control: An Empirical Study of Programming Representations and Profiling for LLM-Driven GPU Kernel Optimization**](https://arxiv.org/abs/2612.39995) | arXiv | 2026-11 | [GitHub](https://github.com/taratt/kernelscape) | Tara Saba | Fan Long | - | University of Toronto | `Triton` `CuTe` `CUDA` `PTX` `Profiling` `KernelBench` |
| [**Warpline: Binary-Level Tracing and Unified Evidence for Agentic GPU Kernel Optimization**](https://arxiv.org/abs/2611.04331) | arXiv | 2026-11 | - |Junyu Yin|Keren Zhou|Keren Zhou|George Mason University; NVIDIA| `CUDA` `Binary-Instrumentation` `Warp-Trace` `Profiler-Alignment` `Agent` |
| [**SOLAR: AI-Powered Speed-of-Light Performance Analysis**](https://arxiv.org/abs/2606.26383)                                                                                                                                  |     arXiv      | 2026-06 |                           [GitHub](https://github.com/NVlabs/SOLAR)                           |    Qijing Huang     | Christos Kozyrakis |-|                                                                                                                                 NVIDIA                                                                                                                                 |     `CUDA` `SOL` `Speed-of-Light` `LLM` `KernelBench` `Performance-Analysis` `Agent` |
| [**KEET: Explaining Performance of GPU Kernels Using LLM Agents**](https://arxiv.org/abs/2605.04467)                                                                                                                              |     arXiv      | 2026-05 |                                                     -                                                     |   Joshua H. Davis   |  Abhinav Bhatele   |-|                                                                 Department of Computer Science, University of Maryland, College Park, MD, USA; NVIDIA, Inc., Santa Clara, CA, USA                                                                 |           `CUDA` `LLM-Agent` `Nsight-Compute` `Performance-Analysis` `Profiling` |
| [**FlashInfer-Bench: Building the Virtuous Cycle for AI-driven LLM Systems**](https://arxiv.org/abs/2601.00227v1)                                                                                                                         |     arXiv      | 2026-01 |                        [GitHub](https://github.com/flashinfer-ai/flashinfer-bench)                        |     Shanli Xing     |    Tianqi Chen     |-|                                                                                          University of Washington, Carnegie Mellon University, NVIDIA, University of California, Berkeley                                                                                           | `CUDA` `Benchmarking` `Kernel-Generation` `LLM-Agents` `Performance-Evaluation` |
| [**TritonForge: Profiling-Guided Framework for Automated Triton Kernel Optimization**](https://arxiv.org/abs/2512.09196) | LLM4Code 2026 | 2025-12 | - | Haonan Li | Zhiyun Qian | - | University of California, Riverside; Meta; University of California, Irvine | `Triton` `Profiling` `Agent` `Iterative-Optimization` |
| [**GPU Kernel Optimization Beyond Full Builds: An LLM Framework with Minimal Executable Programs**](https://arxiv.org/abs/2512.22147)                                                                                              |     arXiv      | 2025-12 |                                                     -                                                     |     Ruifan Chu      |   Xiaoshe Dong     |-|                                                                                                              School of Software Engineering, Xi'an Jiaotong University, China                                                                                                               |              `CUDA` `Agent` `Hotspot-Extraction` `Minimal-Executable` `Large-Apps` |
| [**tritonBLAS: Triton-based Analytical Approach for GEMM Kernel Parameter Selection**](https://arxiv.org/pdf/2512.04226)                                                                                                                  |     arXiv      | 2025-12 |                                                     -                                                     |     Ryan Swann      |   Alex Underwood   |-|                                                                                                                            Advanced Micro Devices, Inc.                                                                                                                             |       `Triton` `GEMM` `Analytical-Model` `AMD-GPU` `Kernel-Optimization` |
| [**SwizzlePerf: Hardware-Aware LLMs for GPU Kernel Performance Optimization**](https://arxiv.org/abs/2508.20258)                                                                                                                          |     arXiv      | 2025-08 |                                                     -                                                     |    Arya Tschand     | Vijay Janapa Reddi |-|                                                                                                                   Harvard University / AMD / Stanford University                                                                                                                    |                           `AMD-GPU` `Hardware-Aware` |
| [**Omniwise: Predicting GPU Kernels Performance with LLMs**](https://arxiv.org/abs/2506.20886)                                                                                                                                            |     arXiv      | 2025-06 |                                                     -                                                     |     Zixian Wang     |    Keith Lowery    |-|                                                                                                                    University of Illinois Urbana-Champaign / AMD                                                                                                                    |                         `AMD-NPU` `Surrogate-Modeling` |

#### Correctness and compiler checks

| Title | Venue | Date | Code | First Author | Last Author | Corresponding Author | Affiliation | Topics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**KCert: A Verified Optimizing Compiler for GPU Kernels**](https://arxiv.org/abs/2612.18795) | arXiv | 2026-12 | - |Aananth Venkatesh|Aditya Akella|-|University of Texas at Austin| `CUDA` `MLIR` `Rocq` `Formal-Verification` `Compiler` `Agent` |
| [**AI as a Compiler: Compiling Triton Kernels without the Triton Compiler**](https://arxiv.org/abs/2609.36800) | arXiv | 2026-09 | - | François Costa | Azalia Mirhoseini |-| Stanford University; EPFL | `Triton` `PTX` `AI-Lowering` `Agent` `Numerical-Verification` `Symbolic-Verification` `Ada` `Hopper` `Blackwell` |
| [**Kernel Contracts: A Specification Language for ML Kernel Correctness Across Heterogeneous Silicon**](https://arxiv.org/abs/2604.22032)                                                                                        |     arXiv      | 2026-04 |                                                     -                                                     |    Cooper Veit      |    Cooper Veit     |-|                                                                                                                                 Ashiba Research                                                                                                                                 |           `Verification` `Specification` `Correctness` `Cross-Platform` `CUDA` `NPU` |
| [**Model2Kernel: Model-Aware Symbolic Execution For Safe CUDA Kernels**](https://arxiv.org/abs/2603.24595)                                                                                                                         |     arXiv      | 2026-03 |                                                     -                                                     |     Mengting He     |    Linhai Song     |-|                                                                                                                                          -                                                                                                                                          |              `CUDA` `Symbolic-Execution` `Verification` `Memory-Safety` `Agent` |
| [**Towards Robust Agentic CUDA Kernel Benchmarking, Verification, and Optimization**](https://arxiv.org/abs/2509.14279)                                                                                                                   |     arXiv      | 2025-09 |                            [GitHub](https://github.com/SakanaAI/robust-kbench)                            | Robert Tjarko Lange |      David Ha      |-|                                                                                                                                      Sakana AI                                                                                                                                      |                      `CUDA` `Benchmarking` `Verification` |

#### Fusion and scheduling

| Title | Venue | Date | Code | First Author | Last Author | Corresponding Author | Affiliation | Topics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**MAGOS: An Autonomous Megakernel Agent for Jointly Optimizing Task Graphs, Operators, and Schedules**](https://arxiv.org/abs/2612.36795) | arXiv | 2026-12 | [GitHub](https://github.com/AgibotTech/MAGOS) | Xingbo Gao | Maoqing Yao | Yang Yang | Zhejiang University; Peking University; AgiBot | `GPU` `Agent` `Megakernel` `Task-Graph` `Scheduling` |
| [**AutoKernel: Crossing the Opaque Custom-Call Wall via HLO-Boundary-Aware Bi-Level Optimization on Cloud TPU v7x**](https://arxiv.org/abs/2612.38023) | arXiv | 2026-12 | - | Rabimba Karanjai | - | Rabimba Karanjai | PayPal AI | `TPU` `Pallas` `XLA` `Fusion` `HLO` `Model-Optimization` |
| [**KernelFuser: Automating Kernel Fusion with LLM Agents**](https://arxiv.org/abs/2612.21258) | arXiv | 2026-12 | [GitHub](https://github.com/WenbinWang12/KernelFuser) | Wenbin Wang | Menglu Yu | Jia Liu; Menglu Yu | The Ohio State University; Meta | `PyTorch` `Triton` `Agent` `Fusion` `Training` `Inference` |
| [**Together Compiler: Continual Compilation for AI Inference**](https://arxiv.org/abs/2611.14681) | arXiv | 2026-11 | - |Reyna Abhyankar|Simran Arora|Reyna Abhyankar; Dylan Lim; Simran Arora|Together AI Research| `Agent` `Continual-Compilation` `Inference-Optimization` `Megakernel` `Persistent-Engine` |
| [**KernelOPT: Dispatch-Aware Agentic Search for GPU Kernel Optimization**](https://arxiv.org/abs/2609.30059) | arXiv | 2026-09 | [GitHub](https://github.com/TorchedHat/KernelOPT) | Aheli Poddar | Rohit Singh Rathaur |-| Red Hat | `PyTorch-Inductor` `Triton` `Helion` `Agent` `NCU` `Model-Level-Verification` `H200` |
| [**ForgeMegakernel: A General Framework for Efficient Auto-Regressive Model Decode Megakernels**](https://arxiv.org/abs/2609.12379) | arXiv | 2026-09 | - | Leshan Li | Zhiyuan Liu |-| Tsinghua University; University of Chinese Academy of Sciences; ModelBest | `CUDA` `Agent` `Decode-Megakernel` `Milestone-Knowledge-Base` `Mid-State-Oracle` `SGLang` `H100` |
| [**CAKE: Compiler-Agent Co-Design for Frontier Kernel Evolution**](https://arxiv.org/abs/2608.12629) | arXiv | 2026-08 | - | Zihao Ye | Luis Ceze |-| Carnegie Mellon University; NVIDIA | `Compiler-Agent-Co-Design` `CAKE-IR` `Hardware-Explicit-Scheduling` `Evolving-Harness` `Verification` `Blackwell` |
| [**AutoMegaKernel: A Statically-Checked Agent Harness for Self-Retargeting Megakernel Synthesis**](https://arxiv.org/abs/2606.09682)                                                                                            |     arXiv      | 2026-06 |                           [GitHub](https://github.com/RightNow-AI/AutoMegaKernel)                           |     Jaber Jaber     |    Osama Jaber     |-|                                                                                                                                 RightNow AI                                                                                                                                 |     `CUDA` `Agent` `Megakernel` `LLM-Inference` `Static-Verification` `Self-Retargeting` |
| [**FACT: Compositional Kernel Synthesis with a Three-Stage Agentic Workflow**](https://arxiv.org/abs/2604.26666)                                                                                                                  |     arXiv      | 2026-04 |                                                     -                                                     |    Sina Heidari     | Dimitrios S. Nikolopoulos |-|                                                                                                                          Virginia Tech, Blacksburg, Virginia, USA                                                                                                                           |              `CUTLASS` `Agent` `Auto-Tuning` `Multi-Pattern` `KernelBench` |
| [**CuTeGen: An LLM-Based Agentic Framework for Generation and Optimization of High-Performance GPU Kernels using CuTe**](https://arxiv.org/abs/2604.01489) | arXiv | 2026-04 | [GitHub](https://github.com/taratt/cutegen) | Tara Saba | Fan Long |-| University of Toronto; Standard Kernel | `CuTe` `CUDA` `Agent` `Generate-Test-Refine` `Delayed-Profiling` `KernelBench` |
| [**Ave: Guiding Agentic GPU Optimization Using Data-Flow Invariants**](https://arxiv.org/abs/2604.18616)<br><sub>v1 · ARGUS</sub> | arXiv | 2026-04 | [GitHub](https://github.com/causalflow-ai/avelang) | Haohui Mai | Binhang Yuan |-| CausalFlow Inc.; HKUST; Tsinghua University; Stanford University; UCAS; UC Riverside | `Agent` `Data-Flow` `MI300X` `GEMM` `Attention` `MoE` `AMD` |
| [**CUCo: An Agentic Framework for Compute and Communication Co-design**](https://arxiv.org/abs/2603.02376)                                                                                                                              |     arXiv      | 2026-03 |                                                     -                                                     |           Bodun Hu            |   Aditya Akella     |-|                                                                                                                                    UT Austin                                                                                                                                    |                    `CUDA` `Agent` `Compute-Communication` `Co-design` |
| [**Design in Tiles: Automating GEMM Deployment on Tile-Based Many-PE Accelerators**](https://arxiv.org/pdf/2512.13638)                                                                                                                    |     arXiv      | 2025-12 |                                                     -                                                     |     Aofeng Shen     |    Luca Benini     |-|                                                                                                                                     ETH Zurich                                                                                                                                      |       `Tile-Based` `GEMM` `Automated-Deployment` `Many-PE` `Accelerator` |

#### Agent workflows and memory

| Title | Venue | Date | Code | First Author | Last Author | Corresponding Author | Affiliation | Topics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**Bundle Within, Hand Off Across: Decision Ownership for LLM Kernel Optimization**](https://arxiv.org/abs/2612.23217) | arXiv | 2026-12 | - | Lin Gao | Zhe Xiao | Lin Gao; Ziqi Liu; Zhe Xiao | Carnegie Mellon University | `Triton` `Multi-Agent` `Profiling` `Search` |
| [**Agent Memory Scaling Laws for Verified Trainium Kernel Generation**](https://arxiv.org/abs/2612.04978) | arXiv | 2026-12 | [AutoHelix](https://github.com/awslabs/AutoHelix) | Simran Kaur | Stefano Soatto | Evan Becker | AWS Agentic AI; Princeton University | `Trainium` `NKI` `Rust` `Verus` `Agent` `Memory` `Formal-Verification` |
| [**Ask, Don't Equip: Question-Driven Coding Agents for Deep Kernel Optimization**](https://arxiv.org/abs/2611.03517) | arXiv | 2026-11 | - |Gabriele Oliaro|Samyam Rajbhandari|Gabriele Oliaro|Snowflake AI Research; Carnegie Mellon University; University of California, San Diego| `CUDA` `Question-Driven-Agent` `Hypothesis-Selection` `Kernel-Optimization` |
| [**JustGoal: With Only a Goal, the AI Baseline Is Above the Expert Kernels**](https://arxiv.org/abs/2610.36434) | arXiv | 2026-10 | [GitHub](https://github.com/OpenBMB/JustGoal) | Yaojian Chen | Zhiyuan Liu |-| Tsinghua University; ModelBest; Harbin Institute of Technology; University of Chinese Academy of Sciences | `CUDA` `B200` `Goal-Only-Baseline` `Kernel-Optimization` `Agent` `Evaluation` |
| [**Evolving Agent Teams**](https://arxiv.org/abs/2610.36848) | NeurIPS 2026 | 2026-10 | [GitHub](https://github.com/caoshiyi/EAT) | Shiyi Cao | Ion Stoica |-| University of California, Berkeley | `Multi-Agent` `Team-Evolution` `GPU-Kernel` `Persistent-Memory` `CUDA` `AMD` `Apple-Silicon` |
| [**KernelArc: A Multi-Agent Framework for GPU Kernel Optimization**](https://arxiv.org/abs/2608.17071) | arXiv | 2026-08 | - | Joyjit Kundu | Ludovic Denoyer |-| - | `CUDA` `Multi-Agent` `Conclusions-Only-Memory` `Benchmark-Guard` `Plateau-Triggered-Drafting` `SOL-ExecBench` |
| [**CUDA-Harness: Harnessing Agentic CUDA Kernel Generation and Optimization from Natural Language**](https://arxiv.org/abs/2609.00058) | arXiv | 2026-08 | - | Qi Fan | Yehan Ma |-| Shanghai Jiao Tong University | `CUDA` `Text2CUDA` `Agent` `Intermediate-Structured-Generation` `Synthesis-Based-Verification` `Feedback-Adaptive-Evolution` |
| ![Star](https://img.shields.io/github/stars/0satan0/KernelMem.svg?style=social&label=Star) [**KernelClaw: A Multi-Agent Framework for GPU Kernel Optimization with Dual-Memory Mechanisms**](https://arxiv.org/abs/2603.10085)<br><sub>v1 · KernelSkill</sub> | arXiv | 2026-03 | [GitHub](https://github.com/0satan0/KernelMem) | Qitong Sun | Yang Liu | Tianlin Li | School of Computer Science and Engineering, Beihang University, China; Zhejiang Lab, China; Nanyang Technological University, Singapore | `CUDA` `Multi-Agent` `Dual-Memory` `KernelBench` `Expert-Skills` |
| [**OptiML: An End-to-End Framework for Program Synthesis and CUDA Kernel Optimization**](https://arxiv.org/abs/2602.12305)                                                                                                         |     arXiv      | 2026-02 |                                                     -                                                     | Arijit Bhattacharjee |   Ali Jannesari    |-|                                                                 Iowa State University, University of Southern California, Cisco AI Research                                                                 |              `CUDA` `Program-Synthesis` `Two-Stage` `Kernel-Refinement` `Agent` |
| [**Towards Automated Kernel Generation in the Era of LLMs**](https://arxiv.org/abs/2601.15727)                                                                                                                                        |     arXiv      | 2026-01 |                                                     -                                                     |       Yang Yu       |    Yonghua Lin     |-|                                                                                          Beijing Academy of Artificial Intelligence, Beijing Normal University, Peking University, Beijing Institute of Technology, Cornell University, Beijing Jiaotong University, Renmin University of China                                                                                          |                    `Survey` `Kernel-Generation` `LLM` `Agentic-Systems` |
| [**cuPilot: A Strategy-Coordinated Multi-agent Framework for CUDA Kernel Evolution**](https://arxiv.org/abs/2512.16465)                                                                                                          |     arXiv      | 2025-12 |                                                     -                                                     |     Jinwu Chen      |     Jun Yang       |-|                                                                 Southeast University, Tsinghua University, Tsing Micro, National Center of Technology Innovation for EDA                                                                 |              `CUDA` `Multi-Agent` `Strategy` `Kernel-Evolution` `Intermediate-Representation` |
| [**KForge: Program Synthesis for Diverse AI Hardware Accelerators**](https://arxiv.org/abs/2511.13274)                                                                                                                                    |     arXiv      | 2025-11 |                                                     -                                                     |    Taras Sereda     |     Zain Asgar     |-|                                                                      Gimlet Labs, San Francisco;Department of Electrical Engineering, Stanford University; Department of Computer Science, Stanford University                                                                      |                  `CUDA` `Metal` `Multi-Agent` `Cross-Platform` |
| [**KernelFalcon: Autonomous GPU Kernel Generation via Deep Agents**](https://pytorch.org/blog/kernelfalcon-autonomous-gpu-kernel-generation-via-deep-agents/)                                                                             |  PyTorch Blog  | 2025-11 |                           [GitHub](https://github.com/meta-pytorch/KernelAgent)                           |          -          |         -          |-|                                                                                                                                    meta-pytorch                                                                                                                                     |               `Triton` `Deep-Agent` `Multi-Agent` `Verification` |
| [**STARK: Strategic Team of Agents for Refining Kernels**](https://arxiv.org/abs/2510.16996)                                                                                                                                              |     arXiv      | 2025-10 |                                                     -                                                     |    Juncheng Dong    |    Shuang Yang     |-|                                                                                                                      Meta Ranking AI Research, Duke University                                                                                                                      |                     `CUDA` `Multi-Agent` `Iterative-Search` |
| [**Astra: A Multi-Agent System for GPU Kernel Performance Optimization**](https://arxiv.org/abs/2509.07506)                                                                                                                               |     arXiv      | 2025-09 |                                                     -                                                     |     Anjiang Wei     |     Alex Aiken     |-|                                                                                                      Stanford University / Shanghai Jiao Tong University / Nanjing University                                                                                                       |                              `CUDA` `Multi-Agent` |
| [**CUDA-LLM: LLMs Can Write Efficient CUDA Kernels**](https://arxiv.org/abs/2506.09092)                                                                                                                                                   |     arXiv      | 2025-06 |                                                     -                                                     |     Wentao Chen     |       An Zou       |-|                                                                                                                            Shanghai Jiao Tong University                                                                                                                            |                           `CUDA` `Prompt-Engineering` |

#### Search and evolution

| Title | Venue | Date | Code | First Author | Last Author | Corresponding Author | Affiliation | Topics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**Understanding the "Recursive" in Recursive Self-Improvement: Lessons from Automated Kernel Optimization**](https://arxiv.org/abs/2612.33075) | arXiv | 2026-12 | [Project](https://tasselszcx.github.io/RSI-Kernel/) | Chenxu Zhang | Xunliang Cai | Chenxu Zhang; Jianchao Tan | Meituan LongCat Team; Imperial College London | `C++` `RSI` `Policy-Learning` `AI-Accelerator` `Kimi-Delta-Attention` |
| [**SKS: Speculative Kernel Search with Budget-Aware Backup Valuation**](https://arxiv.org/abs/2612.07459) | arXiv | 2026-12 | [GitHub](https://github.com/wyffffff/speculative-kernel-search) | Yifan Wu | Kenli Li | Yufeng Zhang | Hunan University | `GPU` `Agent` `Speculative-Search` `KernelBench` |
| [**CompoundingKernel: Self-Improving from Zero to First**](https://arxiv.org/abs/2611.19230) | arXiv | 2026-11 | - |Qian Qu|Benoit Dumoulin|Qian Qu|Amazon| `CUDA` `Self-Improving-Search` `SOL-ExecBench` `Kernel-Archive` `Agent` |
| ![Star](https://img.shields.io/github/stars/StigLidu/AdaExplore.svg?style=social&label=Star) [**AdaExplore: Failure-Driven Adaptation and Diversity-Preserving Search for Efficient Kernel Generation**](https://arxiv.org/abs/2604.16625) |     arXiv      | 2026-04 |                           [GitHub](https://github.com/StigLidu/AdaExplore)                           |     Weihua Du       |    Sean Welleck    |-|                                                                 Carnegie Mellon University; University of Washington; Arm Ltd.                                                                 |        `Triton` `Agent` `Failure-Driven` `Diversity-Preserving-Search` `KernelBench` |
| [**KernelFoundry: Hardware-aware evolutionary GPU kernel optimization**](https://arxiv.org/abs/2603.12440)                                                                                                                         |     arXiv      | 2026-03 |                                                     -                                                     |   Nina Wiedemann    | Benjamin Ummenhofer |-|                                                                                                                                 Intel Corporation                                                                                                                                 |           `CUDA` `SYCL` `Evolutionary-Search` `Hardware-Aware` `Cross-Platform` |
| ![Star](https://img.shields.io/github/stars/RightNow-AI/autokernel.svg?style=social&label=Star) [**AutoKernel: Autonomous GPU Kernel Optimization via Iterative Agent-Driven Search**](https://arxiv.org/abs/2603.21331)          |     arXiv      | 2026-03 |                           [GitHub](https://github.com/RightNow-AI/autokernel)                           |     Jaber Jaber     |    Osama Jaber     |-|                                                                                                                                 RightNow AI                                                                                                                                 |     `CUDA` `Triton` `Agent` `Kernel-Optimization` `KernelBench` `Profiling` `Correctness-Harness` |
| [**ArchAgent: Agentic AI-driven Computer Architecture Discovery**](https://arxiv.org/abs/2602.22425)                                                                                                                              |     arXiv      | 2026-02 |                                                     -                                                     |     Raghav Gupta      |    Sagar Karandikar      |-|                                                                                                                                    University of California, Berkeley, Google, Google DeepMind                                                                                                                                    |                    `Computer-Architecture` `Agent` `Cache-Policy` `Discovery` |
| [**K-Search: LLM Kernel Generation via Co-Evolving Intrinsic World Model**](https://arxiv.org/abs/2602.19128v2)                                                                                                                      |     arXiv      | 2026-02 |                        [GitHub](https://github.com/caoshiyi/K-Search)                        |     Shiyi Cao       |    Ion Stoica      |-|                                                                                                                                    University of California, Berkeley                                                                                                                                    |                    `CUDA` `Evolutionary-Search` `World-Model` `Co-Evolution` |
| [**KernelBand: Boosting LLM-based Kernel Optimization with a Hierarchical and Hardware-aware Multi-armed Bandit**](https://arxiv.org/abs/2511.18868)                                                                                      |     arXiv      | 2025-11 |                                                     -                                                     |      Dezhi Ran      |      Tao Xie       |-| Key Lab of HCST (PKU), MOE; SCS, Peking University; East China Normal University; Department of Computer Science, Tianjin University; Simon Fraser University; School of Computer Science & Technology, Beijing Jiaotong University; Hong Kong University of Science and Technology |             `Triton` `Multi-Armed-Bandit` `Hardware-Aware` `Agent` |
| [**CudaForge: An Agent Framework with Hardware Feedback for CUDA Kernel Optimization**](https://arxiv.org/abs/2511.01884)                                                                                                                 |     arXiv      | 2025-11 |                            [GitHub](https://github.com/OptimAI-Lab/CudaForge)                             |    Zijian Zhang     |    Caiwen Ding     |-|                                                                                                                        University of Minnesota, Twin Cities                                                                                                                         |                        `CUDA` `Agent` `Iterative-Search` |
| [**EvoEngineer: Mastering Automated CUDA Kernel Code Evolution with Large Language Models**](https://arxiv.org/pdf/2510.03760)                                                                                                            |     arXiv      | 2025-10 |                                                     -                                                     |      Ping Guo       |    Qingfu Zhang    |-|                                                                                                                                          -                                                                                                                                          |        `CUDA` `Kernel-Optimization` `LLM` `Code-Evolution` `Automation` |
| ![Star](https://img.shields.io/github/stars/AMD-AIG-AIMA/GEAK-agent.svg?style=social&label=Star) [**GEAK: Introducing Triton Kernel AI Agent & Evaluation Benchmarks**](https://arxiv.org/abs/2507.23194)                                 |     arXiv      | 2025-07 |                           [GitHub](https://github.com/AMD-AIG-AIMA/GEAK-agent)                            |    Jianghui Wang    |    Emad Barsoum    |-|                                                                                                                                         AMD                                                                                                                                         |                        `Triton` `AMD` `Iterative-Search` |
| [**GPU Kernel Scientist: An LLM-Driven Framework for Iterative Kernel Optimization**](https://openreview.net/forum?id=K4XSvet59a)                                                                                                         | ES-FoMo @ ICML | 2025-06 |                                                     -                                                     |          -          |         -          |-|                                                                                                                                     Autonomous                                                                                                                                      |                            `AMD` `Iterative-Search` |
| [**The AI CUDA Engineer: Agentic CUDA Kernel Discovery, Optimization and Composition**](https://pub.sakana.ai/ai-cuda-engineer)                                                                                                           |   Sakana AI    | 2025-02 |              [🤗 Dataset](https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive)              |          -          |         -          |-|                                                                                                                                      Sakana AI                                                                                                                                      |                     `CUDA` `Agent` `Iterative-Search` `RAG` |
| [**Adaptive Self-improvement LLM Agentic System for ML Library Development**](https://arxiv.org/abs/2502.02534)                                                                                                                          |     arXiv      | 2025-02 |                        [GitHub](https://github.com/zhang677/PCL-liteLLM)                        |    Genghan Zhang    |   Kunle Olukotun   |-|                                                                                                                                    Stanford University                                                                                                                                    |                    `ML-Library` `Self-Improving` `Agent` `ASPL` |
| [**ForgeKernel: Self-Evolving Kernels Catching and Surpassing Experts and Agents**](https://openreview.net/forum?id=EtV3f5BPD4) | OpenReview | - | - | - | - |-| - | `Kernel-Optimization` `Agent` `Self-Evolution` |

#### Reinforcement learning

| Title | Venue | Date | Code | First Author | Last Author | Corresponding Author | Affiliation | Topics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**daVinci-kernel: Co-Evolving Skill Selection, Summarization, and Utilization via RL for GPU Kernel Optimization**](https://arxiv.org/abs/2606.16497)                                                                          |     arXiv      | 2026-06 |                                                     -                                                     |     Dayuan Fu       |    Jinlong Hou     |-|                                                                                                                                    SII; SJTU GAIR                                                                                                                                    |     `CUDA` `Triton` `RL` `Multi-Agent` `Skill-Library` `KernelBench` `SFT` |
| [**DRTriton: Large-Scale Synthetic Data Driven Reinforcement Learning for Triton Kernel Generation**](https://arxiv.org/abs/2603.21465)                                                                                          |     arXiv      | 2026-03 |                                                     -                                                     |      Siqi Guo       |   Tianbao Yang     |-|                                                                                                                          Texas A&M University, Oracle                                                                                                                           |                    `Triton` `RL` `Synthetic-Data` `Kernel-Generation` |
| [**StitchCUDA: An Automated Multi-Agents End-to-End GPU Programing Framework with Rubric-based Agentic Reinforcement Learning**](https://arxiv.org/abs/2603.02637)                                                                                                                              |     arXiv      | 2026-03 |                                                     -                                                     |      Shiyang Li      |    Caiwen Ding      |-|                                                                                                                                    Department of Computer Science & Engineering, University of Minnesota-Twin Cities, Minnesota, USA; Department of Electrical Engineering, University of Minnesota-Twin Cities, Minnesota, USA                                                                                                                                    |                    `CUDA` `Multi-Agent` `End-to-End` `RL` `KernelBench` |
| [**CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA Kernel Generation**](https://arxiv.org/abs/2602.24286)                                                                                                                  |     arXiv      | 2026-02 |                                                     -                                                     |     Weinan Dai      |     Hao Zhou       |-|                                                                                                                                    ByteDance Seed, Institute for AI Industry Research (AIR), Tsinghua University, SIA-Lab of Tsinghua AIR and ByteDance Seed                                                                                                                                    |                    `CUDA` `RL` `Large-Scale` `Agentic` `Kernel-Generation` |
| [**Dr. Kernel: Reinforcement Learning Done Right for Triton Kernel Generations**](https://arxiv.org/html/2602.05885v1)                                                                                                                  |     arXiv      | 2026-02 |                        [GitHub](https://github.com/hkust-nlp/KernelGYM)                        |       Wei Liu       |     Junxian He     |-|                                                                                                                                    HKUST, TikTok, CUHK(SZ), NTU                                                                                                                                    |                    `Triton` `RL` `Multi-Turn` `KernelGym` `Reward-Hacking` |
| [**MaxCode: A Max-Reward Reinforcement Learning Framework for Automated Code Optimization**](https://arxiv.org/abs/2601.05475)                                                                                                            |     arXiv      | 2026-01 |                                                     -                                                     |      Jiefu Ou       |   George Karypis   |-|                                                                                                                    Johns Hopkins University, Amazon Web Services                                                                                                                    | `CUDA` `RL` `Code-Optimization` `Inference-Time-Search` `Performance-Feedback` |
| ![Star](https://img.shields.io/github/stars/deepreinforce-ai/CUDA-L2.svg?style=social&label=Star) [**CUDA-L2: Surpassing cuBLAS Performance for Matrix Multiplication through Reinforcement Learning**](https://arxiv.org/abs/2512.02551) |     arXiv      | 2025-12 |                           [GitHub](https://github.com/deepreinforce-ai/CUDA-L2)                           |     Songqiao Su     |     Chris Shum     |-|                                                                                                                                 DeepReinforce Team                                                                                                                                  |                   `CUDA` `RL` `HGEMM` `Matrix-Multiplication` |
| [**QiMeng-Kernel: Macro-Thinking Micro-Coding Paradigm for LLM-Based High-Performance GPU Kernel Generation**](https://arxiv.org/abs/2511.20100)                                                                                          |     arXiv      | 2025-11 |                                                     -                                                     |     Xinguo Zhu      |      Ling Li       |-|                                                 Intelligent Software Research Center, Institute of Software, CAS; State Key Lab of Processors, Institute of Computing Technology, CAS; Hangzhou Institute for Advanced Study, UCAS                                                  |                   `CUDA` `Triton` `RL` `Hierarchical` `MTMC` |
| [**TritonRL: Training LLMs to Think and Code Triton Without Cheating**](https://arxiv.org/abs/2510.17891)                                                                                                                                 |     arXiv      | 2025-10 |                         [OpenReview](https://openreview.net/forum?id=oaKd1fVgWc)                          |      Jiin Woo       |   Youngsuk Park    |-|                                                                                                                   Carnegie Mellon University; Amazon Web Services                                                                                                                   |             `Triton` `RL` `Fine-tuning` `Reward-Hacking-Prevention` |
| [**Mastering Sparse CUDA Generation through Pretrained Models and Deep Reinforcement Learning**](https://openreview.net/forum?id=VdLEaGPYWT)                                                                                              |   ICLR 2026    | 2025-09 |                                                     -                                                     |          -          |         -          |-|                                                                                                                                     Autonomous                                                                                                                                      |                       `CUDA` `Sparse` `RL` `Fine-tuning` |
| ![Star](https://img.shields.io/github/stars/AI9Stars/AutoTriton.svg?style=social&label=Star) [**AutoTriton: Automatic Triton Programming with Reinforcement Learning in LLMs**](https://arxiv.org/abs/2507.05687)                         |     arXiv      | 2025-07 | [GitHub](https://github.com/AI9Stars/AutoTriton) • [🤗 Model](https://huggingface.co/ai9stars/AutoTriton) |    Shangzhan Li     |    Maosong Sun     |-|                                                                                                 Tsinghua University / Harbin Institute of Technology / Tianjin University / OpenBMB                                                                                                 |                           `Triton` `Fine-tuning` `RL` |
| ![Star](https://img.shields.io/github/stars/deepreinforce-ai/CUDA-L1.svg?style=social&label=Star) [**CUDA-L1: Improving CUDA Optimization via Contrastive Reinforcement Learning**](https://arxiv.org/abs/2507.14111)                     |     arXiv      | 2025-07 |                           [GitHub](https://github.com/deepreinforce-ai/CUDA-L1)                           |      Xiaoya Li      |     Chris Shum     |-|                                                                                                                                 DeepReinforce Team                                                                                                                                  |                            `CUDA` `Fine-tuning` `RL` |
| [**Kevin: Multi-Turn RL for Generating CUDA Kernels**](https://openreview.net/forum?id=HLeyRyV55o)                                                                                                                                        |  EXAIT @ ICML  | 2025-06 |                                                     -                                                     |          -          |         -          |-|                                                                                                                                     Autonomous                                                                                                                                      |                            `CUDA` `Fine-tuning` `RL` |

#### Training data and specialization

| Title | Venue | Date | Code | First Author | Last Author | Corresponding Author | Affiliation | Topics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**AscendLLM: Agentic Post-Training for Ascend Kernel Generation and Optimization**](https://arxiv.org/abs/2612.09625) | arXiv | 2026-12 | - |Bin Wang|Zixiang Lu|-|Huawei| `Ascend C` `Post-Training` `SFT` `RFT` `RSI` `Kernel-Generation` |
| [**MusaCoder: Native GPU Kernel Generation with Full-Stack Training on Moore Threads GPU**](https://arxiv.org/abs/2606.04847)                                                                                                    |     arXiv      | 2026-06 | [🤗 Model](https://huggingface.co/MooreThreads/MusaCoder-27B) |      Kun Cheng      |    Yaohua Tang     |-|                                                                                                                                 Moore Threads AI                                                                                                                                 |        `CUDA` `MUSA` `RL` `SFT` `Kernel-Generation` `MooreEval` `KernelBench` |
| [**InCoder-32B: Code Foundation Model for Industrial Scenarios**](https://arxiv.org/abs/2603.16790)                                                                                                                              |     arXiv      | 2026-03 |                                                     -                                                     |      Jian Yang      |    Weifeng Lv      |-|                                                                                                                                    Beihang University, iQuest Research, Shanghai Jiao Tong University, ELLIS, University of Manchester, Shanghai Artificial Intelligence Laboratory, Sichuan University, Gaoling School of Artificial Intelligence, Renmin University of China, Langboat                                                                                                                                    |                    `Code-LLM` `Industrial-Scenarios` `Kernel-Optimization` `Foundation-Model` |
| [**AscendKernelGen: A Systematic Study of LLM-Based Kernel Generation for Neural Processing Units**](https://arxiv.org/abs/2601.07160)                                                                                                    |     arXiv      | 2026-01 |                                                     -                                                     |      Xinzi Cao      |   Yonghong Tian    |-|                                                                                                       Pengcheng Laboratory, Huawei, Sun Yat-sen University, Peking University                                                                                                       |          `NPU` `Ascend` `LLM` `Kernel-Generation` `Domain-Adaptation` |
| [**From Large to Small: Transferring CUDA Optimization Expertise via Reasoning Graph**](https://arxiv.org/abs/2510.19873)                                                                                                                 |     arXiv      | 2025-10 |                                                     -                                                     |    Junfeng Gong     |     Huawei Li      |-|                                                                                     Institute of Computing Technology, Chinese Academy of Sciences; UCAS; South China University of Technology                                                                                      |                        `CUDA` `RAG` `Transfer-Learning` |
| [**ConCuR: Conciseness Makes State-of-the-Art Kernel Generation**](https://arxiv.org/abs/2510.07356)                                                                                                                                      |     arXiv      | 2025-10 |                                                     -                                                     |   Lingcheng Kong    |     Huan Wang      |-|                                                                                The Hong Kong University of Science and Technology; Zhejiang University, University of Cambridge, Westlake University                                                                                |                              `CUDA` `Fine-tuning` |
| [**CudaLLM: Training Language Models to Generate High-Performance CUDA Kernels**](https://huggingface.co/ByteDance-Seed/cudaLLM-8B)                                                                                                       |  HuggingFace   | 2025-08 |                            [GitHub](https://github.com/ByteDance-Seed/cudaLLM)                            |          -          |         -          |-|                                                                                                                                   ByteDance-Seed                                                                                                                                    |                              `CUDA` `Fine-tuning` |
| [**KernelLLM: Making Kernel Development More Accessible**](https://huggingface.co/facebook/KernelLLM)                                                                                                                                     |  HuggingFace   | 2025-06 |                           [🤗 Model](https://huggingface.co/facebook/KernelLLM)                           |          -          |         -          |-|                                                                                                                                        meta                                                                                                                                         |                          `Triton` `Fine-tuning` `SFT` |

#### Target accelerators and backends

| Title | Venue | Date | Code | First Author | Last Author | Corresponding Author | Affiliation | Topics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**AI agents write the fastest GPU molecular dynamics engine**](https://arxiv.org/abs/2612.15283) | arXiv | 2026-12 | [GitHub](https://github.com/acellera/acemd-engine) | Gianni De Fabritiis | Stefan Doerr | Gianni De Fabritiis | Universitat Pompeu Fabra; ICREA; Acellera Labs | `CUDA` `Agent` `Molecular-Dynamics` `Scientific-Computing` |
| [**Auto-KForge: Agentic Kernel Generation for Heterogeneous AI Accelerators**](https://arxiv.org/abs/2612.25255) | OASIS-AI @ MICRO 2026 | 2026-10 | - | Ankita Nayak | Natalie Serrino | - | Gimlet Labs | `CUDA` `HIP` `Agent` `Verification` `Blackwell` `MI350X` |
| [**MaxKernel: Agentic Kernel Generation for TPUs**](https://arxiv.org/abs/2609.04523) | arXiv | 2026-09 | [GitHub](https://github.com/AI-Hypercomputer/accelerator-agents/tree/main/MaxKernel) | Shangkun Wang | Sethu Sankaran |-| Google Cloud AI Infrastructure | `TPU` `Pallas` `JAX` `Multi-Agent` `Human-in-the-Loop` `Autonomous-Search` `JaxBench` |
| [**AsmEvo: Agentic Assembly-Level Optimization of AMD GPU Kernels with Functional Equivalence Verification**](https://arxiv.org/abs/2608.20711) | arXiv | 2026-08 | - | Ji Liu | Emad Barsoum |-| AMD; Southern University of Science and Technology | `AMD-GPU` `AMDGCN` `Assembly-Optimization` `Agent` `Binary-Rewriting` `Functional-Equivalence` `MI300X` `MI308X` |
| [**Contour: Extensible Mapping Surfaces for Agentic Accelerator Kernel Generation**](https://arxiv.org/abs/2608.00894)<br><sub>v1 · Rethinking Agentic Kernel Generation for Emerging Accelerators</sub> | arXiv | 2026-08 | - | Ruijie Gao | Nathan Bleier |-| University of Michigan; The University of Texas at Austin; University of Glasgow | `Agent` `Emerging-Accelerators` `Compiler-Mediated` `Verified-DSE` `Gemmini` `PLENA` `VTA` `Zomboss` |
| [**Xe-Forge: Multi-Stage LLM-Powered Kernel Optimization for Intel GPU**](https://arxiv.org/abs/2605.26118)                                                                                                                      |     arXiv      | 2026-05 |                                                     -                                                     |  Marcin Spoczynski  | Alexander Heinecke |-|                                                                                                                                 Intel Corporation                                                                                                                                 |              `Intel-GPU` `Agent` `Multi-Stage` `Kernel-Optimization` |
| [**KernelCraft: Benchmarking for Agentic Close-to-Metal Kernel Generation on Emerging Hardware**](https://arxiv.org/abs/2603.08721)                                                                                                                              |     arXiv      | 2026-03 |                                                     -                                                     |      Jiayi Nie      |    Yiren Zhao      |-|                                                                                                                                    University of Cambridge, Imperial College London, AMD, University of Edinburgh                                                                                                                                    |                    `Benchmark` `Agent` `Kernel-Generation` `Emerging-Hardware` |
| [**AscendCraft: Automatic Ascend NPU Kernel Generation via DSL-Guided Transcompilation**](https://arxiv.org/abs/2601.22760)                                                                                                      |     arXiv      | 2026-01 |                                                     -                                                     |   Zhongzhen Wen     |    Tian Zhang      |-|                                                                                          State Key Lab for Novel Software Technology, Nanjing University; Software Engineering Application Technology Laboratory, Huawei                                                                                          |          `NPU` `Ascend` `DSL` `Transcompilation` `MultiKernelBench` `Agent` |
| [**Striking the Balance: GEMM Performance Optimization Across Generations of Ryzen™ AI NPUs**](https://arxiv.org/pdf/2512.13282)                                                                                                          |     arXiv      | 2025-12 |                                                     -                                                     |     Endri Taka      |  Diana Marculescu  |-|                                                                                                           The University of Texas at Austin, Advanced Micro Devices, Inc.                                                                                                           |      `GEMM` `AMD-NPU` `Ryzen-AI` `XDNA` `XDNA2` `Performance-Optimization` |
| [**Agentic Operator Generation for ML ASICs**](https://arxiv.org/pdf/2512.10977)                                                                                                                                                          |     arXiv      | 2025-12 |                                                     -                                                     |   Alec M. Hammond   |    Ajit Mathews    |-|                                                                                                                       Meta, FAIR, Meta Superintelligence Lab                                                                                                                        |              `Triton` `Agent` `ASIC` `MTIA` `Operator-Generation` |
| [**AccelOpt: A Self-Improving LLM Agentic System for AI Accelerator Kernel Optimization**](https://arxiv.org/abs/2511.15915)                                                                                                                |     arXiv      | 2025-11 |                        [GitHub](https://github.com/zhang677/AccelOpt)                        |    Genghan Zhang    |   Kunle Olukotun   |-|                                                                                          Department of Computer Science, Stanford University, USA; Amazon Web Services, USA; Department of Computer Science, University of Toronto, Canada                                                                                          |                    `Accelerator` `Self-Improving` `Agent` `Trainium` |

---

[↑ Back to index](#-introduction)

### 🧠 Agent Methodology & Techniques

> General agentic and reasoning techniques applicable to kernel generation and systems optimization.

[Safety and proofs](#safety-and-proofs) · [Agent design and transfer](#agent-design-and-transfer)

#### Safety and proofs

| Title | Venue | Date | Code | First Author | Corresponding Author | Affiliation | Topics |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**CuVerFlo: An Agentic Harness for Generating Formally Verified Rust CUDA Kernels**](https://arxiv.org/abs/2612.29125) | LLM4Code 2027 | 2026-12 | [GitHub](https://github.com/meunaught/CuVerFlo) | Mahadi Hasan | - | University of Dhaka; BUET; University of Pennsylvania; University of Virginia | `Rust` `CUDA` `Verus` `Agent` `Formal-Verification` `PTX` |
| [**VeriTile: Machine-Checked Verification of Triton Kernels with LLM Agents**](https://arxiv.org/abs/2612.23724) | arXiv | 2026-12 | [GitHub](https://github.com/VeriInfra-Lab/VeriTile) | Zenan Li | - | ETH Zurich; Princeton University; University of Toronto | `Triton` `Lean` `Formal-Verification` `TileProver` `Floating-Point` |
| [**Correct but Unsafe: Memory- and Thread-Safety Violations in LLM-Generated CUDA Kernels**](https://arxiv.org/abs/2612.06798) | arXiv | 2026-12 | - |Mohamed Tarek Ibn Ziad|-|NVIDIA| `CUDA` `Memory-Safety` `Thread-Safety` `Empirical-Study` |
| [**TensorLean: Formal Verification of Production GPU Kernels**](https://arxiv.org/abs/2612.05654) | arXiv | 2026-12 | - |Wei Qiang|-|Columbia University; CertiK| `GPU-Kernel` `Formal-Verification` `PTX` `TensorLean` |
| [**KernelAudit: Contract-Aware Auditing of Validators for LLM-Generated GPU Kernels**](https://arxiv.org/abs/2611.15506) | arXiv | 2026-11 | - |Ziyuan Li|Tao Xie; Wei Yang|Fudan University; Peking University; Southeast University; The University of Texas at Dallas| `Validator-Audit` `Contract-Awareness` `Library-Constraints` `Kernel-Generation` |
| [**Proving LLM-Generated GPU Kernels Correct and Safe: Floating-Point Verification in Lean and VerCors**](https://arxiv.org/abs/2610.24548) | arXiv | 2026-10 | - | Archibald Browne |-| - | `CUDA` `Lean` `VerCors` `Floating-Point-Verification` `Safety` |
| [**Are LLM-Generated GPU Kernels Production-Ready? A Trace-Driven Benchmark and Optimization Agent**](https://arxiv.org/abs/2607.14541) | arXiv | 2026-07 | [Bench](https://github.com/alibaba/atrex-bench) · [Agent](https://github.com/alibaba/atrex-kernel-agent) | Lingyun Yang |-| ATREX Team, Alibaba Group | `Agent` `Production-Traces` `Roofline` `Optimization-Dropout` `Knowledge-Base` |

#### Agent design and transfer

| Title | Venue | Date | Code | First Author | Corresponding Author | Affiliation | Topics |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**ARTISAN: Unlocking LLM Kernel Optimization on Hardware Agents Have Yet to Master**](https://arxiv.org/abs/2612.36066) | arXiv | 2026-12 | - | Yufan Du | Jason Cong | University of California, Los Angeles; University of Wisconsin–Madison; Amazon | `Trainium` `NKI` `Agent` `Knowledge-Transfer` `Hardware-Specialization` |
| [**LARK: Lean-Assisted Reasoning for LLM-Generated GPU Kernels**](https://arxiv.org/abs/2611.02028) | arXiv | 2026-11 | - |Zixi Zhang|George A. Constantinides; Jianyi Cheng|University of Cambridge; University of Edinburgh; Imperial College London; EPFL; Quettaflop AI| `CUDA` `Lean` `Formal-Verification` `Functional-Equivalence` `Memory-Safety` |
| [**DuoDiscover: Scaling Autonomous Discovery Beyond the Evaluation Bottleneck**](https://arxiv.org/abs/2610.17184) | arXiv | 2026-10 | - | Shubham Agarwal |-| - | `Coding-Agent` `Autonomous-Discovery` `Proxy-Evaluation` `Fidelity-Testing` `Search-Orchestration` |
| [**Harness Engineering for LLM-Driven GPU Kernel Generation**](https://arxiv.org/abs/2607.17979) | arXiv | 2026-07 | [GitHub](https://github.com/syhya/mlsys26-flashinfer-contest) | Yue Shui |-| Baidu, Inc. | `CUDA` `Triton` `Harness` `Profile-Backed-Controller` `Artifact-Provenance` `Blackwell` |
| [**Using GUI Agent for Electronic Design Automation**](https://arxiv.org/pdf/2512.11611)                          | arXiv | 2025-12 | [GitHub](https://github.com/aiben-ch/GUI-EDA) |     Chunyi Li     |-| Nanyang Technological University / Shanghai Jiao Tong University / Shanghai AI Laboratory |    `GUI-Agent` `EDA` `CAD` `Multimodal` |
| [**OS-R1: Agentic Operating System Kernel Tuning with Reinforcement Learning**](https://arxiv.org/abs/2508.12551) | arXiv | 2025-08 |                       -                       |    Hongyu Lin     |-|                                             -                                             |          `OS-Kernel` `RL` `Agent` |
| [**GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning**](https://arxiv.org/abs/2507.19457)   | arXiv | 2025-07 |                       -                       | Lakshya A Agrawal |-|                                             -                                             | `Prompt-Engineering` `Reflective-Evolution` |
| [**AlphaEvolve: A Coding Agent for Scientific and Algorithmic Discovery**](https://arxiv.org/abs/2506.13131)      | arXiv | 2025-06 |                       -                       | Alexander Novikov |-|                                             -                                             |    `Coding-Agent` `Scientific-Discovery` |

---

[↑ Back to index](#-introduction)

### 📊 Datasets and Benchmarks

> Evaluation benchmarks and datasets for assessing LLM-generated kernel quality and performance.

[Serving workloads](#serving-workloads) · [Kernel synthesis tasks](#kernel-synthesis-tasks) · [Hardware coverage](#hardware-coverage) · [Verifier and performance limits](#verifier-and-performance-limits) · [Related evaluation tasks](#related-evaluation-tasks)

#### Serving workloads

| Title | Venue | Date | Code | First Author | Last Author | Corresponding Author | Affiliation | Platforms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**Infrathon: Benchmarking Language Agents for Real-World, Long-Horizon AI Infra Optimization**](https://arxiv.org/abs/2611.11995) | arXiv | 2026-11 | - |Zhengyu Hu|Radha Poovendran|Yicheng Ding; Teng Xiao; Radha Poovendran|University of Washington; Allen Institute for AI; University of Pennsylvania; Pyromind Dynamics; Stanford University; RadixArk; University of Texas at Austin; Northwestern University| `Agent-Benchmark` `Long-Horizon` `AI-Infrastructure` `Inference-Optimization` `GPU` |
| [**LMSysDojo: Building Scalable Analytical Agents for Optimizing LLM Serving Systems**](https://arxiv.org/abs/2612.31405) | arXiv | 2026-10 | [Project](https://lmsysdojo.github.io/) | Junyan Cheng | Rui Meng | - | Dartmouth College; Rice University; Google | `vLLM` `SGLang` `Benchmark` `Pull-Requests` `Throughput` |
| [**RSI-Inference Bench: A Long-Horizon Benchmark for Self-Improving Inference Systems**](https://github.com/apple-aiml-research/ml-rsi-inference-bench) | GitHub | 2026-10 | [GitHub](https://github.com/apple-aiml-research/ml-rsi-inference-bench) | Junteng Liu | Ruixiang Zhang |-| Apple | `Inference-Systems` `Coding-Agent` `Long-Horizon` `vLLM` `SGLang` `Day-0-Support` `Regression-Fix` `H100` `B200` |
| [**SiliconBench: Speed, Memory, and Fidelity for LLM Serving on Unified-Memory Desktops**](https://arxiv.org/abs/2609.19169) | arXiv | 2026-09 | [GitHub](https://github.com/WindChimeRan/SiliconBench) | Ranran Haoran Zhang | Rui Zhang |-| Penn State University; University of Illinois Urbana-Champaign; EXO Labs | `Apple-Silicon` `Unified-Memory` `LLM-Serving` `Benchmark` `Latency` `Fidelity` |
| [**InferenceBench: A Benchmark for Open-Ended LLM Inference Optimization by AI Agents**](https://arxiv.org/abs/2607.20468) | arXiv | 2026-07 | [GitHub](https://github.com/aisa-group/InferenceBench) | Jehyeok Yeon | Maksym Andriushchenko |-| AISA | `H100` `vLLM` `SGLang` `Inference-Serving` `Agent-Benchmark` `Open-Ended-Optimization` |
| [**FastKernels: Benchmarking GPU Kernel Generation in Production**](https://arxiv.org/abs/2605.23215)                                                                                                                                                              |    arXiv    | 2026-05 |                                                            -                                                            |   Gabriele Oliaro   | Samyam Rajbhandari |-|                                                                 Snowflake AI Research, CMU, UCSD, Independent Researcher                                                                 |     `CUDA` `Benchmark` `Production-Inference` `Framework-Aligned` |
| [**ISO-Bench: Can Coding Agents Optimize Real-World Inference Workloads?**](https://arxiv.org/abs/2602.19594) | arXiv | 2026-02 | [GitHub](https://github.com/ISO-Bench/ISO-Bench) | Ayush Nangia | Paras Chopra |-| Lossfunk | `vLLM` `SGLang` `Coding-Agent` `Inference-Optimization` `Performance-Patches` `Benchmark` |

#### Kernel synthesis tasks

| Title | Venue | Date | Code | First Author | Last Author | Corresponding Author | Affiliation | Platforms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**SWE-KERNEL-BENCH: A Live Benchmark for GPU Kernel Generation**](https://arxiv.org/abs/2612.21630) | arXiv | 2026-12 | [GitHub](https://github.com/IBM/swe-kernel-bench) | Matan Orbach | Assaf Toledo | - | IBM Research | `CUDA` `Triton` `Benchmark` `Pull-Requests` `Production` |
| [**KACoBench: Kernel-Algorithm Co-Optimization for Neural Network Inference**](https://arxiv.org/abs/2612.05286) | arXiv | 2026-12 | - |Heshen Zhan|Ruoyu Sun|Ruoyu Sun|ByteDance Seed; The Chinese University of Hong Kong, Shenzhen; Shenzhen Loop Area Institute; SICIAM; The Hong Kong University of Science and Technology| `Kernel-Algorithm` `Co-Optimization` `Model` `Module` `Local-Kernel` `Agent-Benchmark` |
| [**MetaKernelBench: Measuring GPU Kernel Knowledge Transfer Beyond Code**](https://arxiv.org/abs/2610.05014) | arXiv | 2026-10 | - | Xueyi Chen | Huan Wang |-| - | `Knowledge-Transfer` `CuTe-DSL` `TIRx` `Agent-Memory` `Kernel-Benchmark` |
| [**D2K-Bench: Can LLM Agents Turn Expert Designs into Efficient GPU Kernels?**](https://arxiv.org/abs/2610.03226) | arXiv | 2026-10 | - | Daifeng Li | Dayiheng Liu |-| - | `GPU-Kernel` `Design-Guidance` `Dataflow` `Optimization-Knowledge` `Agent-Benchmark` |
| [**CUDABench: Benchmarking LLMs for Text-to-CUDA Generation**](https://arxiv.org/abs/2603.02236)                                                                                                                                                                 |    arXiv    | 2026-03 |                                      [GitHub](https://github.com/CUDA-Bench/CUDABench)                                      |           Jiace Zhu            |            An Zou             |-|                                 Shanghai Jiao Tong University                                 | `CUDA` `LLM` `Text-to-CUDA` `Benchmark` |
| [**KernelBook: PyTorch to Triton Code Translation Dataset**](https://huggingface.co/datasets/GPUMODE/KernelBook)                                                                                                                                                                     | HuggingFace | 2025-05 |                            [🤗 Dataset](https://huggingface.co/datasets/GPUMODE/KernelBook)                             |               -                |               -               |-|                                             -                                             |         `Triton` `PyTorch` |
| ![Star](https://img.shields.io/github/stars/NVIDIA/compute-eval.svg?style=social&label=Star) [**ComputeEval: An Open Source Framework for Evaluating LLMs on CUDA**](https://developer.nvidia.com/blog/announcing-computeeval-an-open-source-framework-for-evaluating-llms-on-cuda/) | NVIDIA Blog | 2025-04 |                                    [GitHub](https://github.com/NVIDIA/compute-eval)                                     | Daniel Rodriguez, Navyaa Sanan |               -               |-|                                          NVIDIA                                           |     `CUDA` `CCCL` `Benchmark` |
| ![Star](https://img.shields.io/github/stars/thunlp/TritonBench.svg?style=social&label=Star) [**TritonBench: Benchmarking Large Language Model Capabilities for Generating Triton Operators**](https://arxiv.org/abs/2502.14752)                                                      |  ICML 2025  | 2025-02 | [GitHub](https://github.com/thunlp/TritonBench) • [🤗 Dataset](https://huggingface.co/collections/LiShangZ/tritonbench) |          Jianling Li           |               -               |-|                                             -                                             |          `Triton` `CUDA` |
| ![Star](https://img.shields.io/github/stars/ScalingIntelligence/KernelBench.svg?style=social&label=Star) [**KernelBench: Can LLMs Write Efficient GPU Kernels?**](https://arxiv.org/abs/2502.10517)                                                                                  |  ICML 2025  | 2025-02 |                              [GitHub](https://github.com/ScalingIntelligence/KernelBench)                               |          Anne Ouyang           |               -               |-|                                             -                                             |               `CUDA` |

#### Hardware coverage

| Title | Venue | Date | Code | First Author | Last Author | Corresponding Author | Affiliation | Platforms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**KernelRank: Benchmarking LLM Kernel Optimization for RSI Infrastructure across GPU, PPU, and NPU**](https://arxiv.org/abs/2612.24105) | arXiv | 2026-12 | [Project](https://kernelrank.github.io/) | Yuheng Si | Yu Li | Yu Li | Zhejiang University; Li Auto Inc.; Nankai University; KAUST; HiRun | `GPU` `PPU` `NPU` `Benchmark` `RSI` |
| [**CANN Bench 2: Evolving a Hardware-Anchored Kernel Benchmark to the Frontier**](https://arxiv.org/abs/2612.04382) | arXiv | 2026-11 | [GitCode](https://gitcode.com/cann/cann-bench) | Jiasheng Li | Yuwei Fan | Yuwei Fan; Xue-Jian Gao | Huawei; Nanjing University | `Ascend` `NPU` `CANN` `Benchmark` `Correctness` `Performance` |
| [**PallasBench: Can Agents Beat Expert TPU Kernels?**](https://arxiv.org/abs/2612.31396) | arXiv | 2026-11 | [JAXBench](https://github.com/AI-Hypercomputer/accelerator-agents/tree/main/JAXBench) | Cathy Gao | Sethu Sankaran | Sethu Sankaran | Google | `TPU` `Pallas` `JAX` `Benchmark` `Expert-Baselines` |
| [**AscendGYM: A Cost-Aware Kernel Optimization Benchmark for Real-World Workloads on Ascend NPUs**](https://arxiv.org/abs/2611.17621) | arXiv | 2026-11 | [GitHub](https://github.com/SLAI-AITP/AscendGYM) |AI Training Platform Team|Zhiquan Luo|-|Shenzhen Loop Area Institute| `Ascend-NPU` `Kernel-Optimization` `Real-Workload-Shapes` `Cost-Aware` `Agent-Benchmark` |
| [**AscendArena: Can Coding Agents Optimize Production-Grade NPU Kernels?**](https://arxiv.org/abs/2612.25206) | arXiv | 2026-10 | [Project](https://ascend-arena.kernelhive.ai/) | Zixiao Huang | Xiangfeng Wang | Ruoyu Sun; Xiangfeng Wang | East China Normal University; Shenzhen Loop Area Institute; Shenzhen Research Institute of Big Data; Autokernel (Shenzhen); The Chinese University of Hong Kong (Shenzhen) | `AscendC` `NPU` `CANN` `Benchmark` `Repository-Level` |
| [**AMDKernelVault: Large-Scale Datasets and Agentic Training for AMD GPU Kernel Optimization**](https://arxiv.org/abs/2609.12471) | arXiv | 2026-09 | [Code](https://github.com/AMD-AGI/hip_kernel_llm_lab) · [Dataset](https://huggingface.co/datasets/amd/AIG-Datasets) | Ji Liu | Emad Barsoum |-| AMD | `HIP` `Triton` `ROCm` `Dataset` `Agentic-Generation` `Execution-Verified` `SFT` `RL` |
| [**PTXBench: Benchmark and Adapt LLMs for GPU Kernel Optimization with Architecture-specific PTX**](https://arxiv.org/abs/2608.17379) | arXiv | 2026-08 | [GitHub](https://github.com/zhang677/PTXBench) | Genghan Zhang | Kunle Olukotun |-| Stanford University; Carnegie Mellon University; RadixArk; Independent Researchers | `CUDA` `PTX` `Benchmark` `H100` `B200` `Target-Instruction-Execution` `SFT` |
| [**KernelGenBench: A Multi-Source and Multi-Chip Benchmark for LLM-based Kernel Generation**](https://arxiv.org/abs/2607.27231) | arXiv | 2026-07 | [GitHub](https://github.com/flagos-ai/KernelGenBench) | Peiyu Zang | Yonghua Lin |-| Institute of Automation, CAS; Peking University; BAAI; BNU; BJTU | `Triton` `Benchmark` `Multi-Source` `Multi-Chip` `Portability` `Token-Cost` |
| ![Star](https://img.shields.io/github/stars/wzzll123/MultiKernelBench.svg?style=social&label=Star) [**MultiKernelBench: A Multi-Platform Benchmark for Kernel Generation**](https://www.arxiv.org/abs/2507.17773)                                                                    |    arXiv    | 2025-07 |                                 [GitHub](https://github.com/wzzll123/MultiKernelBench)                                  |         Zhongzhen Wen          |               -               |-|                                             -                                             |        `CUDA` `CANN` `TPU` |
| [**NPUEval: Optimizing NPU Kernels with LLMs and Open Source Compilers**](https://arxiv.org/abs/2507.14403)                                                                                                                                                                          |    arXiv    | 2025-07 |                                                            -                                                            |         Sarunas Kalade         |               -               |-|                                             -                                             |               `NPU` |
| [**HeCBench: Heterogeneous Computing Benchmark Suite**](https://github.com/zjin-lcf/HeCBench)                                                                                                                                                                                        |   GitHub    |    -    |                                     [GitHub](https://github.com/zjin-lcf/HeCBench)                                      |               -                |               -               |-|                                             -                                             |  `CUDA` `Heterogeneous-Computing` |

#### Verifier and performance limits

| Title | Venue | Date | Code | First Author | Last Author | Corresponding Author | Affiliation | Platforms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**Lightspeed: Trustworthy Feedback for Agentic Improvement Loops, Tested on CUDA Kernel Optimization**](https://arxiv.org/abs/2612.37458) | arXiv | 2026-12 | - | Sicheng Zhao | - | - | Trinity College Dublin | `CUDA` `Agent` `Tree-Search` `Benchmarking` `Correctness` |
| [**Dragstrip: Measuring GPU Optimization by Coding Agents as Pass Rates Approach Saturation**](https://arxiv.org/abs/2612.21036) | arXiv | 2026-12 | - | Mingzhe Du | See-Kiong Ng | Mingzhe Du | National University of Singapore; Nanyang Technological University; CAIR, VinUniversity | `OpenMP` `CUDA` `Agent` `Benchmark` `Porting` `End-to-End` |
| [**Beyond Speedups: Capability, Correctness, and Coverage in Agentic Kernel Generation**](https://arxiv.org/abs/2612.15895) | arXiv | 2026-12 | - | Ankita Nayak | Natalie Serrino | - | Gimlet Labs | `GPU` `Evaluation` `Speed-of-Light` `Correctness` `Shape-Coverage` |
| [**A Contract-Grade Verifier for LLM-Generated GPU Kernels, and a Native Blackwell Backward for the Gated-Linear-Recurrence Family**](https://arxiv.org/abs/2608.12700) | arXiv | 2026-08 | [Zenodo](https://doi.org/10.5281/zenodo.21563213) | Rishi Shah | Rishav Shrestha |-| E3A Healthcare | `CUDA` `Triton` `Blackwell` `Verification` `Benchmark` `KernelBench` `Correctness-Contracts` `GDN` |
| [**KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?**](https://arxiv.org/abs/2607.16241) | arXiv | 2026-06 | [GitHub](https://github.com/facebookresearch/kernel_bench_verified) | Yunxiang Zhang | Will Su |-| Meta; FAIR at Meta Superintelligence Lab; Stanford University | `CUDA` `KernelBench` `TF32-Baseline` `Hidden-Tests` `Memory-Efficiency` `Reward-Hacking` |
| [**KernelBenchX: A Comprehensive Benchmark for Evaluating LLM-Generated GPU Kernels**](https://arxiv.org/abs/2605.04956)                                                                                                                                           |    arXiv    | 2026-05 |                                                            -                                                            |      Han Wang       |      Jun Zhu       |-|                                                                                                                                          -                                                                                                                                          |     `CUDA` `Benchmark` `Failure-Analysis` `Kernel-Generation` `Evaluation` |
| [**SOL-ExecBench: Speed-of-Light Benchmarking for Real-World GPU Kernels Against Hardware Limits**](https://arxiv.org/abs/2603.19173)                                                                                                                                                            |    arXiv    | 2026-03 |                                                            -                                                            |          Edward Lin            |         Humphrey Shi          |-|                                           NVIDIA                                            |     `CUDA` `Benchmark` `SOL` `Hardware-Limits` |
| [**RooflineBench: A Benchmarking Framework for On-Device LLMs via Roofline Analysis**](https://arxiv.org/abs/2602.11506)                                                                                                                                                            |    arXiv    | 2026-02 |                                                            -                                                            |            Zhen Bi             |               -               |-| Huzhou University, Banbu AI Foundation, Institution of Automation, Chinese Academy of Sciences, Carnegie Mellon University, University of Edinburgh |     `Roofline` `Benchmark` `On-Device-LLM` |
| [**GPUFLOPBench: Counting Without Running: Evaluating LLMs' Reasoning About Code Complexity**](https://arxiv.org/abs/2512.04355)                                                                                                                                                     |    arXiv    | 2025-12 |                           [GitHub](https://github.com/Scientific-Computing-Lab/gpuFLOPBench)                            |         Gregory Bolet          |               -               |-|  Virginia Tech / Lawrence Livermore National Laboratory / Stanford University / Technion  | `CUDA` `FLOP-Counting` `Benchmark` |

#### Related evaluation tasks

| Title | Venue | Date | Code | First Author | Last Author | Corresponding Author | Affiliation | Platforms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [**VitaKernels: Unlocking Hidden Speedups in Scientific AI via Agentic GPU Kernel Optimization**](https://arxiv.org/abs/2612.22237) | arXiv | 2026-12 | [GitHub](https://github.com/xinwuye/VitaKernels) | Xinwu Ye | Shenghua Gao | He Cao; Shenghua Gao | The University of Hong Kong; AbIntelli; The Chinese University of Hong Kong; IDEA; Chinese Academy of Sciences; Fudan University; Alibaba; Tsinghua University | `CUDA` `Benchmark` `Scientific-AI` `GPU-Profiling` |
| [**HPCAgent-Bench: A Framework for Sound Benchmarking of Code-Optimizing Agents, Harnesses, and Skills**](https://arxiv.org/abs/2610.20673) | arXiv | 2026-10 | - | Yakup Koray Budanaz | Torsten Hoefler |-| ETH Zurich | `CPU` `GPU` `HPC` `Benchmark` `Agent-Harness` `Skills` `C` `Fortran` `NumPy` |
| [**GUI-EDA: A Large-Scale Dataset for GUI Agent in Electronic Design Automation**](https://arxiv.org/pdf/2512.11611)                                                                                                                                                                 |    arXiv    | 2025-12 |                                      [GitHub](https://github.com/aiben-ch/GUI-EDA)                                      |           Chunyi Li            |               -               |-| Nanyang Technological University / Shanghai Jiao Tong University / Shanghai AI Laboratory | `GUI-Agent` `EDA` `CAD` `Dataset` |
| [**EquiBench: Benchmarking Code Reasoning Capabilities of Large Language Models via Equivalence Checking**](https://arxiv.org/abs/2502.12466)                                                                                                                                        |    arXiv    | 2025-02 |                                                            -                                                            |          Anjiang Wei           |               -               |-|                                             -                                             |          `Code-Reasoning` |
| [**Comparing Llama-2 and GPT-3 LLMs for HPC kernels generation**](https://arxiv.org/abs/2309.07103)                                                                                                                                                                                  |  LCPC 2023  | 2023-09 |                                                            -                                                            |       Pedro Valero-Lara        |               -               |-|                                             -                                             |               `HPC` |

---

[↑ Back to index](#-introduction)

### 🛠 Traditional Kernel Optimization

> Manual kernel optimization techniques, DSLs, and educational resources for understanding GPU programming fundamentals.

| Title                                                                                                                                                                                                |  Date   |                                  Topics & Resources                                   |
| :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-----: | :-----------------------------------------------------------------------------------: |
| [**Weave: Fine-Grained Dynamic SM Scheduling in an MoE Megakernel for Compute-Communication Overlap**](https://arxiv.org/abs/2609.21483) | 2026-09 | `MoE` `Expert-Parallelism` `Persistent-Megakernel` `Dynamic-SM-Scheduling` `Compute-Communication-Overlap` `4×H100` |
| [**MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding**](https://arxiv.org/abs/2609.04244) | 2026-08 | `CUDA` `H200` `Quantized-MoE` `Persistent-Megakernel` `vLLM` • [GitHub](https://github.com/flashinfer-ai/flashinfer/tree/main/csrc/fused_moe/monomoe) |
| [**Evaluating CUDA Tile for AI Workloads on Hopper and Blackwell GPUs**](https://arxiv.org/abs/2604.23466)                                                                                          | 2026-04 | `First Author: Divakar Kumar Yadav` `Corresponding Author: Deepak Kumar` `University of Wisconsin-Milwaukee` `Illinois Institute of Technology` |
| [**Execution-Centric Characterization of FP8 Matrix Cores, Asynchronous Execution, and Structured Sparsity on AMD MI300A**](https://arxiv.org/abs/2602.10262)                                      | 2026-02 |                    `AMD-GPU` `MI300A` `FP8` `Asynchronous-Execution` `Structured-Sparsity`                    |
| [**Fast and Fusiest: An Optimal Fusion-Aware Mapper for Accelerator Modeling and Evaluation**](https://arxiv.org/abs/2602.15166)                                                                  | 2026-02 |                    `Accelerator-Modeling` `Fusion` `Mapper` `Optimization`                    |
| [**CuTe — NVIDIA CUTLASS Documentation**](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/index.html)                                                                                     | 2025-12 |                          `CUDA` `Layout` `Tensor` `Library`                           |
| [**NineToothed: A DSL based on Triton**](https://github.com/InfiniTensor/ninetoothed)                                                                                                                |  2025   |        `Triton` `DSL` • [GitHub](https://github.com/InfiniTensor/ninetoothed)         |
| [**Helion: A Python-embedded DSL for ML Kernels**](https://github.com/pytorch/helion)                                                                                                                |  2025   |             `PyTorch` `DSL` • [GitHub](https://github.com/pytorch/helion)             |
| [**HipKittens: Fast and Furious AMD Kernels**](https://arxiv.org/abs/2511.08083)                                                                                                                     | 2025-11 |        `AMD-GPU` `HIP` • [GitHub](https://github.com/HazyResearch/HipKittens)         |
| [**FlashMoBA: Optimizing Mixture of Block Attention**](https://arxiv.org/abs/2511.11571)                                                                                                             | 2025-11 |   `CUDA` `Attention` `Sparse` • [GitHub](https://github.com/mit-han-lab/flash-moba)   |
| [**TileLang: A Compiler for Tile-Based Accelerators**](https://arxiv.org/abs/2504.17577)                                                                                                             | 2025-04 |           `DSL` `Compiler` • [GitHub](https://github.com/tile-ai/tilelang)            |
| [**Can Tensor Cores Benefit Memory-Bound Kernels? (No!)**](https://arxiv.org/abs/2502.16851)                                                                                                         | 2025-02 |                        `Tensor-Core` `Memory-Bound` `Analysis`                        |
| [**ThunderKittens: A DSL for High-Performance Tensor Computations**](https://arxiv.org/abs/2410.20399)                                                                                               | 2024-10 | `CUDA` `Tensor-Core` `DSL` • [GitHub](https://github.com/HazyResearch/ThunderKittens) |
| [**How To Write A Fast Matrix Multiplication From Scratch With Tensor Cores**](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html) | 2024-08 |                            `Tutorial` `Tensor-Core` `GEMM`                            |
| [**Tensor Kernels (TK)**](https://hazyresearch.stanford.edu/blog/2024-05-12-tk)                                                                                                                      | 2024-05 |                          `Blog` `Tensor-Core` `Optimization`                          |
| [**CUDA Matrix Multiplication**](https://siboehm.com/articles/22/CUDA-MMM)                                                                                                                           | 2022-06 |                               `Tutorial` `CUDA` `GEMM`                                |

---

[↑ Back to index](#-introduction)

## 🌟 Community & Resources

### 🧰 Open-Source Tools & Frameworks

> Agentic kernel optimization systems and hands-on CUDA engineering resources.

| Title                                                                                                                                 |  Date   | Code | Topics |
| :------------------------------------------------------------------------------------------------------------------------------------ | :-----: | :--: | :----: |
| ![Star](https://img.shields.io/github/stars/TongmingLAIC/AKO4ALL.svg?style=social&label=Star) [**AKO4ALL: Agentic Kernel Optimization for All**](https://github.com/TongmingLAIC/AKO4ALL) | 2026-03 | [GitHub](https://github.com/TongmingLAIC/AKO4ALL) | `Agent` `CUDA` `Triton` `NCU` `Iterative-Optimization` `KernelBench` |
| ![Star](https://img.shields.io/github/stars/RLsys-Foundation/TritonForge.svg?style=social&label=Star) [**TritonForge: PyTorch to Triton training framework**](https://github.com/RLsys-Foundation/TritonForge) | 2025-09 | [GitHub](https://github.com/RLsys-Foundation/TritonForge) | `Triton` `SFT` `RL` `Multi-Turn` `Cross-Platform` |
| ![Star](https://img.shields.io/github/stars/0satan0/KernelMem.svg?style=social&label=Star) [**KernelMem: Automatic CUDA Kernel Generation and Optimization with Memory**](https://github.com/0satan0/KernelMem) |    -    | [GitHub](https://github.com/0satan0/KernelMem) | `CUDA` `Multi-Agent` `Memory` `NCU` `NSYS` `KernelBench` |
| [**vitamin-cuda: Hands-on CUDA Learning Path with PyTorch Extensions**](https://github.com/WingEdge777/vitamin-cuda)                  |    -    | [GitHub](https://github.com/WingEdge777/vitamin-cuda) | `CUDA` `Tutorial` `PyTorch` `Learning` |

---

### 📰 Industry Blogs & News

| Title                                                                                                                                                                                               |  Date   |                  Topics                   |
| :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-----: | :---------------------------------------: |
| [**Benchmarking LLMs on AI-Generated CUDA Code with ComputeEval 2025.2**](https://developer.nvidia.com/blog/benchmarking-llms-on-ai-generated-cuda-code-with-computeeval-2025-2/)                   | 2025-11 | `NVIDIA` `ComputeEval` `CUDA` `Benchmark` |
| [**Announcing ComputeEval, an Open Source Framework for Evaluating LLMs on CUDA**](https://developer.nvidia.com/blog/announcing-computeeval-an-open-source-framework-for-evaluating-llms-on-cuda/)  | 2025-04 | `NVIDIA` `ComputeEval` `CUDA` `Framework` |
| [**Automating GPU Kernel Generation with DeepSeek-R1 and Inference Time Scaling**](https://developer.nvidia.com/blog/automating-gpu-kernel-generation-with-deepseek-r1-and-inference-time-scaling/) |  2025   |       `NVIDIA` `DeepSeek-R1` `CUDA`       |

### 🏆 Competitions & Challenges

| Event                                                                                     |  Date   |   Platform   |
| :---------------------------------------------------------------------------------------- | :-----: | :----------: |
| [AMD Developer Challenge 2025](https://www.datamonsters.com/amd-developer-challenge-2025) | 2025-04 |  `AMD-GPU`   |
| [GPU Mode Leaderboard](https://www.gpumode.com/)                                          | Ongoing | `AMD` `CUDA` |

---

[↑ Back to index](#-introduction)

## 🤝 Contributing

We welcome contributions! If you know of a paper, tool, or resource that should be included, please:

1. **Fork** this repository
2. **Add** your entry following the existing format
3. **Submit** a pull request with a brief description

### Contribution Guidelines

- Ensure the paper/resource is relevant to LLM-based kernel generation or GPU optimization
- Include proper citation with title, venue, date, and links
- Add appropriate topic tags
- Choose the closest research question and sort by date within that group (newest first)
- Check for duplicates before submitting

---

## 📄 Citation

For the preprint and study data, use the [survey citation](survey/README.md#cite-the-survey). For the curated collection, use the following entry.

```bibtex
@misc{awesome-llm-kernel-agent,
  author = {Haiyan Qin},
  title = {Awesome LLM Kernel Agent: A Curated Collection of LLM-Driven GPU Kernel Generation Research},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/qhy991/Awesome-LLM-Kernel-Agent}
}
```

---

## 📜 License

[![CC0](https://licensebuttons.net/p/zero/1.0/88x31.png)](https://creativecommons.org/publicdomain/zero/1.0/)

The curated list is licensed under a [Creative Commons Zero v1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) license.

---

<div align="center">

**⭐ If you find this repository helpful, please consider giving it a star! ⭐**

Maintained with ❤️ by the community

_Last Updated: December 2026_

</div>
