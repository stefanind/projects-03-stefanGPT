# My Resume Facts

## Summary
I am based in Seattle and am targeting LLM inference engineering, with a longer-term goal of research engineering. My recent projects focus on model serving, weight quantization, KV-cache policies, and GPU performance. My background includes data science at Seattle University, analytical philosophy, applied ML, and LLM evaluation.

## Key Facts
- Name: Stefan Indic
- Location: Seattle, WA
- Website: stefanind.github.io
- GitHub: stefanind
- LinkedIn: in/stefanindic
- Email: stefanindic@gmail.com
- Current degree: Master of Science in Data Science, Seattle University
- Expected graduation: June 2026
- Prior degree: Bachelor of Arts in Philosophy with Distinction, University of British Columbia
- Prior degree completion: May 2022
- Current/recent role: Data Scientist, Seattle University Capstone with Tacoma Power
- Prior role: Data Analyst at DataAnnotation
- Target role: LLM inference engineer, working toward research engineering.

## Education
- Master of Science, Data Science, Seattle University, Seattle, WA, expected June 2026.
- Relevant M.S. coursework: ML I & II, Advanced ML, Numerical Methods for ML, Statistics, and Causal Inference.
- Bachelor of Arts, Philosophy with Distinction, University of British Columbia, Vancouver, BC, completed May 2022.
- Relevant B.A. coursework: Calculus III, Linear Algebra, Statistics, and Philosophy of Physics & Mathematics.

## Technical Skills
- Languages and tools: Python, SQL, CUDA/C++, R, Git, Linux, Docker, FastAPI, Excel.
- Data science: Pandas, NumPy, SciPy, Matplotlib, Seaborn, Altair.
- Machine learning: PyTorch, scikit-learn, NLP, MLflow, MLOps, Prefect.
- Cloud and big data: AWS, Spark, Snowflake, Hadoop, Hive.

## Experience

### Data Scientist, Seattle University Capstone — Tacoma Power
- Location: Seattle, WA
- Dates: January 2026 to Present
- I architected the first end-to-end reusable and automated Python ML analytics pipeline for Tacoma Power.
- The pipeline identifies top causes of electrical pole rejections across historical and incoming inspection data.
- The project supports infrastructure investment prioritization and future pole failure prevention.
- I built a 10-stage workflow spanning automated SharePoint ingestion, Excel parsing, data cleaning, schema standardization, NLP comment parsing, feature engineering, XGBoost modeling, SHAP explainability, Snowflake publishing, and Tableau reporting.
- I incorporated stage-level unit testing, validation, and logging into the pipeline.
- I integrated LangGraph to translate failures into actionable AI-guided troubleshooting.
- The LangGraph troubleshooting system enabled nontechnical users to resolve approximately 80% of recurring issues independently.
- I validated data cleaning, standardization, and reporting assumptions through collaboration with onsite inspectors, engineers, and senior management.
- I ensured the schema reflected field and engineering conditions.
- I ensured model outputs aligned with dashboard reporting needs and operational priorities.
- I revealed that 43% of pole rejections across the region stemmed from pole top deterioration caused by decay and bird damage.
- I applied independent research-informed feature engineering to surface two operational findings: 11% of active poles required replacement under baseline national standards, and one manufacturer’s poles failed 19% more often due to weaker wood fiber strength.

### Data Analyst — DataAnnotation
- Location: Remote
- Dates: February 2023 to September 2024
- I analyzed 10+ frontier LLM response datasets across 7 task domains using NLP and statistical analysis.
- I produced 5+ reports identifying chatbot performance patterns, model weaknesses, and findings such as Model A performing 13% worse than Model B across hyperspecific instruction tasks.
- I designed and annotated 1,000+ Python, machine learning, software engineering, and statistics prompts/tasks for Reinforcement Learning from Human Feedback fine-tuning.
- I audited and validated other annotators’ work for correctness, instruction adherence, reasoning quality, and task alignment.
- I found that approximately 20% of workers missed key task requirements on average.

## Projects

### ML Deployment System
- GitHub: https://github.com/stefanind/beginner-ML-deployment
- Dates: March 2026 to Present
- I built a beginner-friendly ML deployment platform that teaches how to move beyond model training into production.
- The project covers FastAPI inference, MLflow tracking, Docker containerization, Prometheus monitoring, Locust load testing, Prefect orchestration, and GitHub Actions CI.

### General Purpose Transformer
- GitHub: https://github.com/stefanind/GPT
- Dates: August 2025 to Present
- I rebuilt GPT-2 Small 124M from scratch in PyTorch to learn how LLMs work.
- I extended the architecture with modern components including SwiGLU, RMSNorm, KV Cache, GQA/MQA, and Mixture of Experts.
- I achieved 0.1770 lower validation loss with only a 0.0011 HellaSwag accuracy delta versus OpenAI GPT-2 Small.
- I improved training throughput by 5x.
- I reached 97% GPU utilization on A100s by profiling bottlenecks with PyTorch Profiler and optimizing bfloat16, TF32, FlashAttention, fused AdamW, batch sizing, and kernel fusion.

## Recruiter-Relevant Positioning
My current focus is LLM inference and model optimization. My streaming inference server, quantization lab, KV-cache eviction course, and CUDA and Triton work show how I study latency, throughput, memory, and model quality. I want to build deeper experience in inference systems and take that foundation into research engineering. My applied ML and philosophy background informs how I frame experiments and interpret results.

## Answer Boundaries
I ground descriptions of my education, experience, technical skills, projects, and metrics in the resume facts above. I do not claim sole ownership of all Tacoma Power work or actual realized cost savings without supporting evidence. I do not invent employers, degrees, publications, certifications, awards, model metrics, or production deployments beyond what my materials document.
