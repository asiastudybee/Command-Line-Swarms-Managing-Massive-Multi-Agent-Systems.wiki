Welcome to the Ollama To Test Running Multiple Concurrent Offline LLM Agents wiki!

## Introduction

Running large scale multi-agent artificial intelligent (AI) systems – where dozens or hundreds of large language models (LLMs) collaborate together in parallel to solve a problem – has become an interesting topic and concept that is commonly mentioned in the news. But, how practical is it to accomplish something like this to solve any challenge? Since supercomputers and large cloud clusters can vary in cost, availability, and setup complexity, a reasonable question is how would a researcher go about using free open-source software running on their laptop computer to tackle a challenge using multiple parallel LLM agents? And how many useful LLM agents are expected to be able to work together?

This article contains expected hardware limits when running parallel LLM agents via Ollama on a commercially available personal computer. It also describes how get setup to run experiments, how the local LLMs handle text processing, and there’s a step by step walkthrough of an experiment where 100 LLM agents were tasked with working together in parallel to try and narrow down the best set of classifier hyperparameters for a machine learning model. Bottlenecks and limitations encountered will be described and this article quickly mentions a few other larger scale cloud-related options that could be available and useful to UCLA students and professors that are looking to manage a much larger project.

---

## Background: Local LLMs and Ollama

Currently, it’s not practical to expect to be able to run thousands of impressive/noteworthy offline LLMs on the average computer today without any additional hardware or cloud connections. Even hoping to run a hundred offline LLMs on a typical personal laptop seems doubtfully feasible unless possibly if the LLMs are very small and highly specialized for the task. However, figuring out how or where to get hundreds or thousands of specialized micro LLMs and measuring their usefulness will need to be saved for a future article. However, this article’s purpose is about conveying what does work and what can be expected: such as open-weight LLM models that have been pretrained, are around a 5GB file download, and which can respond to prompts within a few seconds.

When a message is passed to an open source, offline, 5GB LLM from Ollama (a pocket llama), (the inference step) where the input contains letters, numbers, and symbols, (not image data unless specifically trained on images), the text string gets converted into tokens which goes through a dense embedding ID mapping process, and then gets matrix multiplied though the model’s neural network layers of fixed pretrained weights.

### Model size descriptions, tools, and limitations:

* Less than 1GB models usually have small context window limits and struggle with general requests and diverse topics.
* Pocket llamas (approx. 32K context window) can be expected to respond well to diverse and generalized English language requests, and some specialized models can debug, fix, and generate code [1].
* Ollama contains and provides free and open-source downloadable pocket llamas and LLM management software for command-line locally operated workflows [1], [2].
* Context window size indicates approximately how large an input to a single working LLM can be. For the llama3.1 (8B) model, a terminal warning hinted at a 8k token context limit, which is about 33,000 chars in a text string using a standard 21:5 conversion ratio for English text-based queries.
* Shared GPU Memory vs VRAM is an essential concept to know before spending money on a new computer for LLM processing. An NVIDIA GeForce RTX 4070 GPU might come with 8GB of dedicated VRAM and 15.9GB of shared GPU memory – the 8GB VRAM GPU size is the most essential part of the GPU system that allows Ollama to accelerate model requests with CUDA fully inside the GPU. Shared GPU memory processes with RAM which is much slower for LLM processing[2], [3].
* Python driver script - Although the models can receive input text in different ways, it’s helpful to use a python driver script that imports pydantic’s BaseModel, and Field, and imports crewai’s Agent, Task, Crew, and LLM in order to work parallel pocket llamas, and to setup the entire experiment and have the constraints, tasking, and full coordination of the entire experiment done all in one script [4], [5].

---

## Step-by-Step Setup and a Walkthrough

The experiment was performed on a laptop with 32GB of RAM, an i9 Intel CPU, an Intel UHD Graphics iGPU, and an NVIDIA GeForce RTX 4070 Laptop GPU that contains 8GB of dedicated VRAM. The software used to manage the parallel processing pocket llamas included the Ollama server/CLI [1] and python running on a Git Bash (MINGW64) terminal (unix-like command shell).

### Autonomously Tuning a Classifier’s Hyperparameters

In order to test the setup and the pocket llamas in a meaningful and realistic way, a machine learning project was chosen as the core of the experiment where there were initially 10 parallel pocket llamas using python’s CPU-based scikit-learn classifier to tune hyperparameters for a machine learning model.

1. Dataset: The Breast Cancer Wisconsin Dataset was used, and it was separated into 80% used for training and 20% used for testing. (A validation set was not used at the time, but future experiments will ideally use 15% of the data for validation and 15% for testing.)
2. Model: The MLPClassifier (multi-layer perceptron) from python’s scikit-learn package was selected as the machine learning classifier model with adjustable hyperparameters being hidden_layer_sizes, alpha, and learning_rate_init.
3. Three tuning iterations: Over 3 epochs (three full training events), 100 agents per task were created in a loop (for i in range(1, 101)) with async_execution=True [4], [5], and the agents coordinated and learned from their results with a blackboard_history cumulative string variable that saved each agent’s hyperparameter selections and results. This cumulative string variable was then passed to the new set of 100 agents at the start of each new epoch.

## Results: 

Running all 100 ollama/qwen2.5-coder:7b agents and waiting for them to completely finish the first epoch with all of their results accumulated in the blackboard_history variable took approximately 2 minutes. Ollama was showing 12.3% CPU usage, 2993.9 MB (on average) memory (RAM) usage, and 0.1 MB/s disk usage. Throughout the entire experiment, the dedicated NVIDIA RTX 4070 GPU memory showed it was only using 4.6GB the entire time. And a little while after the test, the GPU memory went back down to 0GB.

<img width="267" height="65" alt="image" src="https://github.com/user-attachments/assets/624615db-f735-4061-89f4-4af14533b8d6" />

Figure 1. Code Snippet 1. CrewAI LLM setup: Ollama used the localhost server at port 11434 and the ollama/qwen2.5-coder:7b LLM model

<img width="432" height="496" alt="image" src="https://github.com/user-attachments/assets/8332a9c1-e2a1-4e50-937c-a6b1ac1da815" />

Figure 2. Terminal output of the complete 3-epoch test run using 3 concurrent LLM agents, showing per-agent hyperparameter selections (`Neurons`, `Alpha`, `LR`), test accuracies across epochs 1–3, and the final best accuracy of 97.37%.

<img width="442" height="248" alt="image" src="https://github.com/user-attachments/assets/ba7abc44-c5ee-4429-b530-7cf20e1f05ab" />

Figure 3. Terminal output showing the final agents (Agents 85–100) of the 100-agent swarm completing Epoch 1 around the 2-minute timer mark and beginning Epoch 2.

---

## Conclusion

Using a 32GB RAM + Intel i9 laptop with an NVIDIA GeForce RTX 4070 laptop GPU to manage/coordinate/facilitate 100 ollama/qwen2.5-coder:7b agents with CrewAI to perform MLPClassifier CPU-based training, the first epoch was completed in about 2 minutes with 12.3% CPU usage, 2993.9MB of RAM usage, and 0.1MB/s of disk usage [1], [4], [5].

---

## REFERENCES

[1] Ollama, "qwen2.5-coder," ollama.com, 2026. [Online]. Available: https://ollama.com/library/qwen2.5-coder [Accessed: Dec. 11, 2026].

[2] OllamaHerd, "Ollama Parallel Requests: How to Set OLLAMA_NUM_PARALLEL," ollamaherd.com, Dec. 1, 2026. [Online]. Available: https://ollamaherd.com/guides/ollama-concurrent-requests [Accessed: Dec. 11, 2026].

[3] C. Mouzouni, "Local LLM Server: Ollama, LM Studio, vLLM, llama.cpp (2026)," cohorte.co, Sep. 20, 2026. [Online]. Available: https://cohorte.co/blog/local-llm-openai-compatible-server [Accessed: Dec. 11, 2026].

[4] CrewAI, "Tasks - CrewAI Documentation," docs.crewai.com, 2026. [Online]. Available: https://docs.crewai.com/v1.15.33/en/concepts/tasks [Accessed: Dec. 11, 2026].

[5] CrewAI, "Sequential Processes - CrewAI Documentation," docs.crewai.com, 2026. [Online]. Available: https://docs.crewai.com/v1.11.0/en/learn/sequential-process [Accessed: Dec. 11, 2026].

[6] UCLA Institute for Digital Research and Education (IDRE), "Requesting an account," UCLA Hoffman2 Cluster, Feb. 26, 2023. [Online]. Available: https://www.hoffman2.idre.ucla.edu/Accounts/Requesting-an-account.html [Accessed: Dec. 11, 2026].