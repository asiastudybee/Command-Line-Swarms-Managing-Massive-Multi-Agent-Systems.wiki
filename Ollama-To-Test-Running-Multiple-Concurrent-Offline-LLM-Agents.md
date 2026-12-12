Welcome to the Ollama To Test Running Multiple Concurrent Offline LLM Agents wiki!

In this wiki, we'll be learning about low cost or free DIY options, available to anybody with a decent computer, based on the concept of managing a multi agent swarm system where AI agents work simultaneously together on a task to do something interesting. There has been some news recently about exciting projects done with multiple hundreds of AI agents working together and simultaneously to solve especially medical challenges, so understanding what setup options are available now and how long everything takes run a scenario should provide valuable insight into the feasibility of orchestrating this kind of a task without a super computer or expensive server setup.

Although running a fully offline, localized version of thousands of mini ChatGPT large language models (LLMs) would be great for a number of reasons, it's not currently a realistic option for most laptops and desktop computers. The reason why is related to a combination of several factors. LLMs tend to become more useful as they grow in size and with proper training. A very small model that's less than a gigabyte (GB) in size will nearly always be hopelessly limited in terms of the variety of questions it can answer thoroughly and correctly. Small LLMs also likely have a small token input limit. The popular small and open source LLMs today take letters, numbers, and symbols (chars) as input and break the input into tokens (matrices), and then begin the process of matrix multiplying tokens to the model's unchanging weights as part of its internal neural network layers (in addition to other essential steps). How do we run an offline LLM? They can be downloaded from many different websites already pre-trained. One great website that you can download and test a variety of LLMs from is the Ollama website. Ollama (from ollama.com) is an excellent free and open-source website and computer program that contains many different LLMs that anybody can download and manage for free. The LLMs can be managed using Ollama’s terminal commands after downloading and installing their main install package, which I will show in steps in a demo later on. There are a variety of ~4 GB models available which are more than capable of handling a variety of fun little tasks that they were trained to handle. There’s a generally trained LLM called llama3.1 that’s decently good at responding to a variety of English based prompts, and it’s only 4.9 GB in size. I recently tested the llama3.1’s 8B parameter-sized model, and it intelligently answered my few questions within a few seconds. On Ollama, it’s described as “... a new state-of-the-art model from Meta available in 8B, 70B, and 405B parameter sizes” (“Models”). I’ve also recently started testing the “qwen2.5-coder:7b” model which has a file size of 4.7 GB and on Ollama’s site, has a summary stating “The latest series of Code-Specific Qwen models, with significant improvements in code generation, code reasoning, and code fixing” (“Models”). There are also vision-language models available that can process images by taking image data and a written prompt as input.

For llama3.1’s 8B model, I wanted to try and see how many instances in a swarm I could run simultaneously on my computer and still be able to perform a reasonably complex task. I have 32GB of RAM, with an i9 CPU and about 7 GB of modern embedded GPU processing available. I was able to successfully run a test that runs 10 llama3.1 models in parallel and separately 10 qwen2.5-coder 7B models. The goal was for each LLM instance to randomly select a number within a reasonable range and try and determine what would be an optimal stride length and lift height for an inverse kinematics equation for a quadrupedal robot. Using Ollama in my MINGW64 “Git Bash” console window, I was able to run a python script that managed the 10 parallel LLM instances, retrieved each of their results, and determined which of the 10 LLMs had the maximum possible range. The result seemed reasonable, but as soon as I tried running the same program with 15 or more LLMs, my computer simulation would seem to stop and rather than wait to see if it would ever finish, I would typically need to close the Git Bash terminal. This seems to be due to the LLM threads needing plenty of space to be able to run. Since one of my goals is to see if I could test a Massive Multi Agent System Swarm in order to try to run a machine learning training program that tries to solve or perform a health/cure-related challenge, it doesn’t appear to be likely that this will happen with thousands or even hundreds of parallel LLMs working together to problem solve and brainstorm. However, I can successfully do this with a small CPU-only based machine learning algorithm that trains on a small database. Specifically, I was able to test a python-based scikit-learn project, using the MLPClassifier, on the small Breast Cancer Wisconsin dataset. The 10 LLM instances were able to each start with and adjust their hyperparameters 3 times, and using a basic accuracy-loss 80-20 training-test set, each of the LLM instances experienced a 97.37% accuracy on the test set, after their 3rd iterations. 
	
There are a few other places, besides locally on a laptop, where potentially much larger Ollama LLM Multi Agent Swarms can run in parallel. However, for UCLA students and professors, we have potential access to UCLA’s Hoffman2 high performance compute cluster which is UCLA’s high performing local computing resource for students who created accounts and received sponsorship from a professor. It has potentially a much larger set of resources than a home laptop to be able to run a massive multi agent system swarm. One might think that there is also the free Google Colaboratory (Google Colab) environment, but this option is quite limited to reasonably small and relatively quick tasks. There’s also the Kaggle Notebook that currently  limits GPU/TPU usage to 30 hours per week. 

Either way, as technology gets better, and as smaller LLMs become more highly intelligent and specialized, it might be possible, either now or in the future, to run hundreds or thousands of very lightweight, highly specialized, embedded LLMs such as the ~620 MB dengcao/EmbeddingGemma:300m. Another issue with running too many of these LLMs locally is that they take up GPU processing power very quickly, and when other GPU related tasks are needed, such as training an LLM, the computer will not be able to perform everything in parallel. 

Also, to get an understanding of how large the context window is for the 8B parameter llama3.1 model, the terminal emits a notification message warning about the models’ ~8k token limit. With an average English char to token ratio of about 21 to 5, this would mean we can ask questions to this LLM with approximately up to 33,000 chars as input. 




































Works Cited

"Models." Ollama, 2026, ollama.com/search?q=qwen2. Accessed 4 Nov. 2026.

